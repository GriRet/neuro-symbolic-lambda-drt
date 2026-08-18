#!/usr/bin/env python3
"""Create reproducible ACL-class training/ablation command matrices."""
from __future__ import annotations

import argparse
import json
import shlex
from pathlib import Path
from typing import Any, Dict, List, Sequence


DEFAULT_SEEDS = [13, 42, 101]


def write_json_atomic(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, sort_keys=True)
    tmp_path.replace(path)


def write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp")
    tmp_path.write_text(text, encoding="utf-8")
    tmp_path.replace(path)


def _env_fragment(env: Dict[str, Any]) -> str:
    return " ".join(f"{k}={shlex.quote(str(v))}" for k, v in sorted(env.items()))


def _docker_prefix(image: str, gpu: bool) -> str:
    gpu_arg = " --gpus all" if gpu else ""
    return (
        f"docker run --rm{gpu_arg} --shm-size=16g "
        "-e HF_TOKEN -e WANDB_API_KEY -e WANDB_PROJECT -e WANDB_ENTITY "
        "-e PMB_SUBSET_ENV -e PMB_TRAIN_PATH -e PMB_DEV_PATH -e PMB_TEST_PATH "
        f"-v \"$PWD:/workspace\" -w /workspace {shlex.quote(image)} "
    )


def make_matrix(
    *,
    seeds: Sequence[int],
    shared_cache_key: str,
    candidate_order_cache_key: str = "",
    candidate_cap_cache_key: str = "",
    image: str,
    docker: bool,
    data_seed: int = 42,
) -> Dict[str, Any]:
    if not seeds:
        raise ValueError("At least one model seed is required to build an experiment matrix.")
    base_env = {
        "STARTCODE_SHARED_CACHE_KEY": shared_cache_key,
        "CHECK_CACHE_REQUIRE_GRPO": "1",
        "CHECK_CACHE_LOCAL_DATA_MATCH": "1",
        "CANDIDATE_ORDER_SEED": data_seed,
        "EVAL_SUBSET_SEED": data_seed,
        "PMB_DEV_FIXED_SAMPLE_SEED": data_seed,
        "SFT_EPOCHS": "4",
        "SFT_BATCH_SIZE": "8",
        "GRPO_EPOCHS": "5",
        "GRPO_GROUP_SIZE": "4",
    }
    experiments: List[Dict[str, Any]] = []

    for seed in seeds:
        seed_env = {
            **base_env,
            "SEED": seed,
        }
        experiments.append(
            {
                "name": f"sft_seed{seed}",
                "stage": "sft",
                "role": "main_sft_multiseed",
                "env": {**seed_env, "STARTCODE_STAGE": "sft", "EXPERIMENT_TAG": f"sft_seed{seed}"},
            }
        )
        experiments.append(
            {
                "name": f"grpo_seed{seed}_main",
                "stage": "grpo",
                "role": "main_grpo_multiseed",
                "env": {
                    **seed_env,
                    "EXPERIMENT_TAG": f"grpo_seed{seed}_main",
                    "STARTCODE_STAGE": "grpo",
                    "GRPO_REF_SEED": seed,
                    "GRPO_SEMANTIC_COEF": "0.35",
                    "GRPO_BACKTRACK_COEF": "0.25",
                    "GRPO_SFT_ANCHOR_COEF": "0.05",
                    "GRPO_UPDATE_MODE": "expectation",
                },
            }
        )

    # Run ablations on the middle/default seed to contain GPU budget while
    # keeping the protocol deterministic.
    ablation_seed = int(seeds[len(seeds) // 2])
    ablation_base = {
        **base_env,
        "SEED": ablation_seed,
        "STARTCODE_STAGE": "grpo",
        "GRPO_REF_SEED": ablation_seed,
        "GRPO_UPDATE_MODE": "expectation",
        "GRPO_SEMANTIC_COEF": "0.35",
        "GRPO_BACKTRACK_COEF": "0.25",
        "GRPO_SFT_ANCHOR_COEF": "0.05",
    }
    ablations = [
        ("grpo_ablate_semantic_reward", {"GRPO_SEMANTIC_COEF": "0.0"}),
        ("grpo_ablate_backtrack_reward", {"GRPO_BACKTRACK_COEF": "0.0"}),
        ("grpo_ablate_sft_anchor", {"GRPO_SFT_ANCHOR_COEF": "0.0"}),
    ]
    for name, env_delta in ablations:
        experiments.append(
            {
                "name": name,
                "stage": "grpo",
                "role": "ablation",
                "env": {**ablation_base, "EXPERIMENT_TAG": name, **env_delta},
            }
        )

    separate_cache_specs = [
        {
            "name": "grpo_ablate_candidate_order",
            "reason": "CANDIDATE_ORDER_RANDOMIZE is part of the shared cache key.",
            "shared_cache_key": str(candidate_order_cache_key or "").strip(),
            "env_delta": {"CANDIDATE_ORDER_RANDOMIZE": "0"},
        },
        {
            "name": "grpo_ablate_eval_candidate_cap",
            "reason": "MAX_SYMBOLIC_CANDIDATES_TRAIN/EVAL are part of the shared cache key.",
            "shared_cache_key": str(candidate_cap_cache_key or "").strip(),
            "env_delta": {"MAX_SYMBOLIC_CANDIDATES_TRAIN": "8", "MAX_SYMBOLIC_CANDIDATES_EVAL": "16"},
        },
    ]
    for spec in separate_cache_specs:
        separate_key = str(spec["shared_cache_key"]).strip()
        if not separate_key:
            continue
        separate_base = {
            **base_env,
            "STARTCODE_SHARED_CACHE_KEY": separate_key,
            "SEED": ablation_seed,
            **spec["env_delta"],
        }
        experiments.append(
            {
                "name": f"{spec['name']}_build_cache",
                "stage": "cache",
                "role": "separate_cache_build",
                "env": {
                    **separate_base,
                    "STARTCODE_STAGE": "cache",
                    "EXPERIMENT_TAG": f"{spec['name']}_cache",
                },
            }
        )
        ref_tag = f"sft_ref_{spec['name']}_seed{ablation_seed}"
        experiments.append(
            {
                "name": ref_tag,
                "stage": "sft",
                "role": "separate_cache_sft_reference",
                "env": {
                    **separate_base,
                    "STARTCODE_STAGE": "sft",
                    "EXPERIMENT_TAG": ref_tag,
                    "CHECK_CACHE_REQUIRE_GRPO": "1",
                },
            }
        )
        experiments.append(
            {
                "name": spec["name"],
                "stage": "grpo",
                "role": "separate_cache_ablation",
                "env": {
                    **separate_base,
                    "STARTCODE_STAGE": "grpo",
                    "EXPERIMENT_TAG": spec["name"],
                    "GRPO_REF_SEED": ablation_seed,
                    "GRPO_REF_SHARED_CACHE_KEY": separate_key,
                    "GRPO_REF_EXPERIMENT_TAG": ref_tag,
                    "GRPO_SEMANTIC_COEF": "0.35",
                    "GRPO_BACKTRACK_COEF": "0.25",
                    "GRPO_SFT_ANCHOR_COEF": "0.05",
                    "GRPO_UPDATE_MODE": "expectation",
                },
            }
        )

    for exp in experiments:
        env = exp["env"]
        if docker:
            needs_gpu = str(exp.get("stage", "")) != "cache"
            exp["command"] = _docker_prefix(image, gpu=needs_gpu) + "bash -lc " + shlex.quote(
                f"{_env_fragment(env)} bash src/startcode"
            )
        else:
            exp["command"] = f"{_env_fragment(env)} bash src/startcode"

    return {
        "notes": [
            "Build and validate the current-schema shared/SFT/GRPO cache before running this matrix.",
            "Use disjoint paper splits for headline test results.",
            "SFT multi-seed runs establish supervised baseline variance; GRPO ablations should reference matching SFT checkpoints.",
            "GRPO_REF_SEED is set so GRPO auto-resolves an SFT checkpoint from the same seed when GRPO_REF_BEST_DIR is not explicit.",
            "Separate-cache GRPO ablations first train a matching SFT reference and resolve it by seed, cache key, and experiment tag.",
            "Data/cache seeds stay fixed across model seeds; only SEED changes across multi-seed runs.",
            "Candidate-order and candidate-cap mismatch ablations require separately rebuilt shared caches because those settings are part of the cache key.",
            "Separate-cache keys must be the actual computed shared-cache hash keys for the corresponding ablation config, not human-readable labels.",
        ],
        "separate_cache_ablations": separate_cache_specs,
        "seeds": list(seeds),
        "data_seed": int(data_seed),
        "shared_cache_key": shared_cache_key,
        "experiments": experiments,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Write paper-run experiment matrix.")
    parser.add_argument("--shared-cache-key", required=True)
    parser.add_argument(
        "--candidate-order-cache-key",
        default="",
        help=(
            "Optional actual computed shared-cache key for a CANDIDATE_ORDER_RANDOMIZE=0 "
            "ablation cache; leave empty to skip this separate-cache ablation."
        ),
    )
    parser.add_argument(
        "--candidate-cap-cache-key",
        default="",
        help=(
            "Optional actual computed shared-cache key for a "
            "MAX_SYMBOLIC_CANDIDATES_TRAIN=8/EVAL=16 ablation cache; leave empty to skip."
        ),
    )
    parser.add_argument("--out", type=Path, default=Path("artifacts/lambda_drt_runtime/research_experiment_matrix.json"))
    parser.add_argument("--seed", dest="seeds", action="append", type=int, default=None)
    parser.add_argument("--data-seed", type=int, default=42)
    parser.add_argument("--image", default="compositional-semantics:5080-cu128")
    parser.add_argument("--no-docker", action="store_true")
    parser.add_argument("--write-shell", type=Path, default=None)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    matrix = make_matrix(
        seeds=args.seeds or DEFAULT_SEEDS,
        shared_cache_key=args.shared_cache_key,
        candidate_order_cache_key=args.candidate_order_cache_key,
        candidate_cap_cache_key=args.candidate_cap_cache_key,
        image=args.image,
        docker=not args.no_docker,
        data_seed=args.data_seed,
    )
    write_json_atomic(args.out, matrix)
    if args.write_shell:
        chunks = ["#!/usr/bin/env bash\nset -euo pipefail\n\n"]
        for exp in matrix["experiments"]:
            chunks.append(f"# {exp['name']} ({exp['role']})\n")
            chunks.append(str(exp["command"]) + "\n\n")
        write_text_atomic(args.write_shell, "".join(chunks))
    print(str(args.out))


if __name__ == "__main__":
    main()
