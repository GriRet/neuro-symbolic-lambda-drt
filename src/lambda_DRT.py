"""
===============================================================

✅ Core architecture modules (framework-level, dataset-agnostic):
- State            : symbolic intermediate state object
- Action           : discrete semantic continuation operation
- Provider         : task adapter that defines:
    * parse_examples()
    * init_state()
    * enumerate_actions()      (constructor)
    * verify_and_apply()       (verifier + state transition)
    * gold_action_ids()        (multi-positive supervision / preference target)
- RolloutEngine    : runs multi-step construction:
    * if only 1 legal action -> auto-apply (no model)
    * if >1 legal actions -> call Policy to choose (MCQ mode)
- PromptEncoder    : turns (state, action candidates) into model input text

✅ Training modules (re-usable across tasks):
- SFT:
    trains an ACTION-SCORER πθ(a|s) by converting each decision point into
    multiple (s,a) pairs with label y∈{0,1} (gold=1, others=0).
    This supports variable number of actions per state (K can vary).
- GRPO (RLVR-like):
    samples one action per state from softmax(scores),
    reward = accuracy + tiny confidence,
    optional KL(policy || ref) stabilizer using an SFT adapter as ref.

✅ Current Provider implemented:
- Full-DRT semantic construction task (PMB SBN-derived preference data):
    * PMB semantic-preference JSONL
    * actions: sequential lambda-DRT construction steps
    * verifier: lambda-DRT legality + bounded backtracking decode

Env required:
    HF_TOKEN
    WANDB_API_KEY

Local data default:
    pmb:
      <project_root>/artifacts/pmb_semantic_preference/train.jsonl
      <project_root>/artifacts/pmb_semantic_preference/dev.jsonl
      <project_root>/artifacts/pmb_semantic_preference/test.jsonl

Local artifact/cache default:
    <project_root>/artifacts/lambda_drt_runtime/
"""
from __future__ import annotations

import argparse
import os
import io
import json
import hashlib
import importlib.metadata
import random
import re
import sys
import time
import gc
import platform
import socket
import subprocess
import tempfile
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from datetime import datetime
from typing import Any, Dict, Iterable, Iterator, List, Optional, Set, Tuple

try:
    from src.lambda_drt.config import *  # noqa: F403
except ImportError:
    from lambda_drt.config import *  # type: ignore  # noqa: F403

try:
    from src.lambda_drt.cache_keys import (  # noqa: E402
        assert_requested_shared_cache_key_matches,
        build_grpo_dataset_cache_key,
        build_grpo_dataset_cache_key_from_shared_payload,
        build_sft_dataset_cache_key,
        build_sft_dataset_cache_key_from_shared_payload,
        build_shared_point_dataset_cache_key,
        build_shared_point_dataset_cache_key_from_hashes,
        candidate_cap_for_split,
        candidate_order_payload_from_cache_payload,
        current_candidate_order_payload,
        current_decision_steps_guard_payload,
        decision_steps_guard_payload_dict,
        ensure_shared_cache_payload_compatible,
        file_sha256_hex,
        grpo_dataset_cache_dir,
        grpo_dataset_cache_points_path,
        grpo_dataset_resume_state_path,
        guard_payload_from_cache_payload,
        normalize_decision_steps_guard_mode,
        normalize_symbolic_candidate_cap,
        resolve_decision_steps_guard_limit,
        sft_dataset_cache_dir,
        sft_dataset_cache_split_path,
        sft_dataset_resume_state_path,
        sha256_hex,
        shared_point_dataset_cache_dir,
        shared_point_dataset_cache_split_path,
        shared_point_dataset_resume_state_path,
        symbolic_candidate_cache_payload,
        symbolic_candidate_payload_from_cache_payload,
        trajectory_eval_protocol_payload,
    )
    from src.lambda_drt.dataset_cache import (  # noqa: E402
        count_jsonl_nonempty_rows,
        gold_aids_json_from_mask,
        scan_grouped_cache_jsonl,
        strict_cache_hit_row_validation_enabled,
        validate_grpo_dataset_cache_hit,
        validate_sft_dataset_cache_hit,
        validate_shared_point_dataset_cache_hit,
    )
    from src.lambda_drt.evaluation import (  # noqa: E402
        empty_decision_metrics,
        empty_trajectory_metrics,
        macro_multilabel_scores,
        summarize_numeric as _summarize_numeric,
    )
    from src.lambda_drt.manifest import (  # noqa: E402
        git_info as _git_info,
        json_safe_value as _json_safe_value,
        make_run_dir,
        package_versions as _package_versions,
        read_json_file as _read_json_file,
        resolve_recorded_artifact_path,
        run_experiment_group as _run_experiment_group,
        run_protocol_fingerprint as _run_protocol_fingerprint,
        safe_name_part as _safe_name_part,
        upsert_json_file as _upsert_json_file,
        write_compute_summary,
        write_data_manifest,
        write_json_file as _write_json_file,
        write_jsonl_rows,
        write_multi_seed_summary,
        write_run_manifest,
    )
except ImportError:
    from lambda_drt.cache_keys import (  # type: ignore  # noqa: E402
        assert_requested_shared_cache_key_matches,
        build_grpo_dataset_cache_key,
        build_grpo_dataset_cache_key_from_shared_payload,
        build_sft_dataset_cache_key,
        build_sft_dataset_cache_key_from_shared_payload,
        build_shared_point_dataset_cache_key,
        build_shared_point_dataset_cache_key_from_hashes,
        candidate_cap_for_split,
        candidate_order_payload_from_cache_payload,
        current_candidate_order_payload,
        current_decision_steps_guard_payload,
        decision_steps_guard_payload_dict,
        ensure_shared_cache_payload_compatible,
        file_sha256_hex,
        grpo_dataset_cache_dir,
        grpo_dataset_cache_points_path,
        grpo_dataset_resume_state_path,
        guard_payload_from_cache_payload,
        normalize_decision_steps_guard_mode,
        normalize_symbolic_candidate_cap,
        resolve_decision_steps_guard_limit,
        sft_dataset_cache_dir,
        sft_dataset_cache_split_path,
        sft_dataset_resume_state_path,
        sha256_hex,
        shared_point_dataset_cache_dir,
        shared_point_dataset_cache_split_path,
        shared_point_dataset_resume_state_path,
        symbolic_candidate_cache_payload,
        symbolic_candidate_payload_from_cache_payload,
        trajectory_eval_protocol_payload,
    )
    from lambda_drt.dataset_cache import (  # type: ignore  # noqa: E402
        count_jsonl_nonempty_rows,
        gold_aids_json_from_mask,
        scan_grouped_cache_jsonl,
        strict_cache_hit_row_validation_enabled,
        validate_grpo_dataset_cache_hit,
        validate_sft_dataset_cache_hit,
        validate_shared_point_dataset_cache_hit,
    )
    from lambda_drt.evaluation import (  # type: ignore  # noqa: E402
        empty_decision_metrics,
        empty_trajectory_metrics,
        macro_multilabel_scores,
        summarize_numeric as _summarize_numeric,
    )
    from lambda_drt.manifest import (  # type: ignore  # noqa: E402
        git_info as _git_info,
        json_safe_value as _json_safe_value,
        make_run_dir,
        package_versions as _package_versions,
        read_json_file as _read_json_file,
        resolve_recorded_artifact_path,
        run_experiment_group as _run_experiment_group,
        run_protocol_fingerprint as _run_protocol_fingerprint,
        safe_name_part as _safe_name_part,
        upsert_json_file as _upsert_json_file,
        write_compute_summary,
        write_data_manifest,
        write_json_file as _write_json_file,
        write_jsonl_rows,
        write_multi_seed_summary,
        write_run_manifest,
    )

TRAINING_DEPS_AVAILABLE = True
TRAINING_DEPS_ERROR = ""

try:
    import numpy as np
    import pandas as pd
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, Sampler

    from datasets import Dataset
    from transformers import (
        AutoTokenizer,
        AutoModel,
        AutoModelForCausalLM,
        BitsAndBytesConfig,
        get_linear_schedule_with_warmup,
    )
    from peft import PeftModel, get_peft_model, prepare_model_for_kbit_training, LoraConfig
    from peft.tuners.lora import LoraLayer
    import wandb
except Exception as exc:
    TRAINING_DEPS_AVAILABLE = False
    TRAINING_DEPS_ERROR = f"{type(exc).__name__}: {exc}"

    np = None  # type: ignore[assignment]
    pd = None  # type: ignore[assignment]
    Dataset = None  # type: ignore[assignment]
    DataLoader = None  # type: ignore[assignment]
    class _SamplerStub:
        def __class_getitem__(cls, _item):
            return cls

    Sampler = _SamplerStub  # type: ignore[assignment]
    AutoTokenizer = None  # type: ignore[assignment]
    AutoModel = None  # type: ignore[assignment]
    AutoModelForCausalLM = None  # type: ignore[assignment]
    BitsAndBytesConfig = None  # type: ignore[assignment]
    get_linear_schedule_with_warmup = None  # type: ignore[assignment]
    PeftModel = None  # type: ignore[assignment]
    get_peft_model = None  # type: ignore[assignment]
    prepare_model_for_kbit_training = None  # type: ignore[assignment]
    LoraConfig = None  # type: ignore[assignment]
    LoraLayer = tuple()  # type: ignore[assignment]
    wandb = None  # type: ignore[assignment]

    class _TorchStub:
        class cuda:
            @staticmethod
            def is_available() -> bool:
                return False

            @staticmethod
            def manual_seed_all(seed: int) -> None:
                return None

        class backends:
            class cuda:
                class matmul:
                    allow_tf32 = False

        float32 = "float32"
        bfloat16 = "bfloat16"
        long = "long"

        @staticmethod
        def no_grad():
            def _decorator(fn):
                return fn

            return _decorator

        @staticmethod
        def manual_seed(seed: int) -> None:
            return None

    class _NNStub:
        class Module:
            pass

    torch = _TorchStub()  # type: ignore[assignment]
    nn = _NNStub()  # type: ignore[assignment]
    DataLoader = None  # type: ignore[assignment]

try:
    from semantic import (
        Canonicalizer,
        DecisionExtractor,
        LexicalContext,
        PreferenceDatasetBuilder,
        SemanticDecisionPipeline,
        SemanticPipelineConfig,
        SemanticSearchSpaceGenerator,
    )
except ImportError:
    # Fallback for environments where src/ is executed from repo root.
    import sys

    CUR_DIR = Path(__file__).resolve().parent
    if str(CUR_DIR) not in sys.path:
        sys.path.append(str(CUR_DIR))
    try:
        from semantic import (
            Canonicalizer,
            DecisionExtractor,
            LexicalContext,
            PreferenceDatasetBuilder,
            SemanticDecisionPipeline,
            SemanticPipelineConfig,
            SemanticSearchSpaceGenerator,
        )
    except ImportError as exc:
        raise ImportError(
            "Cannot import package 'semantic'. Use module-mode invocation "
            "(`python -m src.lambda_DRT ...`) so the whole "
            "'src' package is mounted."
        ) from exc


def require_training_deps() -> None:
    if TRAINING_DEPS_AVAILABLE:
        return
    raise RuntimeError(
        "Training dependencies are not installed in this local environment. "
        "Install the local GPU training environment before running this command. "
        f"Original import error: {TRAINING_DEPS_ERROR}"
    )


# ================================================================
# LoRA config (action scorer)
# ================================================================
LORA_CFG = (
    LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
        bias="none",
        task_type="SEQ_CLS",
        modules_to_save=["scorer"],
    )
    if TRAINING_DEPS_AVAILABLE and LoraConfig is not None
    else None
)


def adapter_config_exists(path: str) -> bool:
    return os.path.exists(os.path.join(str(path), "adapter_config.json"))


def adapter_weights_exist(path: str) -> bool:
    root = str(path)
    return any(
        os.path.exists(os.path.join(root, name))
        for name in ("adapter_model.safetensors", "adapter_model.bin", "pytorch_model.bin")
    )


def adapter_checkpoint_complete(path: str) -> bool:
    return adapter_config_exists(path) and adapter_weights_exist(path)


def resolve_adapter_checkpoint_dir(
    adapter_root: str,
    preferred_adapter: str = "",
    *,
    prefer_named_subdir: bool = False,
) -> str:
    root = str(adapter_root)
    preferred = str(preferred_adapter or "")
    if preferred and prefer_named_subdir:
        named = os.path.join(root, preferred)
        if adapter_checkpoint_complete(named):
            return named
    if adapter_checkpoint_complete(root):
        return root
    if preferred:
        named = os.path.join(root, preferred)
        if adapter_checkpoint_complete(named):
            return named
    for name in ("policy", "default", "ref"):
        named = os.path.join(root, name)
        if adapter_checkpoint_complete(named):
            return named
    raise RuntimeError(f"Missing complete adapter checkpoint under {root}")


def save_selected_adapter(model: nn.Module, output_dir: str, adapter_name: str) -> str:
    os.makedirs(output_dir, exist_ok=True)
    try:
        model.save_pretrained(output_dir, selected_adapters=[adapter_name])
    except TypeError:
        model.save_pretrained(output_dir)
    return resolve_adapter_checkpoint_dir(
        output_dir,
        preferred_adapter=adapter_name,
        prefer_named_subdir=True,
    )


def load_adapter_compat(
    model: nn.Module,
    adapter_dir: str,
    adapter_name: str,
    *,
    is_trainable: bool = False,
) -> None:
    try:
        model.load_adapter(adapter_dir, adapter_name=adapter_name, is_trainable=is_trainable)
    except TypeError:
        model.load_adapter(adapter_dir, adapter_name=adapter_name)


def copy_adapter_weights(model: nn.Module, source_adapter: str, target_adapter: str) -> Dict[str, int]:
    copied = {"lora_layers": 0, "modules_to_save": 0}
    for module in model.modules():
        if isinstance(module, LoraLayer):
            layer_copied = False
            for attr in ("lora_A", "lora_B", "lora_embedding_A", "lora_embedding_B"):
                layers = getattr(module, attr, None)
                if layers is None or source_adapter not in layers or target_adapter not in layers:
                    continue
                src = layers[source_adapter]
                dst = layers[target_adapter]
                if hasattr(src, "weight") and hasattr(dst, "weight"):
                    dst.weight.data.copy_(src.weight.data)
                else:
                    dst.data.copy_(src.data)
                layer_copied = True
            magnitude = getattr(module, "lora_magnitude_vector", None)
            if magnitude is not None and source_adapter in magnitude and target_adapter in magnitude:
                src_mag = magnitude[source_adapter]
                dst_mag = magnitude[target_adapter]
                if hasattr(src_mag, "weight") and hasattr(dst_mag, "weight"):
                    dst_mag.weight.data.copy_(src_mag.weight.data)
                else:
                    dst_mag.data.copy_(src_mag.data)
                layer_copied = True
            if layer_copied:
                copied["lora_layers"] += 1

        modules_to_save = getattr(module, "modules_to_save", None)
        if modules_to_save is None:
            continue
        if source_adapter in modules_to_save and target_adapter in modules_to_save:
            modules_to_save[target_adapter].load_state_dict(modules_to_save[source_adapter].state_dict())
            copied["modules_to_save"] += 1
    return copied


# ================================================================
# QLoRA / device helpers
# ================================================================
def build_bnb_config() -> Optional[BitsAndBytesConfig]:
    if not torch.cuda.is_available():
        return None
    use_4bit = str(os.environ.get("USE_4BIT", "auto")).strip().lower()
    if use_4bit in {"0", "false", "no"}:
        return None
    if use_4bit not in {"1", "true", "yes"}:
        # Auto mode: Qwen3.5 currently hits bitsandbytes 4-bit forward assertions
        # in this training stack, so we disable 4-bit by default for that family.
        if "qwen3.5" in BASE_MODEL.lower():
            return None
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )


def require_cuda_device(stage: str) -> torch.device:
    require_training_deps()
    if not torch.cuda.is_available():
        torch_version = getattr(torch, "__version__", "unknown")
        cuda_version = getattr(getattr(torch, "version", None), "cuda", None)
        raise RuntimeError(
            f"[{stage}] CUDA is not available in this Python environment. "
            f"torch={torch_version} torch_cuda={cuda_version}. "
            "Use the RTX 5080 CUDA runtime/container or another CUDA-enabled PyTorch environment, then rerun."
        )

    requested = str(os.environ.get("LAMBDA_DRT_CUDA_DEVICE", "cuda:0")).strip() or "cuda:0"
    if requested.isdigit():
        requested = f"cuda:{requested}"
    device = torch.device(requested)
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    try:
        props = torch.cuda.get_device_properties(device)
        total_gb = float(props.total_memory) / (1024.0**3)
        log_info(f"[{stage}] using CUDA device {device}: {props.name} total_mem={total_gb:.1f}GB")
    except Exception as exc:
        log_info(f"[{stage}] using CUDA device {device}; failed to read properties: {type(exc).__name__}: {exc}")
    return device


def get_base_model_kwargs() -> Dict[str, Any]:
    kwargs: Dict[str, Any] = {
        "trust_remote_code": True,
    }
    kwargs.update(hf_auth_kwargs())
    bnb_cfg = build_bnb_config()
    if bnb_cfg is not None:
        kwargs["quantization_config"] = bnb_cfg
        kwargs["dtype"] = torch.bfloat16
        kwargs["device_map"] = {"": 0}
    else:
        kwargs["dtype"] = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        if torch.cuda.is_available():
            kwargs["device_map"] = {"": 0}
    return kwargs


def load_text_backbone_for_scoring() -> nn.Module:
    """
    Load a text-only backbone for action scoring.

    For Qwen3.5 checkpoints, `AutoModel` may resolve to a multimodal wrapper
    (with a vision tower), which is both memory-heavy and prone to state-key
    mismatch warnings. In that case we force text-backbone loading via
    `AutoModelForCausalLM(...).model`.
    """
    kwargs = get_base_model_kwargs()
    model_name = str(BASE_MODEL or "")
    model_name_l = model_name.lower()

    if "qwen3.5" in model_name_l:
        try:
            log_info(f"[model] loading text backbone via AutoModelForCausalLM: {model_name}")
            causal = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
            text_backbone = getattr(causal, "model", None)
            if text_backbone is None:
                text_backbone = getattr(causal, "language_model", None)
            if text_backbone is None:
                raise RuntimeError("AutoModelForCausalLM did not expose a text backbone.")
            return text_backbone
        except Exception as exc:
            log_info(
                f"[warn] failed to load text backbone via AutoModelForCausalLM: "
                f"{type(exc).__name__}: {exc}; fallback to AutoModel."
            )

    log_info(f"[model] loading backbone via AutoModel: {model_name}")
    return AutoModel.from_pretrained(model_name, **kwargs)


def get_model_device(module: nn.Module) -> torch.device:
    return next(module.parameters()).device


def resolve_model_hidden_size(model: Any) -> int:
    """
    Robust hidden-dim resolver across backbones with different config schemas
    (e.g., hidden_size, d_model, n_embd, dim).
    """
    cfg = getattr(model, "config", None)
    for key in ("hidden_size", "d_model", "model_dim", "n_embd", "dim"):
        value = getattr(cfg, key, None)
        if isinstance(value, int) and value > 0:
            return int(value)

    try:
        emb = model.get_input_embeddings()
        if emb is not None and hasattr(emb, "weight"):
            width = int(emb.weight.shape[-1])
            if width > 0:
                return width
    except Exception:
        pass

    # Last fallback: tiny forward probe.
    try:
        p = next(model.parameters())
        probe_ids = torch.ones((1, 1), dtype=torch.long, device=p.device)
        probe_mask = torch.ones_like(probe_ids)
        with torch.no_grad():
            out = model(input_ids=probe_ids, attention_mask=probe_mask)
        h = getattr(out, "last_hidden_state", None)
        if h is not None and h.ndim == 3 and int(h.shape[-1]) > 0:
            return int(h.shape[-1])
    except Exception:
        pass

    raise AttributeError(
        "Cannot infer hidden dimension from model config/embeddings/forward probe. "
        "Please add this backbone's hidden-dim field in resolve_model_hidden_size()."
    )


def resolve_wandb_mode() -> str:
    explicit = os.environ.get("WANDB_MODE")
    if explicit:
        return explicit
    return "online" if os.environ.get("WANDB_API_KEY") else "disabled"


def hf_auth_kwargs() -> Dict[str, str]:
    tok = (HF_TOKEN or "").strip()
    return {"token": tok} if tok else {}


def action_token_for_kind(kind: str) -> str:
    return ACTION_TOKEN_BY_KIND.get(kind, ACTION_TOKEN_DEFAULT)


def action_token_for_action(action: Any) -> str:
    payload = getattr(action, "payload", {}) or {}
    payload_tok = payload.get("action_token")
    if isinstance(payload_tok, str) and payload_tok:
        return payload_tok
    kind = str(getattr(action, "kind", ""))
    return action_token_for_kind(kind)


LAMBDA_DECISION_KINDS = {
    "OPEN_SCOPE_BOX",
    "CLOSE_SCOPE_BOX",
    "LINK_BOX",
    "INTRODUCE_DISCOURSE_SEGMENT",
    "BIND_ROLE_TARGET",
    "BIND_SCOPE_TARGET",
    "BIND_ANAPHORA_TARGET",
    "BIND_LAMBDA",
}
TERMINAL_DECISION_KINDS = {"FINISH"}


def action_decision_stage(action: Any) -> str:
    kind = str(getattr(action, "kind", ""))
    if kind in LAMBDA_DECISION_KINDS:
        return "lambda"
    if kind in TERMINAL_DECISION_KINDS:
        return "terminal"
    return "forward"


def backtrack_cost_for_action(action: Any) -> float:
    stage = action_decision_stage(action)
    kind = str(getattr(action, "kind", ""))
    if stage == "forward":
        base = float(RLCFG.backtrack_forward_cost)
        if kind in {"INTRODUCE_EVENT", "INTRODUCE_ENTITY"}:
            return base * 1.4
        if kind in {
            "ADD_SEMANTIC_EDGE",
            "ADD_ARGUMENT_EDGE",
            "ADD_MODIFIER_EDGE",
            "ADD_TEMPORAL_EDGE",
            "BIND_ANAPHORA",
            "RESOLVE_SCOPE",
            "ADD_DISCOURSE_EDGE",
        }:
            family = str((getattr(action, "payload", {}) or {}).get("family", ""))
            if family in {"scope_disambiguation", "discourse_relation", "anaphora_resolution"}:
                return base * 1.2
            return base * 1.0
        return base
    if stage == "lambda":
        base = float(RLCFG.backtrack_lambda_cost)
        if kind in {"OPEN_SCOPE_BOX", "CLOSE_SCOPE_BOX", "LINK_BOX", "INTRODUCE_DISCOURSE_SEGMENT"}:
            return base * 0.5
        if kind == "BIND_SCOPE_TARGET":
            return base * 1.2
        if kind == "BIND_ANAPHORA_TARGET":
            return base * 1.15
        if kind in {"BIND_ROLE_TARGET", "BIND_LAMBDA"}:
            return base
        return base
    return 0.0


def add_action_tokens_to_tokenizer(tokenizer: AutoTokenizer) -> int:
    """
    Use tokenizer.add_tokens([...]) so action choices are represented by
    stable atomic tokens in policy space.
    """
    vocab = tokenizer.get_vocab()
    to_add = [tok for tok in ACTION_SPECIAL_TOKENS if tok not in vocab]
    if not to_add:
        return 0
    added = tokenizer.add_tokens(to_add)
    print(f"[tokenizer] added {added} action tokens: {to_add}")
    return int(added)


def maybe_resize_token_embeddings(model: Any, tokenizer: AutoTokenizer, added_tokens: int) -> None:
    if added_tokens <= 0:
        return
    try:
        model.resize_token_embeddings(len(tokenizer))
        print(f"[model] resized token embeddings to {len(tokenizer)}")
    except Exception as exc:
        print(f"[warn] failed to resize token embeddings: {type(exc).__name__}: {exc}")


def maybe_limit_splits(
    tr_ex: List[Any], dv_ex: List[Any], te_ex: List[Any], max_examples: int
) -> Tuple[List[Any], List[Any], List[Any]]:
    if max_examples <= 0:
        return tr_ex, dv_ex, te_ex
    eval_limit = max(64, max_examples // 4)
    return tr_ex[:max_examples], dv_ex[:eval_limit], te_ex[:eval_limit]


def maybe_sample_eval_point_dataset(dataset: Any, limit: int, seed: int, label: str) -> Any:
    if dataset is None or limit <= 0:
        return dataset
    try:
        total = int(len(dataset))
    except Exception:
        return dataset
    if total <= limit:
        return dataset
    picked = list(range(total))
    rng = random.Random(int(seed))
    rng.shuffle(picked)
    picked = sorted(picked[:limit])
    sampled = dataset.select(picked)
    log_info(f"[EVAL] sampled {label} points={len(sampled)}/{total} seed={seed}")
    return sampled


def require_nonempty_loader(loader: Any, *, context: str) -> None:
    try:
        batches = int(len(loader))
    except Exception:
        return
    if batches <= 0:
        raise RuntimeError(
            f"[{context}] dataloader has zero batches. "
            "Check cache row counts, batch size, group size, and drop_last settings."
        )


def log_info(message: str) -> None:
    print(message, flush=True)


def write_run_status(run_dir: str, **fields: Any) -> None:
    payload = {
        "updated_at": datetime.now().isoformat(),
        **fields,
    }
    try:
        _write_json_file(os.path.join(run_dir, "status.json"), payload)
    except Exception as exc:
        log_info(f"[warn] failed to write status.json in {run_dir}: {type(exc).__name__}: {exc}")


_METRIC_HISTORY_WARNED = False


def append_metric_history(run_dir: str, stream: str, **fields: Any) -> None:
    global _METRIC_HISTORY_WARNED
    if not env_flag("EXPORT_METRIC_HISTORY", default=True):
        return
    payload = {
        "logged_at": datetime.now().isoformat(),
        "stream": str(stream),
        **{str(k): _json_safe_value(v) for k, v in fields.items()},
    }
    try:
        with open(os.path.join(run_dir, "metric_history.jsonl"), "a", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)
            f.write("\n")
    except Exception as exc:
        if not _METRIC_HISTORY_WARNED:
            _METRIC_HISTORY_WARNED = True
            log_info(
                f"[warn] failed to append metric_history.jsonl in {run_dir}: "
                f"{type(exc).__name__}: {exc}"
            )


def wrap_with_progress(
    iterable: Iterable[Any],
    *,
    desc: str = "",
    total: Optional[int] = None,
    leave: bool = False,
) -> Tuple[Iterable[Any], Any]:
    if not desc:
        return iterable, None
    try:
        from tqdm.auto import tqdm

        bar = tqdm(iterable, total=total, desc=desc, dynamic_ncols=True, leave=leave)
        return bar, bar
    except Exception:
        log_info(desc)
        return iterable, None


def make_progress_bar(*, total: int, desc: str = "", leave: bool = False) -> Any:
    if not desc:
        return None
    try:
        from tqdm.auto import tqdm

        return tqdm(total=total, desc=desc, dynamic_ncols=True, leave=leave)
    except Exception:
        log_info(desc)
        return None


def current_rss_gb() -> float:
    try:
        import resource

        rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        # Linux: KiB; macOS: bytes.
        if sys.platform == "darwin":
            rss_bytes = float(rss)
        else:
            rss_bytes = float(rss) * 1024.0
        return rss_bytes / (1024.0**3)
    except Exception:
        return -1.0


def should_emit_dataset_progress(
    *,
    idx: int,
    total: int,
    first_idx: int,
    last_log_t: float,
    heartbeat_every: int,
    now: Optional[float] = None,
    min_interval_seconds: float = DATASET_BUILD_PROGRESS_MIN_SECONDS,
) -> bool:
    if idx <= 0 or total <= 0:
        return False
    if idx == first_idx or idx == total:
        return True
    if min_interval_seconds <= 0.0:
        return idx % max(1, int(heartbeat_every)) == 0
    current_t = time.time() if now is None else float(now)
    return (current_t - float(last_log_t)) >= float(min_interval_seconds)


def current_cuda_allocated_gb() -> float:
    try:
        if not torch.cuda.is_available():
            return -1.0
        return float(torch.cuda.memory_allocated()) / (1024.0**3)
    except Exception:
        return -1.0


def current_cuda_reserved_gb() -> float:
    try:
        if not torch.cuda.is_available():
            return -1.0
        return float(torch.cuda.memory_reserved()) / (1024.0**3)
    except Exception:
        return -1.0


_WANDB_LOG_WARNED = False


def safe_wandb_log(payload: Dict[str, Any], step: Optional[int] = None, commit: bool = True) -> None:
    """
    Best-effort wandb logging that never interrupts training.
    """
    global _WANDB_LOG_WARNED
    if not payload or wandb is None:
        return
    try:
        kwargs: Dict[str, Any] = {"commit": bool(commit)}
        if step is not None:
            kwargs["step"] = int(step)
        wandb.log(payload, **kwargs)
    except Exception as exc:
        if not _WANDB_LOG_WARNED:
            _WANDB_LOG_WARNED = True
            log_info(f"[warn] wandb.log failed once, suppressing future warnings: {type(exc).__name__}: {exc}")


def hf_model_preflight(model_id: str) -> Dict[str, Any]:
    """
    Lightweight reachability check so we can distinguish:
    - blocked/invalid HF setup
    - long local dataset-construction phase.
    """
    result: Dict[str, Any] = {
        "ok": False,
        "model": model_id,
        "token_present": bool((os.environ.get("HF_TOKEN") or HF_TOKEN or "").strip()),
        "error": "",
    }
    try:
        from huggingface_hub import HfApi

        tok = (os.environ.get("HF_TOKEN") or HF_TOKEN or "").strip() or None
        api = HfApi(token=tok)
        info = api.model_info(model_id)
        result["ok"] = True
        result["sha"] = str(getattr(info, "sha", "") or "")
        result["private"] = bool(getattr(info, "private", False))
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result


def qwen_fast_path_preflight() -> Dict[str, Any]:
    """
    Check whether Qwen3.5's linear-attention fast path is usable.
    In practice `fla` enables the main gated-delta-rule kernels, while
    `causal_conv1d` is optional and only accelerates the convolution subpath.
    """
    result: Dict[str, Any] = {
        "torch_cuda": bool(torch.cuda.is_available()),
        "fla_available": False,
        "causal_conv1d_available": False,
        "fast_path_available": False,
        "full_fast_path_available": False,
        "package_versions": {},
        "import_probes": {},
        "transformers_version": "",
        "recommendation": "",
        "error": "",
    }
    try:
        from transformers import __version__ as tf_version
        from transformers.utils.import_utils import (
            is_causal_conv1d_available,
            is_flash_linear_attention_available,
        )

        result["transformers_version"] = str(tf_version)
        result["fla_available"] = bool(is_flash_linear_attention_available())
        result["causal_conv1d_available"] = bool(is_causal_conv1d_available())
        result["full_fast_path_available"] = bool(
            result["torch_cuda"] and result["fla_available"] and result["causal_conv1d_available"]
        )
        result["fast_path_available"] = bool(
            result["torch_cuda"] and result["fla_available"]
        )
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"

    versions: Dict[str, str] = {}
    for pkg in (
        "transformers",
        "flash-linear-attention",
        "flash_linear_attention",
        "fla",
        "causal-conv1d",
        "causal_conv1d",
    ):
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except Exception:
            continue
    result["package_versions"] = versions

    probes: Dict[str, Dict[str, Any]] = {}
    for module_name in ("fla", "causal_conv1d"):
        probe: Dict[str, Any] = {"ok": False, "error": ""}
        try:
            importlib.import_module(module_name)
            probe["ok"] = True
        except Exception as exc:
            err = str(exc).strip().splitlines()[0]
            probe["error"] = f"{type(exc).__name__}: {err}"
        probes[module_name] = probe
    result["import_probes"] = probes
    if not bool(result.get("fast_path_available")):
        result["recommendation"] = (
            "Fast path disabled. Ensure flash-linear-attention (module fla) imports cleanly."
        )
    elif not bool(result.get("causal_conv1d_available")):
        result["recommendation"] = (
            "Partial fast path: fla kernels are enabled, but causal-conv1d is missing, "
            "so the convolution subpath will use torch fallback."
        )
    return result


def is_cuda_oom_error(exc: BaseException) -> bool:
    text = str(exc).strip().lower()
    if not text:
        return False
    return "out of memory" in text or "cuda error: out of memory" in text


def deterministic_fallback_action_id(actions: List[Any]) -> str:
    action_ids = sorted(str(getattr(a, "aid", "")) for a in actions if str(getattr(a, "aid", "")))
    if action_ids:
        return str(action_ids[0])
    return str(getattr(actions[0], "aid", "")) if actions else ""


def stable_candidate_order_key(state_key: str, action_id: str) -> str:
    raw = f"{int(CANDIDATE_ORDER_SEED)}\t{state_key}\t{action_id}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def reorder_legal_transitions_for_candidate_bias(
    state: State,
    legal: List[Tuple[Action, State]],
) -> List[Tuple[Action, State]]:
    if not bool(CANDIDATE_ORDER_RANDOMIZE) or len(legal) <= 1:
        return legal
    state_key = (
        f"{state.task}\t{state.data.get('sentence_id', '')}\t{state.step}\t"
        f"{state.canonical_signature()}"
    )
    return sorted(
        legal,
        key=lambda pair: stable_candidate_order_key(state_key, str(pair[0].aid)),
    )


def resolve_latest_shared_point_cache_key() -> Optional[str]:
    root = os.path.join(DATASET_CACHE_ROOT, "shared_points")
    if not os.path.isdir(root):
        return None
    best_mtime = -1.0
    best_key: Optional[str] = None
    for name in os.listdir(root):
        cache_dir = os.path.join(root, name)
        if not os.path.isdir(cache_dir):
            continue
        meta_path = os.path.join(cache_dir, "meta.json")
        train_path = shared_point_dataset_cache_split_path(cache_dir, "train")
        dev_path = shared_point_dataset_cache_split_path(cache_dir, "dev")
        test_path = shared_point_dataset_cache_split_path(cache_dir, "test")
        if not (os.path.exists(meta_path) and os.path.exists(train_path) and os.path.exists(dev_path) and os.path.exists(test_path)):
            continue
        try:
            hit = validate_shared_point_dataset_cache_hit(
                meta_path=meta_path,
                cache_key=str(name),
                train_path=train_path,
                dev_path=dev_path,
                test_path=test_path,
                context="[SHARED-CACHE]",
            )
            ensure_shared_cache_payload_compatible(
                dict((hit.get("payload", {}) if isinstance(hit, dict) else {}) or {}),
                shared_cache_key=str(name),
            )
            mtime = os.path.getmtime(meta_path)
        except Exception:
            continue
        if mtime > best_mtime:
            best_mtime = mtime
            best_key = str(name)
    return best_key


def load_shared_point_cache_record(shared_cache_key: str) -> Dict[str, Any]:
    key = str(shared_cache_key or "").strip()
    if not key:
        raise ValueError("shared_cache_key is required.")
    cache_dir = shared_point_dataset_cache_dir(key)
    meta_path = os.path.join(cache_dir, "meta.json")
    train_path = shared_point_dataset_cache_split_path(cache_dir, "train")
    dev_path = shared_point_dataset_cache_split_path(cache_dir, "dev")
    test_path = shared_point_dataset_cache_split_path(cache_dir, "test")
    if not (
        os.path.exists(meta_path)
        and os.path.exists(train_path)
        and os.path.exists(dev_path)
        and os.path.exists(test_path)
    ):
        raise FileNotFoundError(
            f"[SHARED-CACHE] Missing cache artifacts for key={key} under {cache_dir}. "
            f"Required: {meta_path}, {train_path}, {dev_path}, {test_path}"
        )

    hit = validate_shared_point_dataset_cache_hit(
        meta_path=meta_path,
        cache_key=key,
        train_path=train_path,
        dev_path=dev_path,
        test_path=test_path,
        context="[SHARED-CACHE]",
    )
    meta = dict(hit.get("meta", {}) or {})
    rows = dict(hit.get("rows", {}) or {})
    examples = dict(hit.get("examples", {}) or {})
    payload = dict(hit.get("payload", {}) or {})
    paths = dict(meta.get("paths", {}) or {})
    if not paths:
        paths = {"train": train_path, "dev": dev_path, "test": test_path}

    return {
        "cache_key": key,
        "cache_dir": cache_dir,
        "meta_path": meta_path,
        "meta": meta,
        "payload": payload,
        "rows": {
            "train": int(rows.get("train", 0)),
            "dev": int(rows.get("dev", 0)),
            "test": int(rows.get("test", 0)),
        },
        "examples": {
            "train": int(examples.get("train", 0)),
            "dev": int(examples.get("dev", 0)),
            "test": int(examples.get("test", 0)),
        },
        "paths": {
            "train": str(paths.get("train", train_path)),
            "dev": str(paths.get("dev", dev_path)),
            "test": str(paths.get("test", test_path)),
        },
    }


def resolve_shared_point_cache_record_for_training(
    dataset: str,
    max_examples: int = 0,
    shared_cache_key: str = "",
) -> Dict[str, Any]:
    """
    Resolve a shared-point cache record for training-time cache lookup without
    requiring local dataset bytes.
    """
    want_dataset = str(dataset or "").strip().lower()
    want_max_examples = int(max_examples)
    want_guard_payload = current_decision_steps_guard_payload()
    want_cap_payload = symbolic_candidate_cache_payload()

    requested_key = str(shared_cache_key or "").strip()
    if requested_key:
        rec = load_shared_point_cache_record(requested_key)
        payload = dict(rec.get("payload", {}) or {})
        ensure_shared_cache_payload_compatible(payload, shared_cache_key=requested_key)
        rec_dataset = str(payload.get("dataset", "")).strip().lower()
        rec_max_examples = int(payload.get("max_examples", 0))
        rec_guard_payload = guard_payload_from_cache_payload(payload)
        if want_dataset and rec_dataset != want_dataset:
            raise ValueError(
                f"[SHARED-CACHE] dataset mismatch for key={requested_key}: "
                f"{rec_dataset} != {want_dataset}"
            )
        if rec_max_examples != want_max_examples:
            raise ValueError(
                f"[SHARED-CACHE] max_examples mismatch for key={requested_key}: "
                f"{rec_max_examples} != {want_max_examples}"
            )
        if rec_guard_payload != want_guard_payload:
            raise ValueError(
                f"[SHARED-CACHE] guard config mismatch for key={requested_key}: "
                f"{rec_guard_payload} != {want_guard_payload}"
            )
        return rec

    root = os.path.join(DATASET_CACHE_ROOT, "shared_points")
    if not os.path.isdir(root):
        raise FileNotFoundError(
            f"[SHARED-CACHE] shared cache root not found: {root}. "
            "Run build_shared/build_cache first."
        )

    candidates: List[Tuple[float, str]] = []
    for name in os.listdir(root):
        cache_dir = os.path.join(root, name)
        if not os.path.isdir(cache_dir):
            continue
        meta_path = os.path.join(cache_dir, "meta.json")
        if not os.path.exists(meta_path):
            continue
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = dict(json.load(f) or {})
            payload = dict(meta.get("payload", {}) or {})
            ensure_shared_cache_payload_compatible(payload, shared_cache_key=str(name))
            rec_dataset = str(payload.get("dataset", "")).strip().lower()
            rec_max_examples = int(payload.get("max_examples", 0))
            rec_guard_payload = guard_payload_from_cache_payload(payload)
            if want_dataset and rec_dataset != want_dataset:
                continue
            if rec_max_examples != want_max_examples:
                continue
            if rec_guard_payload != want_guard_payload:
                continue
            mtime = float(os.path.getmtime(meta_path))
            candidates.append((mtime, str(name)))
        except Exception:
            continue

    if not candidates:
        raise FileNotFoundError(
            "[SHARED-CACHE] no matching shared cache found. "
            f"Need dataset={want_dataset!r}, max_examples={want_max_examples}, "
            f"guard={want_guard_payload}, candidate_caps={want_cap_payload}. "
            "Build cache first with:\n"
            f"python -m src.lambda_DRT --cmd build_cache --dataset {want_dataset}"
            + (f" --sft-max-examples {want_max_examples}" if want_max_examples > 0 else "")
        )

    candidates.sort(key=lambda x: x[0], reverse=True)
    picked_key = candidates[0][1]
    return load_shared_point_cache_record(picked_key)


def normalize_for_overlap(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip().lower())


def row_normalized_text_for_overlap(row: Dict[str, Any]) -> str:
    return normalize_for_overlap(row.get("raw_text", row.get("sentence", row.get("raw", row.get("text", "")))))


def iter_jsonl_rows(path: str) -> Iterator[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            if isinstance(obj, dict):
                yield obj


def iter_jsonl_rows_strict(path: str, *, context: str) -> Iterator[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        for lineno, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception as exc:
                raise ValueError(f"[{context}] invalid JSON at {path}:{lineno}: {type(exc).__name__}: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"[{context}] non-object JSONL row at {path}:{lineno}")
            yield obj


def count_zero_gold_rows_by_split(paths: Dict[str, Any], *, context: str = "ZERO-GOLD") -> Dict[str, int]:
    zero_gold: Dict[str, int] = {}
    for split_name, path_obj in paths.items():
        path = str(path_obj or "")
        if not path or not os.path.exists(path):
            continue
        no_gold = 0
        for row in iter_jsonl_rows_strict(path, context=f"{context} zero-gold scan {split_name}"):
            gold_mask = [bool(x) for x in row.get("gold_mask", [])]
            if not gold_mask or int(sum(gold_mask)) <= 0:
                no_gold += 1
        if no_gold > 0:
            zero_gold[str(split_name)] = int(no_gold)
    return zero_gold


def ensure_no_zero_gold_rows(paths: Dict[str, Any], *, context: str) -> Dict[str, int]:
    zero_gold = count_zero_gold_rows_by_split(paths, context=context)
    if zero_gold:
        raise ValueError(
            f"[{context}] shared cache contains zero-gold decision rows: {zero_gold}. "
            "This means the exact oracle action is absent from the legal candidate set; "
            "fix candidate caps/provider scheduling before training."
        )
    return {"train": 0, "dev": 0, "test": 0}


class JsonlDatasetView:
    """
    Lightweight iterable view over a JSONL file with optional row-count hint.
    Avoids loading the full dataset into memory.
    """

    def __init__(self, path: str, rows_hint: int = 0):
        self.path = str(path)
        self._rows_hint = int(max(0, rows_hint))

    def __len__(self) -> int:
        if self._rows_hint <= 0:
            self._rows_hint = count_jsonl_nonempty_rows(self.path)
        return int(self._rows_hint)

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        return iter_jsonl_rows(self.path)

# ================================================================
# Repro
# ================================================================
def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ================================================================
# Checkpoints
# ================================================================
def _collect_run_dirs(search_roots: List[str], prefixes: Tuple[str, ...]) -> List[Tuple[float, str]]:
    seen: Set[str] = set()
    runs: List[Tuple[float, str]] = []
    for root in search_roots:
        if not root or not os.path.isdir(root):
            continue
        for d in os.listdir(root):
            full = os.path.join(root, d)
            if full in seen:
                continue
            if os.path.isdir(full) and any(d.startswith(pfx) for pfx in prefixes):
                runs.append((os.path.getmtime(full), full))
                seen.add(full)
    runs.sort(key=lambda x: x[0], reverse=True)
    return runs


def _resolve_best_or_epoch(run_dir: str) -> Optional[str]:
    def _usable(path: str) -> bool:
        if not path or not os.path.isdir(path):
            return False
        for root in (path, os.path.join(path, "adapters")):
            if adapter_checkpoint_complete(root):
                return True
            for name in ("policy", "default", "ref"):
                if adapter_checkpoint_complete(os.path.join(root, name)):
                    return True
        return False

    def _checkpoint_mtime(path: str) -> float:
        mtimes = [float(os.path.getmtime(path))]
        for root in (path, os.path.join(path, "adapters")):
            cfg = os.path.join(root, "adapter_config.json")
            weights = [
                os.path.join(root, name)
                for name in ("adapter_model.safetensors", "adapter_model.bin", "pytorch_model.bin")
                if os.path.exists(os.path.join(root, name))
            ]
            if os.path.exists(cfg):
                mtimes.append(float(os.path.getmtime(cfg)))
            mtimes.extend(float(os.path.getmtime(w)) for w in weights)
            for name in ("policy", "default", "ref"):
                cfg = os.path.join(root, name, "adapter_config.json")
                weights = [
                    os.path.join(root, name, weight_name)
                    for weight_name in ("adapter_model.safetensors", "adapter_model.bin", "pytorch_model.bin")
                    if os.path.exists(os.path.join(root, name, weight_name))
                ]
                if os.path.exists(cfg):
                    mtimes.append(float(os.path.getmtime(cfg)))
                mtimes.extend(float(os.path.getmtime(w)) for w in weights)
        return max(mtimes)

    best = os.path.join(run_dir, "best")
    if os.path.isdir(best):
        bj = os.path.join(best, "best.json")
        if os.path.exists(bj):
            try:
                with open(bj, "r", encoding="utf-8") as f:
                    data = json.load(f)
                recorded_best = resolve_recorded_artifact_path(str(data.get("best_dir", "")), run_dir)
                if recorded_best and _usable(recorded_best):
                    return recorded_best
            except Exception:
                pass
        if _usable(best):
            return best

    epoch_dirs = [
        os.path.join(run_dir, x)
        for x in os.listdir(run_dir)
        if x.startswith("epoch_") and os.path.isdir(os.path.join(run_dir, x))
    ]
    epoch_dirs = [d for d in epoch_dirs if _usable(d)]
    if epoch_dirs:
        epoch_dirs.sort(key=lambda p: (_checkpoint_mtime(p), p))
        return epoch_dirs[-1]
    return None


def _run_manifest_seed(run_dir: str) -> Optional[int]:
    try:
        data = _read_json_file(os.path.join(run_dir, "run_manifest.json"))
        if not data:
            return None
        return int(data.get("seed", SEED))
    except Exception:
        return None


def _run_experiment_tag(run_dir: str) -> str:
    manifest = _read_json_file(os.path.join(run_dir, "run_manifest.json"))
    compute = _read_json_file(os.path.join(run_dir, "compute_summary.json"))
    return str(manifest.get("experiment_tag", compute.get("experiment_tag", "")) or "").strip()


def _run_shared_cache_key(run_dir: str) -> str:
    manifest = _read_json_file(os.path.join(run_dir, "run_manifest.json"))
    compute = _read_json_file(os.path.join(run_dir, "compute_summary.json"))
    return str(compute.get("shared_cache_key", manifest.get("shared_cache_key", "")) or "").strip()


def _checkpoint_run_dir(path: str) -> str:
    cur = os.path.abspath(resolve_recorded_artifact_path(str(path or "")))
    if os.path.isfile(cur):
        cur = os.path.dirname(cur)
    for _ in range(8):
        if os.path.exists(os.path.join(cur, "run_manifest.json")) or os.path.basename(cur).startswith("sft_run_"):
            return cur
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent
    return ""


def _checkpoint_shared_cache_key(path: str) -> str:
    run_dir = _checkpoint_run_dir(path)
    return _run_shared_cache_key(run_dir) if run_dir else ""


def require_grpo_ref_cache_match() -> bool:
    return env_flag("GRPO_REF_REQUIRE_CACHE_MATCH", default=True)


def require_complete_checkpoint_runs() -> bool:
    return env_flag("REQUIRE_COMPLETE_CHECKPOINT_RUNS", default=True)


def _checkpoint_run_complete(run_dir: str) -> bool:
    compute = _read_json_file(os.path.join(run_dir, "compute_summary.json"))
    status = _read_json_file(os.path.join(run_dir, "status.json"))
    return bool(compute) and str(status.get("stage", "")).strip().lower() == "done"


def get_latest_checkpoint(root: str = SEQ_CKPT_ROOT) -> Optional[str]:
    """
    Finds latest usable run dir from checkpoint storage:
      <cache_root>/lambda_DRT/sft/sft_run_*
      <cache_root>/lambda_DRT/grpo/grpo_run_*
    Falls back to legacy local cache paths for compatibility.
    """
    search_roots = [
        os.path.join(root, "sft"),
        os.path.join(root, "grpo"),
        root,
        os.path.join(LEGACY_SEQ_CKPT_ROOT, "sft"),
        os.path.join(LEGACY_SEQ_CKPT_ROOT, "grpo"),
        LEGACY_SEQ_CKPT_ROOT,
        CKPT_ROOT,  # legacy flat compatibility
    ]
    runs = _collect_run_dirs(search_roots, prefixes=("sft_run_", "grpo_run_"))
    require_complete = require_complete_checkpoint_runs()
    for _, run_dir in runs:
        if require_complete and not _checkpoint_run_complete(run_dir):
            continue
        resolved = _resolve_best_or_epoch(run_dir)
        if resolved:
            return resolved
    return None


def get_latest_sft_checkpoint(
    root: str = SEQ_CKPT_ROOT,
    seed_filter: Optional[int] = None,
    shared_cache_key_filter: str = "",
    experiment_tag_filter: str = "",
) -> Optional[str]:
    search_roots = [
        os.path.join(root, "sft"),
        root,
        os.path.join(LEGACY_SEQ_CKPT_ROOT, "sft"),
        LEGACY_SEQ_CKPT_ROOT,
        CKPT_ROOT,  # legacy flat compatibility
    ]
    runs = _collect_run_dirs(search_roots, prefixes=("sft_run_",))
    require_complete = require_complete_checkpoint_runs()
    for _, run_dir in runs:
        if require_complete and not _checkpoint_run_complete(run_dir):
            continue
        if seed_filter is not None and _run_manifest_seed(run_dir) != int(seed_filter):
            continue
        if shared_cache_key_filter and _run_shared_cache_key(run_dir) != str(shared_cache_key_filter):
            continue
        if experiment_tag_filter and _run_experiment_tag(run_dir) != str(experiment_tag_filter):
            continue
        resolved = _resolve_best_or_epoch(run_dir)
        if resolved:
            return resolved
    return None


def resolve_latest_checkpoint():
    return get_latest_checkpoint(SEQ_CKPT_ROOT)


def resolve_latest_sft_checkpoint(shared_cache_key: str = ""):
    seed_raw = str(os.environ.get("GRPO_REF_SEED", os.environ.get("SFT_CHECKPOINT_SEED", ""))).strip()
    cache_filter = str(
        os.environ.get("GRPO_REF_SHARED_CACHE_KEY", os.environ.get("SFT_CHECKPOINT_SHARED_CACHE_KEY", shared_cache_key))
        or ""
    ).strip()
    tag_filter = str(os.environ.get("GRPO_REF_EXPERIMENT_TAG", os.environ.get("SFT_CHECKPOINT_EXPERIMENT_TAG", "")) or "").strip()
    if seed_raw:
        try:
            seed = int(seed_raw)
        except Exception:
            seed = None
        if seed is not None:
            matched = get_latest_sft_checkpoint(
                SEQ_CKPT_ROOT,
                seed_filter=seed,
                shared_cache_key_filter=cache_filter,
                experiment_tag_filter=tag_filter,
            )
            if matched:
                log_info(
                    f"[ckpt] resolved latest SFT checkpoint for seed={seed} "
                    f"shared_cache_key={cache_filter or '*'} experiment_tag={tag_filter or '*'}: {matched}"
                )
                return matched
            if env_flag("SFT_CHECKPOINT_SEED_STRICT", default=True):
                log_info(
                    f"[ckpt] no SFT checkpoint matched seed={seed} "
                    f"shared_cache_key={cache_filter or '*'} experiment_tag={tag_filter or '*'}; "
                    "strict seed/cache matching is enabled"
                )
                return None
            log_info(
                f"[ckpt] no SFT checkpoint matched seed={seed} "
                f"shared_cache_key={cache_filter or '*'} experiment_tag={tag_filter or '*'}; "
                "falling back to latest SFT checkpoint because SFT_CHECKPOINT_SEED_STRICT=0"
            )
    return get_latest_sft_checkpoint(
        SEQ_CKPT_ROOT,
        shared_cache_key_filter=cache_filter,
        experiment_tag_filter=tag_filter,
    )


# ================================================================
# Framework: State / Action
# ================================================================
class SemType:
    def render(self) -> str:
        raise NotImplementedError

    def __str__(self) -> str:
        return self.render()


@dataclass(frozen=True)
class AtomicType(SemType):
    name: str

    def render(self) -> str:
        return self.name


@dataclass(frozen=True)
class FuncType(SemType):
    arg: SemType
    ret: SemType

    def render(self) -> str:
        return f"({self.arg.render()} -> {self.ret.render()})"


TYPE_E = AtomicType("e")
TYPE_EV = AtomicType("ev")
TYPE_T = AtomicType("t")


class Term:
    def render(self) -> str:
        raise NotImplementedError

    def __str__(self) -> str:
        return self.render()


@dataclass(frozen=True)
class Var(Term):
    name: str
    sem_type: SemType

    def render(self) -> str:
        return self.name


@dataclass(frozen=True)
class Const(Term):
    name: str
    sem_type: SemType

    def render(self) -> str:
        return self.name


@dataclass(frozen=True)
class App(Term):
    fn: Term
    arg: Term

    def render(self) -> str:
        return f"{self.fn.render()}({self.arg.render()})"


@dataclass(frozen=True)
class Lambda(Term):
    var: Var
    body: Term

    def render(self) -> str:
        return f"lambda {self.var.render()}. {self.body.render()}"


@dataclass
class DRSRef:
    rid: str
    sem_type: SemType
    lexeme: str = ""


@dataclass(frozen=True)
class DRSCond:
    predicate: str
    args: Tuple[str, ...]

    def render(self) -> str:
        return f"{self.predicate}({', '.join(self.args)})"

    def canonical_key(self) -> Tuple[str, Tuple[str, ...]]:
        return self.predicate, tuple(self.args)


@dataclass
class PartialDRS:
    refs: Dict[str, DRSRef] = field(default_factory=dict)
    conditions: List[DRSCond] = field(default_factory=list)
    attachments: Dict[str, str] = field(default_factory=dict)  # pp_id -> target rid
    boxes: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    discourse_segments: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    structure_links: List[Tuple[str, str, str]] = field(default_factory=list)

    def clone(self) -> "PartialDRS":
        return deepcopy(self)

    def add_ref(self, rid: str, sem_type: SemType, lexeme: str = "") -> bool:
        if rid in self.refs:
            return False
        self.refs[rid] = DRSRef(rid=rid, sem_type=sem_type, lexeme=lexeme)
        return True

    def ref_type(self, rid: str) -> Optional[str]:
        ref = self.refs.get(rid)
        if not ref:
            return None
        return ref.sem_type.render()

    def add_condition(self, predicate: str, args: Tuple[str, ...]) -> None:
        cond = DRSCond(predicate=predicate, args=args)
        if cond not in self.conditions:
            self.conditions.append(cond)
            self.canonicalize()

    def attach_modifier(self, pp_id: str, target_rid: str, role: str) -> bool:
        if pp_id in self.attachments:
            return False
        if target_rid not in self.refs:
            return False
        self.attachments[pp_id] = target_rid
        self.add_condition(role, (target_rid,))
        return True

    def add_box(self, bid: str, kind: str = "scope_box") -> bool:
        if bid in self.boxes:
            return False
        self.boxes[bid] = {"kind": str(kind or "scope_box"), "closed": False}
        return True

    def close_box(self, bid: str) -> bool:
        box = self.boxes.get(bid)
        if not box or bool(box.get("closed", False)):
            return False
        box["closed"] = True
        return True

    def add_discourse_segment(self, seg_id: str, kind: str = "discourse_segment") -> bool:
        if seg_id in self.discourse_segments:
            return False
        self.discourse_segments[seg_id] = {"kind": str(kind or "discourse_segment")}
        return True

    def add_structure_link(self, label: str, src: str, dst: str) -> None:
        triple = (str(label or "link"), str(src or ""), str(dst or ""))
        if triple[1] == "" or triple[2] == "":
            return
        if triple not in self.structure_links:
            self.structure_links.append(triple)
            self.structure_links.sort()

    def canonicalize(self) -> None:
        self.conditions.sort(key=lambda c: c.canonical_key())

    def render_skeleton(self, pending_units: List[Dict[str, Any]]) -> str:
        ref_bits = [
            f"{rid}:{ref.sem_type.render()}[{ref.lexeme}]".strip()
            for rid, ref in sorted(self.refs.items())
        ]
        cond_bits = [c.render() for c in self.conditions]
        pending_bits = []
        for unit in pending_units:
            if unit.get("resolved"):
                continue
            if unit.get("kind") == "node":
                pending_bits.append(
                    f'{unit.get("uid","?")}:node[{unit.get("lemma","?")}.{unit.get("pos","?")}]'
                )
            elif unit.get("kind") == "edge":
                pending_bits.append(
                    f'{unit.get("uid","?")}:edge[{unit.get("relation_norm","rel")} '
                    f'{unit.get("anchor_idx","?")}->{unit.get("target_idx","?")}]'
                )
            else:
                pending_bits.append(f'{unit.get("uid","?")}:{unit.get("kind","?")}')
        attach_bits = [f"{pp}->{tgt}" for pp, tgt in sorted(self.attachments.items())]
        box_bits = [
            f"{bid}:{str(meta.get('kind', 'scope_box'))}[{'closed' if bool(meta.get('closed', False)) else 'open'}]"
            for bid, meta in sorted(self.boxes.items())
        ]
        seg_bits = [
            f"{seg_id}:{str(meta.get('kind', 'discourse_segment'))}"
            for seg_id, meta in sorted(self.discourse_segments.items())
        ]
        link_bits = [f"{label}({src}->{dst})" for label, src, dst in sorted(self.structure_links)]
        return (
            f"refs=[{'; '.join(ref_bits) if ref_bits else 'none'}], "
            f"conds=[{'; '.join(cond_bits) if cond_bits else 'none'}], "
            f"pending=[{'; '.join(pending_bits) if pending_bits else 'none'}], "
            f"attachments=[{'; '.join(attach_bits) if attach_bits else 'none'}], "
            f"boxes=[{'; '.join(box_bits) if box_bits else 'none'}], "
            f"segments=[{'; '.join(seg_bits) if seg_bits else 'none'}], "
            f"links=[{'; '.join(link_bits) if link_bits else 'none'}]"
        )


def canonical_drs_signature(drs: PartialDRS) -> Dict[str, Any]:
    """
    Alpha-normalized structural signature for internal DRS equivalence checks.

    This is not a replacement for an official PMB/Counter scorer, but it is a
    stronger paper-run metric than replaying oracle action ids because it
    compares the final constructed semantic object after normalizing generated
    referent/box/segment names.
    """
    def _norm(s: Any) -> str:
        return re.sub(r"\s+", " ", str(s or "").strip().lower())

    ref_items = sorted(
        (
            str(rid),
            str(ref.sem_type.render()),
            _norm(ref.lexeme),
        )
        for rid, ref in drs.refs.items()
    )
    ref_items = sorted(ref_items, key=lambda x: (x[1], x[2], x[0]))
    ref_map = {rid: f"r{i}" for i, (rid, _, _) in enumerate(ref_items)}

    box_items = sorted(
        (
            str(bid),
            str(meta.get("kind", "scope_box")),
            bool(meta.get("closed", False)),
        )
        for bid, meta in drs.boxes.items()
    )
    box_map = {bid: f"b{i}" for i, (bid, _, _) in enumerate(box_items)}

    seg_items = sorted(
        (
            str(seg_id),
            str(meta.get("kind", "discourse_segment")),
        )
        for seg_id, meta in drs.discourse_segments.items()
    )
    seg_map = {seg_id: f"s{i}" for i, (seg_id, _) in enumerate(seg_items)}

    def _map_arg(arg: Any) -> str:
        s = str(arg)
        if s in ref_map:
            return ref_map[s]
        if s in box_map:
            return box_map[s]
        if s in seg_map:
            return seg_map[s]
        return s

    conditions = sorted(
        (_norm(cond.predicate), tuple(_map_arg(a) for a in cond.args))
        for cond in drs.conditions
    )
    attachments = sorted((str(pp), _map_arg(tgt)) for pp, tgt in drs.attachments.items())
    boxes = sorted((box_map[bid], kind, closed) for bid, kind, closed in box_items)
    segments = sorted((seg_map[seg_id], kind) for seg_id, kind in seg_items)
    links = sorted(
        (_norm(label), _map_arg(src), _map_arg(dst))
        for label, src, dst in drs.structure_links
    )
    refs = sorted((ref_map[rid], typ, lex) for rid, typ, lex in ref_items)
    return {
        "refs": refs,
        "conditions": conditions,
        "attachments": attachments,
        "boxes": boxes,
        "segments": segments,
        "structure_links": links,
    }


def drs_signature_f1(pred: Dict[str, Any], gold: Dict[str, Any]) -> Dict[str, float]:
    pred_atoms: Set[Tuple[str, str]] = set()
    gold_atoms: Set[Tuple[str, str]] = set()
    for field in ("refs", "conditions", "attachments", "boxes", "segments", "structure_links"):
        pred_atoms.update((field, json.dumps(x, sort_keys=True, ensure_ascii=False)) for x in pred.get(field, []))
        gold_atoms.update((field, json.dumps(x, sort_keys=True, ensure_ascii=False)) for x in gold.get(field, []))
    if not pred_atoms and not gold_atoms:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    inter = len(pred_atoms & gold_atoms)
    precision = float(inter / max(1, len(pred_atoms)))
    recall = float(inter / max(1, len(gold_atoms)))
    f1 = 0.0 if precision + recall <= 0.0 else float(2.0 * precision * recall / (precision + recall))
    return {"precision": precision, "recall": recall, "f1": f1}


@dataclass
class SequentialState:
    """
    Sequential lambda-DRT transition state.
    Keeps both explicit fields and `data` for compatibility with existing builders.
    """

    task: str
    data: Dict[str, Any]
    step: int = 0
    done: bool = False
    partial_drs: PartialDRS = field(default_factory=PartialDRS)
    pending_semantic_units: List[Dict[str, Any]] = field(default_factory=list)
    available_targets: List[str] = field(default_factory=list)
    constructed_refs: List[str] = field(default_factory=list)
    constructed_events: List[str] = field(default_factory=list)
    history: List[str] = field(default_factory=list)
    gold_trace_info: Dict[str, Any] = field(default_factory=dict)

    def clone(self) -> "SequentialState":
        return SequentialState(
            task=self.task,
            data=deepcopy(self.data),
            step=self.step,
            done=self.done,
            partial_drs=self.partial_drs.clone(),
            pending_semantic_units=deepcopy(self.pending_semantic_units),
            available_targets=list(self.available_targets),
            constructed_refs=list(self.constructed_refs),
            constructed_events=list(self.constructed_events),
            history=list(self.history),
            gold_trace_info=deepcopy(self.gold_trace_info),
        )

    def unresolved_units(self) -> List[Dict[str, Any]]:
        return [u for u in self.pending_semantic_units if not u.get("resolved")]

    def canonical_signature(self) -> str:
        self.partial_drs.canonicalize()
        conds = sorted([c.canonical_key() for c in self.partial_drs.conditions])
        lambda_slots = sorted(
            [
                (
                    str(s.get("slot_uid", "")),
                    bool(s.get("resolved", False)),
                    str(s.get("anchor_rid", "")),
                    str(s.get("gold_target_rid", "")),
                    str(s.get("chosen_target_rid", "")),
                )
                for s in (self.data.get("lambda_slots") or [])
            ]
        )
        pieces = {
            "events": sorted(self.constructed_events),
            "refs": sorted(self.constructed_refs),
            "conditions": conds,
            "attachments": sorted(self.partial_drs.attachments.items()),
            "boxes": sorted(
                [
                    (bid, str(meta.get("kind", "scope_box")), bool(meta.get("closed", False)))
                    for bid, meta in self.partial_drs.boxes.items()
                ]
            ),
            "segments": sorted(
                [
                    (seg_id, str(meta.get("kind", "discourse_segment")))
                    for seg_id, meta in self.partial_drs.discourse_segments.items()
                ]
            ),
            "links": sorted(
                [
                    (str(label), str(src), str(dst))
                    for label, src, dst in self.partial_drs.structure_links
                ]
            ),
            "pending": sorted(
                [(u.get("uid", ""), bool(u.get("resolved"))) for u in self.pending_semantic_units]
            ),
            "lambda_slots": lambda_slots,
        }
        return json.dumps(pieces, ensure_ascii=True, sort_keys=True)


@dataclass
class SequentialAction:
    """
    Typed sequential semantic operation.
    `aid` must be stable within one state's candidate set.
    """

    aid: str
    kind: str
    payload: Dict[str, Any]
    name: str = ""
    typed_signature: str = ""
    input_types: List[str] = field(default_factory=list)
    output_type: Optional[str] = None
    target_ids: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.name:
            self.name = self.kind.lower()

    def render(self) -> str:
        bits = {
            "kind": self.kind,
            "typed_signature": self.typed_signature,
            "input_types": self.input_types,
            "output_type": self.output_type,
            "targets": self.target_ids,
            "payload": self.payload,
        }
        return f"{self.aid} ({self.name}): {json.dumps(bits, ensure_ascii=False)}"

    def debug_render(self) -> str:
        return self.render()


# Backward-compatible aliases used by the rest of this file.
State = SequentialState
Action = SequentialAction


# ================================================================
# Provider Interface
# ================================================================
class Provider:
    """
    Dataset/task adapter.

    In the "full vision", Provider implements constructor+verifier:
    - enumerate_actions(state)        -> candidate actions (constructor)
    - verify_and_apply(state, action) -> returns new_state or None (verifier + transition)
    """

    name: str = "base"

    def parse_examples(self, training_bytes: bytes, dev_bytes: bytes, test_bytes: bytes) -> Tuple[List[Any], List[Any], List[Any]]:
        raise NotImplementedError

    def init_state(self, ex: Any) -> State:
        raise NotImplementedError

    def enumerate_actions(self, state: State) -> List[Action]:
        raise NotImplementedError

    def verify_and_apply(self, state: State, action: Action) -> Optional[State]:
        raise NotImplementedError

    def build_oracle_trace(self, ex: Any, state: Optional[State] = None) -> List[Dict[str, Any]]:
        raise NotImplementedError

    def gold_action_ids(
        self,
        ex: Any,
        state: State,
        actions: List[Action],
        oracle_step: int = 0,
    ) -> List[str]:
        raise NotImplementedError

    def semantic_preference_score(
        self,
        ex: Any,
        state: State,
        action: Action,
        oracle_step: int = 0,
    ) -> float:
        """
        Graded semantic preference in [0, 1].
        This is semantic supervision; it intentionally does not inspect syntax trees.
        """
        return 0.0


@dataclass
class FullDRTExample:
    sid: str
    raw_text: str
    sbn_text: str
    metadata: Dict[str, Any] = field(default_factory=dict)


class FullDRTSemanticProvider(Provider):
    """
    Full-DRT (SBN-derived) sequential provider.
    This leaves PP-only mode and optimizes over whole-structure construction steps.
    """

    name = STAGE_TAG_FULL_DRT
    _concept_re = re.compile(r"^[A-Za-z0-9_-]+\.(n|v|a|r|s)\.\d{2}$")
    _offset_re = re.compile(r"^[+\-<>]\d+$")
    _non_semantic_rel = {
        "EQU",
        "NEQ",
        "MOR",
        "LES",
        "APX",
    }
    _scope_rel = {"NEGATION", "NECESSITY", "POSSIBILITY", "CONJUNCTION", "DISJUNCTION"}
    _discourse_rel = {"CONTRAST", "ELABORATION", "CONTINUATION", "CONSEQUENCE", "COMMENTARY"}
    _anaphora_rel = {"ANA"}
    _temporal_rel = {"Time", "Start", "Finish", "Duration", "TPR", "TSU", "TIN", "TAB", "TCT"}
    _modifier_rel = {"AttributeOf", "Attribute", "Degree", "Manner", "Colour", "Title", "Order"}
    _scope_box_families = {"scope_disambiguation"}
    _discourse_segment_families = {"discourse_relation"}
    _argument_rel = {
        "Agent",
        "Theme",
        "Patient",
        "Experiencer",
        "Stimulus",
        "Recipient",
        "Beneficiary",
        "Causer",
        "Co-Agent",
        "Co-Theme",
        "Pivot",
        "Topic",
        "Source",
        "Destination",
        "Instrument",
        "Goal",
        "Path",
        "Location",
        "Value",
        "Quantity",
        "Result",
        "Creator",
        "User",
        "PartOf",
        "Of",
        "Role",
        "Sub",
        "SubOf",
        "ContentOf",
    }

    @staticmethod
    def _normalize_symbol(text: str, fallback: str) -> str:
        s = "".join(ch.lower() if (ch.isalnum() or ch == "_") else "_" for ch in str(text))
        while "__" in s:
            s = s.replace("__", "_")
        s = s.strip("_")
        return s or fallback

    @staticmethod
    def _node_semantic_class(pos: str, lemma: str) -> str:
        p = str(pos or "").lower()
        l = str(lemma or "").lower()
        if p == "v":
            return "event"
        if l in {
            "time",
            "date",
            "day",
            "month",
            "year",
            "hour",
            "minute",
            "second",
            "week",
            "today",
            "yesterday",
            "tomorrow",
        }:
            return "time"
        if p == "a":
            return "attribute"
        if p == "r":
            return "manner"
        if p == "s":
            return "state"
        return "entity"

    @staticmethod
    def _node_ref_type(pos: str) -> SemType:
        return TYPE_EV if str(pos or "").lower() == "v" else TYPE_E

    @staticmethod
    def _normalize_binding_kind(kind: str) -> str:
        return str(kind)

    @classmethod
    def _is_semantic_relation(cls, rel: str) -> bool:
        if rel.endswith("_rel"):
            return True
        if not rel:
            return False
        if rel in cls._non_semantic_rel:
            return False
        return rel[0].isupper()

    @staticmethod
    def _offset_to_delta(token: str) -> Optional[int]:
        if not token:
            return None
        m = token[0]
        if m not in {"+", "-", "<", ">"}:
            return None
        try:
            v = int(token[1:])
        except Exception:
            return None
        if m in {"+", "<"}:
            return v
        return -v

    @classmethod
    def _relation_family(cls, rel: str) -> str:
        if rel in cls._scope_rel:
            return "scope_disambiguation"
        if rel in cls._discourse_rel:
            return "discourse_relation"
        if rel in cls._anaphora_rel:
            return "anaphora_resolution"
        if rel in cls._temporal_rel:
            return "temporal_attachment"
        if rel in cls._modifier_rel:
            return "modifier_attachment"
        if rel in cls._argument_rel:
            return "argument_structure"
        if rel.endswith("_rel"):
            return "prepositional_attachment"
        return "semantic_relation"

    @staticmethod
    def _edge_kind_for_family(family: str) -> str:
        mapping = {
            "scope_disambiguation": "RESOLVE_SCOPE",
            "discourse_relation": "ADD_DISCOURSE_EDGE",
            "anaphora_resolution": "BIND_ANAPHORA",
            "temporal_attachment": "ADD_TEMPORAL_EDGE",
            "modifier_attachment": "ADD_MODIFIER_EDGE",
            "argument_structure": "ADD_ARGUMENT_EDGE",
            "prepositional_attachment": "ADD_SEMANTIC_EDGE",
            "semantic_relation": "ADD_SEMANTIC_EDGE",
        }
        return mapping.get(family, "ADD_SEMANTIC_EDGE")

    @classmethod
    def _structure_kind_for_family(cls, family: str) -> str:
        if family in cls._scope_box_families:
            return "scope_box"
        if family in cls._discourse_segment_families:
            return "discourse_segment"
        return ""

    @classmethod
    def _binding_kind_for_family(cls, family: str) -> str:
        if str(family) == "anaphora_resolution":
            return "BIND_ANAPHORA_TARGET"
        if cls._structure_kind_for_family(family):
            return "BIND_SCOPE_TARGET"
        if str(family) == "argument_structure":
            return "BIND_ROLE_TARGET"
        return "BIND_LAMBDA"

    @staticmethod
    def _structure_uid_for_slot(state: State, structure_kind: str) -> str:
        if structure_kind == "scope_box":
            return f"b{len(state.partial_drs.boxes) + 1}"
        if structure_kind == "discourse_segment":
            return f"d{len(state.partial_drs.discourse_segments) + 1}"
        return ""

    @staticmethod
    def _structure_anchor_label(structure_kind: str) -> str:
        if structure_kind == "scope_box":
            return "scope_anchor"
        if structure_kind == "discourse_segment":
            return "discourse_anchor"
        return "structure_anchor"

    @staticmethod
    def _structure_target_label(structure_kind: str) -> str:
        if structure_kind == "scope_box":
            return "scope_target"
        if structure_kind == "discourse_segment":
            return "discourse_target"
        return "structure_target"

    @classmethod
    def _parse_sbn_graph(cls, sbn_text: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        tokens = sbn_text.split()
        concepts: List[Dict[str, Any]] = []
        for tok_idx, tok in enumerate(tokens):
            m = cls._concept_re.match(tok)
            if not m:
                continue
            lemma = cls._normalize_symbol(tok.split(".", 1)[0], "entity")
            concepts.append(
                {
                    "concept_idx": len(concepts),
                    "token_idx": tok_idx,
                    "token": tok,
                    "pos": m.group(1),
                    "lemma": lemma,
                    "uid": f"node_{len(concepts)}",
                }
            )

        edges: List[Dict[str, Any]] = []
        for i, c in enumerate(concepts):
            span_end = concepts[i + 1]["token_idx"] if i + 1 < len(concepts) else len(tokens)
            j = c["token_idx"] + 1
            while j + 1 <= span_end - 1:
                rel = tokens[j]
                nxt = tokens[j + 1] if j + 1 < span_end else ""
                if cls._offset_re.match(nxt):
                    delta = cls._offset_to_delta(nxt)
                    if delta is None:
                        j += 2
                        continue
                    t_idx = c["concept_idx"] + delta
                    if 0 <= t_idx < len(concepts) and cls._is_semantic_relation(rel):
                        family = cls._relation_family(rel)
                        edges.append(
                            {
                                "edge_idx": len(edges),
                                "uid": f"edge_{len(edges)}",
                                "relation": rel,
                                "relation_norm": cls._normalize_symbol(rel.replace("_rel", ""), "rel"),
                                "family": family,
                                "anchor_idx": c["concept_idx"],
                                "target_idx": t_idx,
                            }
                        )
                    j += 2
                else:
                    j += 1
        return concepts, edges

    @staticmethod
    def _looks_like_jsonl(data: bytes) -> bool:
        for raw in data.splitlines():
            line = raw.decode("utf-8", errors="ignore").strip().lstrip("\ufeff")
            if not line:
                continue
            return line.startswith("{")
        return False

    @classmethod
    def _parse_jsonl_bytes(cls, data: bytes) -> List[FullDRTExample]:
        out: List[FullDRTExample] = []
        for raw in data.splitlines():
            line = raw.decode("utf-8", errors="ignore").strip().lstrip("\ufeff")
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            sid = str(obj.get("sid") or obj.get("sentence_id") or obj.get("id") or "").strip()
            sbn_text = str(obj.get("sbn_text") or obj.get("sbn") or "").strip()
            raw_text = str(obj.get("raw_text") or obj.get("raw") or "").strip()
            if not sid or not sbn_text:
                continue
            meta = {
                "dataset": obj.get("dataset", DATASET_PMB),
                "language": obj.get("language", ""),
                "split": obj.get("split", ""),
                "split_variant": obj.get("split_variant", ""),
                "source_file": obj.get("source_file", ""),
                "stage": STAGE_TAG_FULL_DRT,
                "source_stage": obj.get("stage", ""),
                "decision_type": "semantic_full_drt",
            }
            out.append(FullDRTExample(sid=sid, raw_text=raw_text, sbn_text=sbn_text, metadata=meta))
        return out

    @classmethod
    def _parse_split_sbn_bytes(cls, data: bytes) -> List[FullDRTExample]:
        # Fallback parser for raw PMB split files (id/raw/sbn triplets).
        out: List[FullDRTExample] = []
        lines = [x.decode("utf-8", errors="ignore").rstrip("\n") for x in data.splitlines()]
        i = 0
        while i < len(lines):
            while i < len(lines) and not lines[i].strip():
                i += 1
            if i >= len(lines):
                break
            sid = lines[i].strip()
            if not re.match(r"^p\d{2}/d\d{4}$", sid):
                i += 1
                continue
            if i + 2 >= len(lines):
                break
            raw_text = lines[i + 1].strip()
            sbn_text = lines[i + 2].strip()
            i += 3
            if not sbn_text:
                continue
            out.append(
                FullDRTExample(
                    sid=sid,
                    raw_text=raw_text,
                    sbn_text=sbn_text,
                    metadata={"dataset": DATASET_PMB, "decision_type": "semantic_full_drt", "stage": STAGE_TAG_FULL_DRT},
                )
            )
        return out

    @classmethod
    def _parse_examples_auto(cls, data: bytes) -> List[FullDRTExample]:
        if not data:
            return []
        if cls._looks_like_jsonl(data):
            parsed = cls._parse_jsonl_bytes(data)
            if parsed:
                return parsed
        return cls._parse_split_sbn_bytes(data)

    def parse_examples(self, training_bytes: bytes, dev_bytes: bytes, test_bytes: bytes):
        return (
            self._parse_examples_auto(training_bytes),
            self._parse_examples_auto(dev_bytes),
            self._parse_examples_auto(test_bytes),
        )

    def _refresh_compat_data(self, state: State) -> None:
        state.data["history"] = list(state.history)
        state.data["available_targets"] = list(state.available_targets)
        state.data["constructed_events"] = list(state.constructed_events)
        state.data["constructed_refs"] = list(state.constructed_refs)
        lambda_slots = list(state.data.get("lambda_slots") or [])
        unresolved_lambda = [s for s in lambda_slots if not s.get("resolved")]
        state.data["lambda_slots"] = lambda_slots
        state.data["pending_lambda_slots"] = unresolved_lambda
        state.data["unresolved_lambda_count"] = len(unresolved_lambda)
        state.data["boxes"] = deepcopy(state.partial_drs.boxes)
        state.data["discourse_segments"] = deepcopy(state.partial_drs.discourse_segments)
        state.data["structure_links"] = list(state.partial_drs.structure_links)
        state.data["open_box_count"] = sum(
            1 for meta in state.partial_drs.boxes.values() if not bool(meta.get("closed", False))
        )
        state.data["partial_semantic_skeleton"] = state.partial_drs.render_skeleton(state.pending_semantic_units)
        state.data["unresolved_count"] = len(state.unresolved_units())
        state.data["step"] = state.step

    def init_state(self, ex: FullDRTExample) -> State:
        meta = dict(ex.metadata or {})
        concepts, edges = self._parse_sbn_graph(ex.sbn_text)
        pending_units: List[Dict[str, Any]] = []
        concept_meta: Dict[int, Dict[str, Any]] = {}
        ev_i = 0
        ent_i = 0
        for c in concepts:
            pos = str(c["pos"])
            lemma = str(c["lemma"])
            if pos == "v":
                ev_i += 1
                expected_rid = f"e{ev_i}"
            else:
                ent_i += 1
                expected_rid = f"x{ent_i}"
            semantic_class = self._node_semantic_class(pos, lemma)
            concept_meta[int(c["concept_idx"])] = {
                "expected_rid": expected_rid,
                "pos": pos,
                "lemma": lemma,
                "semantic_class": semantic_class,
            }
            pending_units.append(
                {
                    "uid": c["uid"],
                    "kind": "node",
                    "concept_idx": c["concept_idx"],
                    "lemma": lemma,
                    "pos": pos,
                    "semantic_class": semantic_class,
                    "expected_rid": expected_rid,
                    "resolved": False,
                }
            )
        for e in edges:
            anchor_meta = concept_meta.get(int(e["anchor_idx"]), {})
            target_meta = concept_meta.get(int(e["target_idx"]), {})
            pending_units.append(
                {
                    "uid": e["uid"],
                    "kind": "edge",
                    "edge_idx": e["edge_idx"],
                    "relation": e["relation"],
                    "relation_norm": e["relation_norm"],
                    "family": e.get("family", "semantic_relation"),
                    "anchor_idx": e["anchor_idx"],
                    "target_idx": e["target_idx"],
                    "anchor_expected_rid": str(anchor_meta.get("expected_rid", "")),
                    "target_expected_rid": str(target_meta.get("expected_rid", "")),
                    "anchor_pos": str(anchor_meta.get("pos", "")),
                    "target_pos": str(target_meta.get("pos", "")),
                    "anchor_semantic_class": str(anchor_meta.get("semantic_class", "")),
                    "target_semantic_class": str(target_meta.get("semantic_class", "")),
                    "resolved": False,
                }
            )

        state = State(
            task=self.name,
            data={
                "sentence_id": ex.sid,
                "stage": str(meta.get("stage", STAGE_TAG_FULL_DRT)),
                "decision_type": "semantic_full_drt",
                "dataset": str(meta.get("dataset", DATASET_PMB)),
                "language": str(meta.get("language", "")),
                "split": str(meta.get("split", "")),
                "split_variant": str(meta.get("split_variant", "")),
                "source_file": str(meta.get("source_file", "")),
                "sentence": ex.raw_text.strip() or ex.sbn_text,
                "raw_text": ex.raw_text,
                "gold_sbn_text": ex.sbn_text,
                "search_space_source": "gold_sbn_graph",
                "decision_focus": "introduce_nodes",
                "concept2rid": {},
                "concept2expected_rid": {
                    str(idx): str(m.get("expected_rid", "")) for idx, m in concept_meta.items()
                },
                "concept2semantic_class": {
                    str(idx): str(m.get("semantic_class", "")) for idx, m in concept_meta.items()
                },
                "rid2node_class": {},
                "rid2pos": {},
                "lambda_slots": [],
                "chosen_action": None,
                "attach_head": None,
                "structure_mode": "boxed_scope_v1",
            },
            step=0,
            done=False,
            partial_drs=PartialDRS(),
            pending_semantic_units=pending_units,
            available_targets=[],
            constructed_refs=[],
            constructed_events=[],
            history=[],
            gold_trace_info={},
        )
        state.gold_trace_info["oracle_trace"] = self.build_oracle_trace(ex, state)
        self._refresh_compat_data(state)
        return state

    def _unresolved_nodes(self, state: State) -> List[Dict[str, Any]]:
        return [u for u in state.pending_semantic_units if (u.get("kind") == "node" and not u.get("resolved"))]

    def _unresolved_edges(self, state: State) -> List[Dict[str, Any]]:
        return [u for u in state.pending_semantic_units if (u.get("kind") == "edge" and not u.get("resolved"))]

    @staticmethod
    def _typed_sig_for_family(family: str) -> str:
        if family in {"scope_disambiguation", "discourse_relation"}:
            return "<t,t> -> t"
        return "<e,e> -> t"

    @staticmethod
    def _slot_uid_for_edge(edge_uid: str) -> str:
        return f"lambda_{edge_uid}"

    def _lambda_slots(self, state: State) -> List[Dict[str, Any]]:
        return list(state.data.get("lambda_slots") or [])

    def _unresolved_lambda_slots(self, state: State) -> List[Dict[str, Any]]:
        return [s for s in self._lambda_slots(state) if not s.get("resolved")]

    def _current_lambda_slot(self, state: State) -> Optional[Dict[str, Any]]:
        unresolved = self._unresolved_lambda_slots(state)
        if not unresolved:
            return None
        structured = [
            s
            for s in unresolved
            if str(s.get("structure_kind", self._structure_kind_for_family(str(s.get("family", "")))))
        ]
        if structured:
            return structured[-1]
        return unresolved[0]

    def _lambda_candidate_targets(self, state: State, slot: Dict[str, Any]) -> List[str]:
        family = str(slot.get("family", "semantic_relation"))
        anchor = str(slot.get("anchor_rid", ""))
        gold_target = str(slot.get("gold_target_rid", ""))
        gold_target_class = str(slot.get("target_semantic_class", ""))
        rid2class = {str(k): str(v) for k, v in (state.data.get("rid2node_class") or {}).items()}

        all_targets = list(state.constructed_events + state.constructed_refs)
        if family == "anaphora_resolution":
            pool = [r for r in state.constructed_refs if r != anchor]
        elif family in {"scope_disambiguation", "discourse_relation"}:
            pool = [r for r in state.constructed_events if r != anchor]
            if len(pool) < 2:
                pool = [r for r in all_targets if r != anchor]
        elif family == "temporal_attachment":
            time_pool = [r for r in all_targets if rid2class.get(r) == "time" and r != anchor]
            event_pool = [r for r in state.constructed_events if r != anchor]
            pool = time_pool + event_pool
            if not pool:
                pool = [r for r in all_targets if r != anchor]
        else:
            same_class_pool = [
                r
                for r in all_targets
                if gold_target_class and rid2class.get(r) == gold_target_class and r != anchor
            ]
            if same_class_pool:
                pool = same_class_pool
            elif gold_target.startswith("e"):
                pool = [r for r in state.constructed_events if r != anchor]
            elif gold_target.startswith("x"):
                pool = [r for r in state.constructed_refs if r != anchor]
            else:
                pool = [r for r in all_targets if r != anchor]
            if not pool:
                pool = [r for r in all_targets if r != anchor]

        ordered: List[str] = []
        ordered.extend(pool)
        if gold_target:
            ordered.append(gold_target)
        if not ordered and all_targets:
            ordered.append(all_targets[0])

        dedup: List[str] = []
        seen: Set[str] = set()
        for rid in ordered:
            if rid and rid not in seen:
                dedup.append(rid)
                seen.add(rid)
        if not dedup and gold_target:
            dedup = [gold_target]
        cap = normalize_symbolic_candidate_cap(
            state.data.get("max_symbolic_candidates", MAX_SYMBOLIC_CANDIDATES_TRAIN),
            default=MAX_SYMBOLIC_CANDIDATES_TRAIN,
        )
        if cap <= 0:
            return dedup
        out = dedup[:cap]
        if gold_target and gold_target in dedup and gold_target not in out:
            if out:
                out[-1] = gold_target
            else:
                out = [gold_target]
        return out

    def enumerate_actions(self, state: State) -> List[Action]:
        if state.done:
            return []
        step_tag = f"S{state.step:02d}"

        unresolved_nodes = self._unresolved_nodes(state)
        if unresolved_nodes:
            actions: List[Action] = []
            # Node introduction order is a construction schedule, not a
            # semantic preference. Expose one canonical node at a time so it is
            # auto-applied and never becomes a learned decision point.
            for unit in sorted(unresolved_nodes, key=lambda u: int(u.get("concept_idx", 0)))[:1]:
                pos = str(unit.get("pos", "n"))
                is_event = pos == "v"
                kind = "INTRODUCE_EVENT" if is_event else "INTRODUCE_ENTITY"
                action_token = action_token_for_kind(kind)
                typed = str(TYPE_EV if is_event else TYPE_E)
                actions.append(
                    Action(
                        aid=f"{step_tag}_INTRO_{unit.get('uid')}",
                        kind=kind,
                        name=f"introduce_{unit.get('lemma', 'node')}",
                        typed_signature=typed,
                        output_type=typed,
                        payload={
                            "unit_uid": unit.get("uid"),
                            "concept_idx": int(unit.get("concept_idx", -1)),
                            "predicate": str(unit.get("lemma", "entity")),
                            "pos": pos,
                            "semantic_class": str(unit.get("semantic_class", "")),
                            "expected_rid": str(unit.get("expected_rid", "")),
                            "action_token": action_token,
                        },
                    )
                )
            return actions

        concept2rid = {str(k): str(v) for k, v in (state.data.get("concept2rid") or {}).items()}
        unresolved_edges = self._unresolved_edges(state)
        legal_edges = [
            u
            for u in unresolved_edges
            if str(u.get("anchor_idx")) in concept2rid and str(u.get("target_idx")) in concept2rid
        ]
        if legal_edges:
            actions: List[Action] = []
            # Edge introduction is also a schedule step; the semantic choice is
            # deferred to the target-binding action.
            for unit in sorted(legal_edges, key=lambda u: int(u.get("edge_idx", 0)))[:1]:
                rel_norm = str(unit.get("relation_norm", "rel"))
                family = str(unit.get("family", "semantic_relation"))
                kind = self._edge_kind_for_family(family)
                typed_sig = self._typed_sig_for_family(family)
                actions.append(
                    Action(
                        aid=f"{step_tag}_EDGE_{unit.get('uid')}",
                        kind=kind,
                        name=f"add_edge_{rel_norm}",
                        typed_signature=typed_sig,
                        output_type=str(TYPE_T),
                        payload={
                            "unit_uid": unit.get("uid"),
                            "edge_idx": int(unit.get("edge_idx", -1)),
                            "relation": str(unit.get("relation", "rel")),
                            "relation_norm": rel_norm,
                            "family": family,
                            "anchor_idx": int(unit.get("anchor_idx", -1)),
                            "target_idx": int(unit.get("target_idx", -1)),
                            "anchor_semantic_class": str(unit.get("anchor_semantic_class", "")),
                            "target_semantic_class": str(unit.get("target_semantic_class", "")),
                            "action_token": action_token_for_kind(kind),
                        },
                    )
                )
            return actions

        if unresolved_edges:
            return []

        slot = self._current_lambda_slot(state)
        if slot is not None:
            family = str(slot.get("family", "semantic_relation"))
            rel_norm = str(slot.get("relation_norm", "rel"))
            slot_uid = str(slot.get("slot_uid", ""))
            anchor_rid = str(slot.get("anchor_rid", ""))
            typed_sig = self._typed_sig_for_family(family)
            structure_kind = str(slot.get("structure_kind", self._structure_kind_for_family(family)))
            structure_uid = str(slot.get("structure_uid", "")) or self._structure_uid_for_slot(state, structure_kind)

            if structure_kind == "scope_box" and not bool(slot.get("structure_opened", False)):
                return [
                    Action(
                        aid=f"{step_tag}_OPEN_{slot_uid}_{structure_uid}",
                        kind="OPEN_SCOPE_BOX",
                        name=f"open_scope_box_{rel_norm}",
                        typed_signature=str(TYPE_T),
                        output_type=str(TYPE_T),
                        payload={
                            "slot_uid": slot_uid,
                            "edge_uid": str(slot.get("edge_uid", "")),
                            "family": family,
                            "relation_norm": rel_norm,
                            "structure_kind": structure_kind,
                            "structure_uid": structure_uid,
                            "action_token": action_token_for_kind("OPEN_SCOPE_BOX"),
                        },
                    )
                ]

            if structure_kind == "discourse_segment" and not bool(slot.get("structure_opened", False)):
                return [
                    Action(
                        aid=f"{step_tag}_SEG_{slot_uid}_{structure_uid}",
                        kind="INTRODUCE_DISCOURSE_SEGMENT",
                        name=f"introduce_discourse_segment_{rel_norm}",
                        typed_signature=str(TYPE_T),
                        output_type=str(TYPE_T),
                        payload={
                            "slot_uid": slot_uid,
                            "edge_uid": str(slot.get("edge_uid", "")),
                            "family": family,
                            "relation_norm": rel_norm,
                            "structure_kind": structure_kind,
                            "structure_uid": structure_uid,
                            "action_token": action_token_for_kind("INTRODUCE_DISCOURSE_SEGMENT"),
                        },
                    )
                ]

            if structure_kind and not bool(slot.get("structure_linked", False)):
                return [
                    Action(
                        aid=f"{step_tag}_LINK_{slot_uid}_{structure_uid}",
                        kind="LINK_BOX",
                        name=f"link_structure_{rel_norm}",
                        typed_signature=str(TYPE_T),
                        output_type=str(TYPE_T),
                        payload={
                            "slot_uid": slot_uid,
                            "edge_uid": str(slot.get("edge_uid", "")),
                            "family": family,
                            "relation_norm": rel_norm,
                            "anchor_rid": anchor_rid,
                            "structure_kind": structure_kind,
                            "structure_uid": structure_uid,
                            "action_token": action_token_for_kind("LINK_BOX"),
                        },
                    )
                ]

            if not bool(slot.get("binding_resolved", False)):
                bind_kind = self._binding_kind_for_family(family)
                actions = []
                for tgt in self._lambda_candidate_targets(state, slot):
                    actions.append(
                        Action(
                            aid=f"{step_tag}_{bind_kind}_{slot_uid}_{tgt}",
                            kind=bind_kind,
                            name=f"bind_target_{rel_norm}",
                            typed_signature=typed_sig,
                            output_type=str(TYPE_T),
                            payload={
                                "slot_uid": slot_uid,
                                "edge_uid": str(slot.get("edge_uid", "")),
                                "relation_norm": rel_norm,
                                "family": family,
                                "anchor_rid": anchor_rid,
                                "target_rid": tgt,
                                "target_semantic_class": str((state.data.get("rid2node_class") or {}).get(tgt, "")),
                                "structure_kind": structure_kind,
                                "structure_uid": structure_uid,
                                "action_token": action_token_for_kind(bind_kind),
                            },
                        )
                    )
                return actions

            if structure_kind == "scope_box" and not bool(slot.get("structure_closed", False)):
                return [
                    Action(
                        aid=f"{step_tag}_CLOSE_{slot_uid}_{structure_uid}",
                        kind="CLOSE_SCOPE_BOX",
                        name=f"close_scope_box_{rel_norm}",
                        typed_signature=str(TYPE_T),
                        output_type=str(TYPE_T),
                        payload={
                            "slot_uid": slot_uid,
                            "edge_uid": str(slot.get("edge_uid", "")),
                            "family": family,
                            "relation_norm": rel_norm,
                            "structure_kind": structure_kind,
                            "structure_uid": structure_uid,
                            "action_token": action_token_for_kind("CLOSE_SCOPE_BOX"),
                        },
                    )
                ]

        return [
            Action(
                aid=f"{step_tag}_FINISH",
                kind="FINISH",
                name="finish_derivation",
                typed_signature=str(TYPE_T),
                output_type=str(TYPE_T),
                payload={"stage": state.data["stage"], "action_token": action_token_for_kind("FINISH")},
            )
        ]

    def verify_and_apply(self, state: State, action: Action) -> Optional[State]:
        if state.done:
            return None

        ns = state.clone()
        if action.kind in {"INTRODUCE_EVENT", "INTRODUCE_ENTITY"}:
            uid = str(action.payload.get("unit_uid", ""))
            node = next(
                (u for u in ns.pending_semantic_units if u.get("uid") == uid and u.get("kind") == "node" and not u.get("resolved")),
                None,
            )
            if node is None:
                return None
            pos = str(node.get("pos", "n"))
            if action.kind == "INTRODUCE_EVENT" and pos != "v":
                return None
            if action.kind == "INTRODUCE_ENTITY" and pos == "v":
                return None

            cidx = int(node.get("concept_idx", -1))
            cidx_key = str(cidx)
            c2r = {str(k): str(v) for k, v in (ns.data.get("concept2rid") or {}).items()}
            if cidx_key in c2r:
                return None

            pred = self._normalize_symbol(str(action.payload.get("predicate", node.get("lemma", "entity"))), "entity")
            rid = str(node.get("expected_rid") or action.payload.get("expected_rid") or "")
            if action.kind == "INTRODUCE_EVENT":
                if not rid:
                    rid = f"e{len(ns.constructed_events) + 1}"
                if not ns.partial_drs.add_ref(rid, TYPE_EV, lexeme=pred):
                    return None
                if rid not in ns.constructed_events:
                    ns.constructed_events.append(rid)
            else:
                if not rid:
                    rid = f"x{len(ns.constructed_refs) + 1}"
                if not ns.partial_drs.add_ref(rid, TYPE_E, lexeme=pred):
                    return None
                if rid not in ns.constructed_refs:
                    ns.constructed_refs.append(rid)
            ns.partial_drs.add_condition(pred, (rid,))
            c2r[cidx_key] = rid
            ns.data["concept2rid"] = c2r
            rid2class = {str(k): str(v) for k, v in (ns.data.get("rid2node_class") or {}).items()}
            rid2pos = {str(k): str(v) for k, v in (ns.data.get("rid2pos") or {}).items()}
            rid2class[rid] = str(node.get("semantic_class", action.payload.get("semantic_class", "")))
            rid2pos[rid] = pos
            ns.data["rid2node_class"] = rid2class
            ns.data["rid2pos"] = rid2pos
            node["resolved"] = True
            node["rid"] = rid
            ns.data["decision_focus"] = "introduce_nodes" if self._unresolved_nodes(ns) else "add_edges"

        elif action.kind in {
            "ADD_SEMANTIC_EDGE",
            "ADD_ARGUMENT_EDGE",
            "ADD_MODIFIER_EDGE",
            "ADD_TEMPORAL_EDGE",
            "BIND_ANAPHORA",
            "RESOLVE_SCOPE",
            "ADD_DISCOURSE_EDGE",
        }:
            uid = str(action.payload.get("unit_uid", ""))
            edge = next(
                (u for u in ns.pending_semantic_units if u.get("uid") == uid and u.get("kind") == "edge" and not u.get("resolved")),
                None,
            )
            if edge is None:
                return None
            c2r = {str(k): str(v) for k, v in (ns.data.get("concept2rid") or {}).items()}
            anchor_idx = str(edge.get("anchor_idx"))
            target_idx = str(edge.get("target_idx"))
            if anchor_idx not in c2r or target_idx not in c2r:
                return None
            anchor_rid = c2r[anchor_idx]
            gold_target_rid = c2r[target_idx]
            rel = self._normalize_symbol(str(edge.get("relation_norm", edge.get("relation", "rel"))), "rel")
            family = str(action.payload.get("family", edge.get("family", "semantic_relation")))
            structure_kind = self._structure_kind_for_family(family)

            slot_uid = self._slot_uid_for_edge(str(edge.get("uid", "")))
            slots = list(ns.data.get("lambda_slots") or [])
            slots.append(
                {
                    "slot_uid": slot_uid,
                    "edge_uid": str(edge.get("uid", "")),
                    "relation": str(edge.get("relation", "")),
                    "relation_norm": rel,
                    "family": family,
                    "anchor_idx": int(edge.get("anchor_idx", -1)),
                    "target_idx": int(edge.get("target_idx", -1)),
                    "edge_idx": int(edge.get("edge_idx", -1)),
                    "anchor_rid": anchor_rid,
                    "gold_target_rid": gold_target_rid,
                    "anchor_pos": str(edge.get("anchor_pos", "")),
                    "target_pos": str(edge.get("target_pos", "")),
                    "anchor_semantic_class": str(edge.get("anchor_semantic_class", "")),
                    "target_semantic_class": str(edge.get("target_semantic_class", "")),
                    "structure_kind": structure_kind,
                    "structure_uid": "",
                    "structure_opened": False,
                    "structure_linked": False,
                    "structure_closed": False,
                    "binding_resolved": False,
                    "resolved": False,
                    "chosen_target_rid": "",
                }
            )
            ns.data["lambda_slots"] = slots

            edge["resolved"] = True
            edge["anchor_rid"] = anchor_rid
            edge["target_rid"] = gold_target_rid
            edge["lambda_slot_uid"] = slot_uid
            edge["decision_family"] = family
            ns.data["chosen_action"] = action.aid
            ns.data["attach_head"] = "V" if anchor_rid.startswith("e") else "N1"
            ns.data["decision_family"] = family
            ns.data["decision_focus"] = (
                "add_edges"
                if self._unresolved_edges(ns)
                else ("resolve_structure" if structure_kind else "resolve_lambda")
            )

        elif action.kind in {
            "OPEN_SCOPE_BOX",
            "INTRODUCE_DISCOURSE_SEGMENT",
            "LINK_BOX",
            "BIND_ROLE_TARGET",
            "BIND_SCOPE_TARGET",
            "BIND_ANAPHORA_TARGET",
            "BIND_LAMBDA",
            "CLOSE_SCOPE_BOX",
        }:
            slot_uid = str(action.payload.get("slot_uid", ""))
            slots = list(ns.data.get("lambda_slots") or [])
            slot = next((s for s in slots if str(s.get("slot_uid", "")) == slot_uid and not s.get("resolved")), None)
            if slot is None:
                return None
            family = str(slot.get("family", "semantic_relation"))
            structure_kind = str(slot.get("structure_kind", self._structure_kind_for_family(family)))
            structure_uid = str(slot.get("structure_uid", "")) or self._structure_uid_for_slot(ns, structure_kind)
            anchor_rid = str(slot.get("anchor_rid", ""))
            if action.kind == "OPEN_SCOPE_BOX":
                if structure_kind != "scope_box" or bool(slot.get("structure_opened", False)):
                    return None
                want_uid = str(action.payload.get("structure_uid", ""))
                if want_uid and want_uid != structure_uid:
                    return None
                if not ns.partial_drs.add_box(structure_uid, kind=structure_kind):
                    return None
                slot["structure_uid"] = structure_uid
                slot["structure_opened"] = True
                slot["structure_linked"] = False
                slot["structure_closed"] = False
                ns.data["decision_focus"] = "link_box"
            elif action.kind == "INTRODUCE_DISCOURSE_SEGMENT":
                if structure_kind != "discourse_segment" or bool(slot.get("structure_opened", False)):
                    return None
                want_uid = str(action.payload.get("structure_uid", ""))
                if want_uid and want_uid != structure_uid:
                    return None
                if not ns.partial_drs.add_discourse_segment(structure_uid, kind=structure_kind):
                    return None
                slot["structure_uid"] = structure_uid
                slot["structure_opened"] = True
                slot["structure_linked"] = False
                ns.data["decision_focus"] = "link_box"
            elif action.kind == "LINK_BOX":
                if not structure_kind or not bool(slot.get("structure_opened", False)) or bool(slot.get("structure_linked", False)):
                    return None
                want_uid = str(action.payload.get("structure_uid", ""))
                if want_uid and want_uid != structure_uid:
                    return None
                if not anchor_rid:
                    return None
                if structure_kind == "scope_box" and structure_uid not in ns.partial_drs.boxes:
                    return None
                if structure_kind == "discourse_segment" and structure_uid not in ns.partial_drs.discourse_segments:
                    return None
                ns.partial_drs.add_structure_link(self._structure_anchor_label(structure_kind), anchor_rid, structure_uid)
                slot["structure_uid"] = structure_uid
                slot["structure_linked"] = True
                ns.data["decision_focus"] = "resolve_scope_target" if self._binding_kind_for_family(family) == "BIND_SCOPE_TARGET" else "resolve_lambda"
            elif action.kind in {"BIND_ROLE_TARGET", "BIND_SCOPE_TARGET", "BIND_ANAPHORA_TARGET", "BIND_LAMBDA"}:
                bind_kind = self._binding_kind_for_family(family)
                normalized_kind = self._normalize_binding_kind(action.kind)
                if normalized_kind != bind_kind:
                    return None
                if structure_kind and not bool(slot.get("structure_linked", False)):
                    return None
                target_rid = str(action.payload.get("target_rid", ""))
                if target_rid not in ns.partial_drs.refs:
                    return None
                legal_targets = set(self._lambda_candidate_targets(ns, slot))
                if target_rid not in legal_targets:
                    return None
                rel = self._normalize_symbol(str(slot.get("relation_norm", slot.get("relation", "rel"))), "rel")
                if not anchor_rid:
                    return None
                ns.partial_drs.add_condition(f"{rel}_rel", (anchor_rid, target_rid))
                if normalized_kind == "BIND_SCOPE_TARGET" and structure_kind:
                    ns.partial_drs.add_structure_link(self._structure_target_label(structure_kind), structure_uid, target_rid)
                    slot["structure_uid"] = structure_uid
                slot["binding_resolved"] = True
                slot["chosen_target_rid"] = target_rid
                if structure_kind == "scope_box":
                    slot["resolved"] = False
                    ns.data["decision_focus"] = "close_scope_box"
                else:
                    slot["resolved"] = True
                    ns.data["decision_focus"] = "resolve_lambda" if self._unresolved_lambda_slots(ns) else "finish"
            elif action.kind == "CLOSE_SCOPE_BOX":
                if structure_kind != "scope_box" or not bool(slot.get("binding_resolved", False)) or bool(slot.get("structure_closed", False)):
                    return None
                want_uid = str(action.payload.get("structure_uid", ""))
                if want_uid and want_uid != structure_uid:
                    return None
                if structure_uid not in ns.partial_drs.boxes:
                    return None
                if not ns.partial_drs.close_box(structure_uid):
                    return None
                slot["structure_uid"] = structure_uid
                slot["structure_closed"] = True
                slot["resolved"] = True
                ns.data["decision_focus"] = "resolve_lambda" if self._unresolved_lambda_slots(ns) else "finish"

            ns.data["lambda_slots"] = slots
            ns.data["chosen_action"] = action.aid
            if anchor_rid:
                ns.data["attach_head"] = "V" if anchor_rid.startswith("e") else "N1"
            ns.data["decision_family"] = family

        elif action.kind == "FINISH":
            if ns.unresolved_units():
                return None
            if self._unresolved_lambda_slots(ns):
                return None
            ns.done = True
            ns.data["decision_focus"] = "done"
        else:
            return None

        ns.available_targets = list(ns.constructed_events + ns.constructed_refs)
        ns.history.append(action.aid)
        ns.step += 1
        self._refresh_compat_data(ns)
        return ns

    def build_oracle_trace(self, ex: FullDRTExample, state: Optional[State] = None) -> List[Dict[str, Any]]:
        if state is None:
            concepts, edges = self._parse_sbn_graph(ex.sbn_text)
            node_units = [
                {
                    "uid": c["uid"],
                    "concept_idx": c["concept_idx"],
                    "pos": c["pos"],
                    "lemma": c["lemma"],
                    "semantic_class": self._node_semantic_class(str(c["pos"]), str(c["lemma"])),
                }
                for c in concepts
            ]
            edge_units = [
                {
                    "uid": e["uid"],
                    "edge_idx": e["edge_idx"],
                    "relation_norm": e["relation_norm"],
                    "family": e.get("family", "semantic_relation"),
                    "anchor_idx": e["anchor_idx"],
                    "target_idx": e["target_idx"],
                }
                for e in edges
            ]
        else:
            node_units = [u for u in state.pending_semantic_units if u.get("kind") == "node"]
            edge_units = [u for u in state.pending_semantic_units if u.get("kind") == "edge"]
        trace: List[Dict[str, Any]] = []
        concept2rid: Dict[int, str] = {}
        ev_i = 0
        ent_i = 0
        for u in node_units:
            pos = str(u.get("pos", "n"))
            cidx = int(u.get("concept_idx", -1))
            rid = str(u.get("expected_rid", ""))
            if not rid:
                if pos == "v":
                    ev_i += 1
                    rid = f"e{ev_i}"
                else:
                    ent_i += 1
                    rid = f"x{ent_i}"
            concept2rid[cidx] = rid
            trace.append(
                {
                    "kind": "INTRODUCE_EVENT" if pos == "v" else "INTRODUCE_ENTITY",
                    "unit_uid": u.get("uid"),
                    "concept_idx": cidx,
                    "rid": rid,
                    "pos": pos,
                    "semantic_class": str(u.get("semantic_class", "")),
                    "predicate": str(u.get("lemma", "")),
                }
            )
        slot_order: List[Dict[str, Any]] = []
        for u in edge_units:
            family = str(u.get("family", "semantic_relation"))
            kind = self._edge_kind_for_family(family)
            anchor_idx = int(u.get("anchor_idx", -1))
            target_idx = int(u.get("target_idx", -1))
            slot_uid = self._slot_uid_for_edge(str(u.get("uid", "")))
            trace.append(
                {
                    "kind": kind,
                    "unit_uid": u.get("uid"),
                    "family": family,
                    "relation_norm": str(u.get("relation_norm", "rel")),
                    "slot_uid": slot_uid,
                    "anchor_idx": anchor_idx,
                    "target_idx": target_idx,
                }
            )
            slot_order.append(
                {
                    "kind": self._binding_kind_for_family(family),
                    "slot_uid": slot_uid,
                    "edge_uid": str(u.get("uid", "")),
                    "family": family,
                    "structure_kind": self._structure_kind_for_family(family),
                    "relation_norm": str(u.get("relation_norm", "rel")),
                    "anchor_rid": concept2rid.get(anchor_idx, ""),
                    "target_rid": concept2rid.get(target_idx, ""),
                    "target_semantic_class": str(u.get("target_semantic_class", "")),
                    "edge_idx": int(u.get("edge_idx", -1)),
                }
            )
        scope_box_i = 0
        discourse_seg_i = 0
        structured_slots = [s for s in slot_order if str(s.get("structure_kind", ""))]
        plain_slots = [s for s in slot_order if not str(s.get("structure_kind", ""))]
        for s in list(reversed(structured_slots)) + plain_slots:
            structure_kind = str(s.get("structure_kind", ""))
            slot_uid = str(s.get("slot_uid", ""))
            family = str(s.get("family", "semantic_relation"))
            if structure_kind == "scope_box":
                scope_box_i += 1
                structure_uid = f"b{scope_box_i}"
                trace.append(
                    {
                        "kind": "OPEN_SCOPE_BOX",
                        "slot_uid": slot_uid,
                        "structure_uid": structure_uid,
                        "structure_kind": structure_kind,
                        "family": family,
                    }
                )
                trace.append(
                    {
                        "kind": "LINK_BOX",
                        "slot_uid": slot_uid,
                        "structure_uid": structure_uid,
                        "structure_kind": structure_kind,
                        "family": family,
                    }
                )
                trace.append(
                    {
                        "kind": "BIND_SCOPE_TARGET",
                        "slot_uid": slot_uid,
                        "structure_uid": structure_uid,
                        "structure_kind": structure_kind,
                        "family": family,
                        "relation_norm": str(s.get("relation_norm", "rel")),
                        "anchor_rid": str(s.get("anchor_rid", "")),
                        "target_rid": str(s.get("target_rid", "")),
                        "target_semantic_class": str(s.get("target_semantic_class", "")),
                    }
                )
                trace.append(
                    {
                        "kind": "CLOSE_SCOPE_BOX",
                        "slot_uid": slot_uid,
                        "structure_uid": structure_uid,
                        "structure_kind": structure_kind,
                        "family": family,
                    }
                )
            elif structure_kind == "discourse_segment":
                discourse_seg_i += 1
                structure_uid = f"d{discourse_seg_i}"
                trace.append(
                    {
                        "kind": "INTRODUCE_DISCOURSE_SEGMENT",
                        "slot_uid": slot_uid,
                        "structure_uid": structure_uid,
                        "structure_kind": structure_kind,
                        "family": family,
                    }
                )
                trace.append(
                    {
                        "kind": "LINK_BOX",
                        "slot_uid": slot_uid,
                        "structure_uid": structure_uid,
                        "structure_kind": structure_kind,
                        "family": family,
                    }
                )
                trace.append(
                    {
                        "kind": "BIND_SCOPE_TARGET",
                        "slot_uid": slot_uid,
                        "structure_uid": structure_uid,
                        "structure_kind": structure_kind,
                        "family": family,
                        "relation_norm": str(s.get("relation_norm", "rel")),
                        "anchor_rid": str(s.get("anchor_rid", "")),
                        "target_rid": str(s.get("target_rid", "")),
                        "target_semantic_class": str(s.get("target_semantic_class", "")),
                    }
                )
            else:
                bind_kind = str(s.get("kind", "BIND_ROLE_TARGET"))
                trace.append(
                    {
                        "kind": bind_kind,
                        "slot_uid": slot_uid,
                        "family": family,
                        "relation_norm": str(s.get("relation_norm", "rel")),
                        "anchor_rid": str(s.get("anchor_rid", "")),
                        "target_rid": str(s.get("target_rid", "")),
                        "target_semantic_class": str(s.get("target_semantic_class", "")),
                    }
                )
        trace.append({"kind": "FINISH"})
        return trace

    def gold_action_ids(
        self,
        ex: FullDRTExample,
        state: State,
        actions: List[Action],
        oracle_step: int = 0,
    ) -> List[str]:
        if not actions:
            return []
        trace = state.gold_trace_info.get("oracle_trace")
        if not trace:
            trace = self.build_oracle_trace(ex, state)
        if not trace:
            return []
        idx = min(max(oracle_step, 0), len(trace) - 1)
        expected = trace[idx]
        expected_kind = str(expected.get("kind", ""))
        if expected_kind in {"BIND_ROLE_TARGET", "BIND_SCOPE_TARGET", "BIND_ANAPHORA_TARGET", "BIND_LAMBDA"}:
            expected_slot_uid = str(expected.get("slot_uid", ""))
            expected_target_rid = str(expected.get("target_rid", ""))
            normalized_expected_kind = self._normalize_binding_kind(expected_kind)
            gold = [
                a.aid
                for a in actions
                if self._normalize_binding_kind(a.kind) == normalized_expected_kind
                and str(a.payload.get("slot_uid", "")) == expected_slot_uid
                and str(a.payload.get("target_rid", "")) == expected_target_rid
            ]
            if gold:
                return sorted(gold)
            return []
        if expected_kind in {"OPEN_SCOPE_BOX", "CLOSE_SCOPE_BOX", "LINK_BOX", "INTRODUCE_DISCOURSE_SEGMENT"}:
            expected_slot_uid = str(expected.get("slot_uid", ""))
            expected_structure_uid = str(expected.get("structure_uid", ""))
            gold = [
                a.aid
                for a in actions
                if a.kind == expected_kind
                and str(a.payload.get("slot_uid", "")) == expected_slot_uid
                and (
                    str(a.payload.get("structure_uid", "")) == expected_structure_uid
                    if expected_structure_uid
                    else True
                )
            ]
            if gold:
                return sorted(gold)
            return []
        expected_uid = str(expected.get("unit_uid", ""))
        gold = [a.aid for a in actions if a.kind == expected_kind and str(a.payload.get("unit_uid", "")) == expected_uid]
        if gold:
            return sorted(gold)
        return []

    def semantic_preference_score(
        self,
        ex: FullDRTExample,
        state: State,
        action: Action,
        oracle_step: int = 0,
    ) -> float:
        trace = state.gold_trace_info.get("oracle_trace")
        if not trace:
            trace = self.build_oracle_trace(ex, state)
        if not trace:
            return 0.0
        idx = min(max(oracle_step, 0), len(trace) - 1)
        expected = trace[idx]
        expected_kind = str(expected.get("kind", ""))
        normalized_action_kind = self._normalize_binding_kind(action.kind)
        normalized_expected_kind = self._normalize_binding_kind(expected_kind)
        if normalized_action_kind != normalized_expected_kind:
            return 0.0

        binding_reward_kinds = {
            "BIND_ROLE_TARGET",
            "BIND_SCOPE_TARGET",
            "BIND_ANAPHORA_TARGET",
            "BIND_LAMBDA",
        }
        if normalized_action_kind in binding_reward_kinds:
            expected_slot_uid = str(expected.get("slot_uid", ""))
            expected_target_rid = str(expected.get("target_rid", ""))
            expected_target_class = str(expected.get("target_semantic_class", ""))
            slot_uid = str(action.payload.get("slot_uid", ""))
            target_rid = str(action.payload.get("target_rid", ""))
            target_class = str(action.payload.get("target_semantic_class", ""))
            if slot_uid == expected_slot_uid and target_rid == expected_target_rid:
                return 1.0
            score = 0.0
            if slot_uid == expected_slot_uid:
                score += 0.25
            if expected_target_class and target_class == expected_target_class:
                score += 0.15
            if expected_target_rid and target_rid[:1] == expected_target_rid[:1]:
                score += 0.05
            return float(max(0.0, min(0.45, score)))

        if action.kind in {"OPEN_SCOPE_BOX", "CLOSE_SCOPE_BOX", "LINK_BOX", "INTRODUCE_DISCOURSE_SEGMENT"}:
            expected_slot_uid = str(expected.get("slot_uid", ""))
            expected_structure_uid = str(expected.get("structure_uid", ""))
            slot_uid = str(action.payload.get("slot_uid", ""))
            structure_uid = str(action.payload.get("structure_uid", ""))
            structure_matches = (structure_uid == expected_structure_uid) if expected_structure_uid else True
            if slot_uid == expected_slot_uid and structure_matches:
                return 1.0
            score = 0.2
            if slot_uid == expected_slot_uid:
                score += 0.5
            if expected_structure_uid and structure_uid == expected_structure_uid:
                score += 0.2
            return float(max(0.0, min(1.0, score)))

        expected_uid = str(expected.get("unit_uid", ""))
        if str(action.payload.get("unit_uid", "")) == expected_uid:
            return 1.0

        score = 0.25
        if action.kind in {"INTRODUCE_EVENT", "INTRODUCE_ENTITY"}:
            if str(action.payload.get("pos", "")) == str(expected.get("pos", "")):
                score += 0.25
            if str(action.payload.get("predicate", "")) == str(expected.get("predicate", "")):
                score += 0.25
        elif action.kind in {
            "ADD_SEMANTIC_EDGE",
            "ADD_ARGUMENT_EDGE",
            "ADD_MODIFIER_EDGE",
            "ADD_TEMPORAL_EDGE",
            "BIND_ANAPHORA",
            "RESOLVE_SCOPE",
            "ADD_DISCOURSE_EDGE",
        }:
            if str(action.payload.get("relation_norm", "")) == str(expected.get("relation_norm", "")):
                score += 0.45
            if str(action.payload.get("family", "")) == str(expected.get("family", "")):
                score += 0.2
        elif action.kind == "FINISH":
            score = 0.1
        return float(max(0.0, min(1.0, score)))

    def is_well_formed(self, state: State) -> bool:
        if not state.done:
            return False
        if state.unresolved_units():
            return False
        if self._unresolved_lambda_slots(state):
            return False
        if not (state.constructed_events or state.constructed_refs):
            return False
        if any(not bool(meta.get("closed", False)) for meta in state.partial_drs.boxes.values()):
            return False
        valid_nodes = (
            set(state.partial_drs.refs.keys())
            | set(state.partial_drs.boxes.keys())
            | set(state.partial_drs.discourse_segments.keys())
        )
        for _, src, dst in state.partial_drs.structure_links:
            if src not in valid_nodes or dst not in valid_nodes:
                return False
        return True


def build_provider_for_dataset(dataset: str) -> Provider:
    key = (dataset or DATASET_PMB).strip().lower()
    if key != DATASET_PMB:
        raise ValueError(f"dataset must be one of {sorted(SUPPORTED_DATASETS)}; got {dataset!r}")
    return FullDRTSemanticProvider()


# ================================================================
# Prompt Encoder (state + action -> text)
# ================================================================
class PromptEncoder:
    """
    Turn (state, action) into an MCQ-style scoring input.

    IMPORTANT: For variable K actions, we use an ACTION-SCORER:
      score(s,a) = model(prompt(s,a))
      then policy π(a|s) = softmax over scores for all a in A(s)
    """

    @staticmethod
    def action_token(action: Action) -> str:
        return action_token_for_action(action)

    @staticmethod
    def render_state(state: State) -> str:
        if str(state.data.get("decision_type", "")).startswith("semantic"):
            sentence = state.data.get("sentence", "")
            skeleton = state.partial_drs.render_skeleton(state.pending_semantic_units)
            focus = state.data.get("decision_focus", "semantic_attachment")
            history = " -> ".join(state.history) if state.history else "none"
            unresolved = []
            for u in state.unresolved_units():
                if u.get("kind") == "node":
                    unresolved.append(
                        f'{u.get("uid","?")}:node[{u.get("lemma","?")}.{u.get("pos","?")} '
                        f'class={u.get("semantic_class","?")}]'
                    )
                elif u.get("kind") == "edge":
                    unresolved.append(
                        f'{u.get("uid","?")}:edge[{u.get("relation_norm","rel")} '
                        f'{u.get("anchor_idx","?")}->{u.get("target_idx","?")} '
                        f'family={u.get("family","semantic_relation")}]'
                    )
                else:
                    unresolved.append(f'{u.get("uid","?")}:{u.get("kind","?")}')
            unresolved_txt = ", ".join(unresolved) if unresolved else "none"
            lambda_slots = list(state.data.get("pending_lambda_slots") or state.data.get("lambda_slots") or [])
            unresolved_lambda = [
                (
                    f'{s.get("slot_uid","?")}:{s.get("relation_norm","rel")}({s.get("anchor_rid","?")}->?)'
                    f'[{s.get("family","semantic_relation")}; '
                    f'struct={s.get("structure_kind","none") or "none"}:{s.get("structure_uid","pending") or "pending"}; '
                    f'open={int(bool(s.get("structure_opened", False)))}; '
                    f'link={int(bool(s.get("structure_linked", False)))}; '
                    f'bind={int(bool(s.get("binding_resolved", False)))}; '
                    f'close={int(bool(s.get("structure_closed", False)))}]'
                )
                for s in lambda_slots
                if not s.get("resolved")
            ]
            unresolved_lambda_txt = ", ".join(unresolved_lambda) if unresolved_lambda else "none"
            targets = ", ".join(state.available_targets) if state.available_targets else "none"
            dataset = state.data.get("dataset", DATASET_PMB)
            lang = state.data.get("language", "")
            variant = state.data.get("split_variant", "")
            search_space_source = state.data.get("search_space_source", "")
            return (
                "Task: sequential compositional semantic construction (lambda-DRT transition view).\n"
                f'Stage="{state.data["stage"]}", decision_type="{state.data["decision_type"]}".\n'
                f'Dataset="{dataset}", language="{lang}", variant="{variant}".\n'
                f"Search space source: {search_space_source or 'unknown'}\n"
                f"Sentence: {sentence}\n"
                f"Step: {state.step}\n"
                f"Decision focus: {focus}\n"
                f"Partial semantic skeleton: {skeleton}\n"
                f"Unresolved semantic items: {unresolved_txt}\n"
                f"Pending lambda bindings: {unresolved_lambda_txt}\n"
                f"Available attachment sites: {targets}\n"
                f"Previous decisions: {history}\n"
            )
        # Placeholder for future tasks
        return f"Task: {state.task}\nState: {json.dumps(state.data, ensure_ascii=False)}\n"

    @staticmethod
    def render_action(state: State, action: Action) -> str:
        # Render action in a consistent "candidate action" format
        if str(state.data.get("decision_type", "")).startswith("semantic"):
            action_token = PromptEncoder.action_token(action)
            semantic_form = str(action.payload.get("semantic_form", action.typed_signature or ""))
            schema_id = str(action.payload.get("schema_id", ""))
            typed_sig = str(action.payload.get("typed_signature", action.typed_signature or ""))
            support = int(action.payload.get("evidence", {}).get("support", 0))
            attach_head = str(action.payload.get("attach_head", ""))
            family = str(action.payload.get("family", ""))
            structure_kind = str(action.payload.get("structure_kind", ""))
            structure_uid = str(action.payload.get("structure_uid", ""))
            target_rid = str(action.payload.get("target_rid", ""))
            target_class = str(action.payload.get("target_semantic_class", ""))
            return (
                f"Candidate Action Token: {action_token}\n"
                f"Semantic Action: {action.kind}\n"
                f"Decision family: {family or 'n/a'}\n"
                f"Attach head class: {attach_head or 'none'}\n"
                f"Target: {target_rid or 'none'} class={target_class or 'n/a'}\n"
                f"Structure node: {(structure_kind + ':' + structure_uid).strip(':') or 'none'}\n"
                f"Typed signature: {typed_sig or 'unknown'}\n"
                f"Lambda-DRT fragment: {semantic_form or 'n/a'}\n"
                f"Schema id: {schema_id or 'n/a'}\n"
                f"Semantic evidence support: {support}"
            )
        return f"Candidate Action {action.aid}: {action.render()}"

    @classmethod
    def encode(cls, state: State, action: Action) -> str:
        return (
            cls.render_action(state, action)
            + "\n"
            + cls.render_state(state)
            + "\n\n"
            + "Question: Is this candidate the human-preferred continuation?\n"
            + "Answer: Yes or No."
        )


# ================================================================
# Rollout Engine
# ================================================================
class RolloutEngine:
    def __init__(self, provider: Provider, encoder: PromptEncoder):
        self.provider = provider
        self.encoder = encoder

    @staticmethod
    def candidate_cap_for_mode(mode: str, candidate_cap: Optional[int] = None) -> int:
        if candidate_cap is not None:
            return normalize_symbolic_candidate_cap(candidate_cap, default=MAX_SYMBOLIC_CANDIDATES_TRAIN)
        mode_l = str(mode or "train").strip().lower()
        if mode_l in {"infer", "inference", "decode", "generation", "trajectory"}:
            return int(MAX_SYMBOLIC_CANDIDATES_INFER)
        if mode_l in {"eval", "dev", "test", "validation"}:
            return int(MAX_SYMBOLIC_CANDIDATES_EVAL)
        return int(MAX_SYMBOLIC_CANDIDATES_TRAIN)

    @classmethod
    def apply_candidate_cap(
        cls,
        state: State,
        *,
        mode: str = "train",
        candidate_cap: Optional[int] = None,
    ) -> State:
        cap = cls.candidate_cap_for_mode(mode, candidate_cap)
        state.data["max_symbolic_candidates"] = int(cap)
        state.data["candidate_cap_mode"] = str(mode or "train")
        return state

    def legal_transitions(self, state: State) -> List[Tuple[Action, State]]:
        out: List[Tuple[Action, State]] = []
        for action in self.provider.enumerate_actions(state):
            next_state = self.provider.verify_and_apply(state, action)
            if next_state is not None:
                out.append((action, next_state))
        return reorder_legal_transitions_for_candidate_bias(state, out)

    @staticmethod
    def _is_backtracking_enabled_for_action(action: Action) -> bool:
        if not BacktrackCFG.enabled:
            return False
        stage = action_decision_stage(action)
        if stage == "forward":
            return bool(BacktrackCFG.allow_forward)
        if stage == "lambda":
            return bool(BacktrackCFG.allow_lambda)
        return False

    @staticmethod
    def _backtrack_penalty(stage: str) -> float:
        if stage == "forward":
            return float(BacktrackCFG.forward_penalty)
        if stage == "lambda":
            return float(BacktrackCFG.lambda_penalty)
        return 0.0

    @staticmethod
    def _resume_target_key_for_stage(stage: str) -> str:
        if stage == "forward":
            return "remaining_forward"
        if stage == "lambda":
            return "remaining_lambda"
        return ""

    @staticmethod
    def _count_unresolved_lambda_slots(state: State) -> int:
        slots = list(state.data.get("lambda_slots") or [])
        return int(sum(1 for s in slots if not bool(s.get("resolved", False))))

    @classmethod
    def _state_conflict_profile(cls, state: State) -> Tuple[int, int, int]:
        unresolved_units = len(state.unresolved_units())
        unresolved_lambda = cls._count_unresolved_lambda_slots(state)
        open_boxes = int(
            sum(1 for meta in state.partial_drs.boxes.values() if not bool(meta.get("closed", False)))
        )
        return int(unresolved_units), int(unresolved_lambda), int(open_boxes)

    @classmethod
    def _failure_signature(cls, state: State, *, reason: str, stage: str) -> Tuple[str, str, str, Tuple[int, int, int]]:
        return (
            str(reason),
            str(stage),
            cls._search_state_signature(state),
            cls._state_conflict_profile(state),
        )

    @staticmethod
    def _search_state_signature(state: State) -> str:
        # `done` is not part of canonical_signature(), but decode needs to
        # distinguish "ready to finish" from "already finished".
        return f"done={int(bool(state.done))}\t{state.canonical_signature()}"

    @classmethod
    def _remaining_completion_work(cls, state: State) -> int:
        unresolved_units = len(state.unresolved_units())
        unresolved_lambda = cls._count_unresolved_lambda_slots(state)
        open_boxes = int(
            sum(1 for meta in state.partial_drs.boxes.values() if not bool(meta.get("closed", False)))
        )
        return int(unresolved_units + unresolved_lambda + open_boxes)

    def _is_decode_complete_state(self, state: State) -> bool:
        if hasattr(self.provider, "is_well_formed"):
            try:
                return bool(self.provider.is_well_formed(state))
            except Exception:
                return bool(state.done)
        return bool(state.done)

    def _decode_progress_bonus(self, state: State, action: Action, next_state: State) -> float:
        before = self._remaining_completion_work(state)
        after = self._remaining_completion_work(next_state)
        bonus = 0.0
        if after < before:
            bonus += float(before - after) * float(DECODE_PROGRESS_BONUS_SCALE)

        kind = str(getattr(action, "kind", ""))
        if kind in {"CLOSE_SCOPE_BOX", "LINK_BOX", "BIND_SCOPE_TARGET", "BIND_ROLE_TARGET", "BIND_LAMBDA"}:
            bonus += float(DECODE_CLOSE_ACTION_BONUS)
        if kind == "FINISH":
            bonus += float(DECODE_FINISH_ACTION_BONUS)
        if self._is_decode_complete_state(next_state):
            bonus += float(DECODE_WELL_FORMED_BONUS)
        return float(bonus)

    @classmethod
    def _dedupe_ranked_transitions(
        cls,
        ranked: List[Tuple[Action, State, float]],
    ) -> List[Tuple[Action, State, float]]:
        best_by_sig: Dict[str, Tuple[Action, State, float]] = {}
        for action, next_state, score in ranked:
            sig = cls._search_state_signature(next_state)
            prev = best_by_sig.get(sig)
            if prev is None or float(score) > float(prev[2]):
                best_by_sig[sig] = (action, next_state, float(score))
        out = list(best_by_sig.values())
        out.sort(key=lambda x: (x[2], str(getattr(x[0], "aid", ""))), reverse=True)
        return out

    def _ranked_transitions(
        self,
        state: State,
        legal: List[Tuple[Action, State]],
        score_fn: Any,
    ) -> List[Tuple[Action, State, float]]:
        if not legal:
            return []
        if len(legal) == 1:
            action, next_state = legal[0]
            return [(action, next_state, 0.0)]
        actions = [a for a, _ in legal]
        local_scores = score_fn(state, actions)
        ranked: List[Tuple[Action, State, float]] = []
        for (action, next_state), local in zip(legal, local_scores):
            shaped_score = float(local) + self._decode_progress_bonus(state, action, next_state)
            ranked.append((action, next_state, float(shaped_score)))
        return self._dedupe_ranked_transitions(ranked)

    def decision_points_from_example(
        self,
        ex: Any,
        candidate_cap: Optional[int] = None,
        candidate_cap_mode: str = "train",
    ) -> List[Dict[str, Any]]:
        """
        Produce training decision points:
          each decision point yields:
            - state
            - actions (List[Action])
            - gold_aids (List[str])
        Multi-step tasks will produce multiple points per example.
        """
        points: List[Dict[str, Any]] = []
        state = self.apply_candidate_cap(
            self.provider.init_state(ex),
            mode=candidate_cap_mode,
            candidate_cap=candidate_cap,
        )
        oracle_trace = self.provider.build_oracle_trace(ex, state)
        guard_limit = resolve_decision_steps_guard_limit(len(oracle_trace))
        guard_mode = normalize_decision_steps_guard_mode(DECISION_STEPS_GUARD_MODE)
        no_progress_enabled = bool(DECISION_NO_PROGRESS_GUARD_ENABLED)
        max_repeat_visits = int(max(1, DECISION_NO_PROGRESS_MAX_REPEAT_VISITS))
        max_stall_steps = int(max(1, DECISION_NO_PROGRESS_MAX_STALL_STEPS))
        seen_state_visits: Dict[str, int] = {}
        stall_steps = 0
        oracle_step = 0
        step_guard = 0

        while not state.done:
            state_sig = state.canonical_signature()
            if no_progress_enabled:
                visits = int(seen_state_visits.get(state_sig, 0)) + 1
                seen_state_visits[state_sig] = visits
                if visits > max_repeat_visits:
                    sid = str(state.data.get("sentence_id", ""))
                    log_info(
                        f"[warn] decision_points no-progress revisit sid={sid} "
                        f"step={state.step} visits={visits} allowed={max_repeat_visits}; stop this example."
                    )
                    break
            step_guard += 1
            if guard_limit is not None and step_guard > guard_limit:
                sid = str(state.data.get("sentence_id", ""))
                log_info(
                    f"[warn] decision_points guard hit sid={sid} "
                    f"step={state.step} max={guard_limit} mode={guard_mode} "
                    f"oracle_len={len(oracle_trace)}; stop this example."
                )
                break
            legal = self.legal_transitions(state)
            if len(legal) == 0:
                # dead end; stop
                break
            legal_actions = [a for a, _ in legal]

            gold_ids = self.provider.gold_action_ids(ex, state, legal_actions, oracle_step=oracle_step)

            if len(legal_actions) > 1 and len(gold_ids) < len(legal_actions):
                points.append(
                    {
                        "state": state,
                        "actions": legal_actions,
                        "gold_aids": gold_ids,
                        "oracle_step": oracle_step,
                        "oracle_trace_len": len(oracle_trace),
                    }
                )

            chosen_action: Optional[Action] = None
            next_state: Optional[State] = None
            if len(legal_actions) == 1:
                # deterministic step: auto-apply, no learning needed
                chosen_action = legal_actions[0]
                next_state = legal[0][1]
            else:
                # Teacher forcing over the oracle-equivalent action set.
                for action, candidate_state in legal:
                    if action.aid in gold_ids:
                        chosen_action = action
                        next_state = candidate_state
                        break
                if next_state is None:
                    break

            if next_state is None:
                break

            if no_progress_enabled:
                # FINISH transitions naturally keep the same structural signature.
                # Treat terminal transition as valid progress.
                if not bool(next_state.done):
                    next_sig = next_state.canonical_signature()
                    if next_sig == state_sig:
                        stall_steps += 1
                        if stall_steps >= max_stall_steps:
                            sid = str(state.data.get("sentence_id", ""))
                            log_info(
                                f"[warn] decision_points no-progress stall sid={sid} "
                                f"step={state.step} stall_steps={stall_steps} allowed={max_stall_steps} "
                                f"action={getattr(chosen_action, 'aid', '')}; stop this example."
                            )
                            break
                    else:
                        stall_steps = 0
                else:
                    stall_steps = 0

            state = next_state
            oracle_step += 1

        return points

    def decode_with_backtracking(
        self,
        ex: Any,
        score_fn: Any,
        max_steps: int = 64,
        candidate_cap: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Bounded semantic-level backtracking decoder.
        - Decision unit: semantic action (forward/lambda), not token.
        - Backtracking is bounded by total retries and per-state retries.
        """
        init = self.apply_candidate_cap(
            self.provider.init_state(ex),
            mode="infer",
            candidate_cap=candidate_cap,
        )
        state = init
        trace: List[Action] = []
        total_score = 0.0

        stack: List[Dict[str, Any]] = []
        retry_count_by_sig: Dict[str, int] = {}
        stats: Dict[str, Any] = {
            "backtracks_total": 0,
            "backtracks_forward": 0,
            "backtracks_lambda": 0,
            "backjumps_total": 0,
            "dead_ends": 0,
            "max_stack_depth": 0,
            "pruned_revisits": 0,
            "state_blacklist_total": 0,
            "state_blacklist_hits": 0,
        }

        best_complete: Optional[Tuple[State, float, List[Action]]] = None
        best_seen_score: Dict[str, float] = {
            self._search_state_signature(init): 0.0,
        }
        blacklisted_state_sigs: Set[str] = set()

        def _mark_state_blacklisted(s: State, *, reason: str) -> None:
            sig = self._search_state_signature(s)
            if sig in blacklisted_state_sigs:
                return
            blacklisted_state_sigs.add(sig)
            stats["state_blacklist_total"] += 1
            stats.setdefault("state_blacklist_reasons", {})
            stats["state_blacklist_reasons"][reason] = stats["state_blacklist_reasons"].get(reason, 0) + 1

        def _update_best(s: State, g: float, tr: List[Action]) -> None:
            nonlocal best_complete
            cand = (s.clone(), float(g), list(tr))
            if self._is_decode_complete_state(s):
                if best_complete is None or cand[1] > best_complete[1]:
                    best_complete = cand
            return

        def _score_improves_state(s: State, g: float) -> bool:
            sig = self._search_state_signature(s)
            prev = best_seen_score.get(sig)
            return prev is None or float(g) > float(prev) + 1e-9

        def _record_state_score(s: State, g: float) -> None:
            best_seen_score[self._search_state_signature(s)] = float(g)

        def _resume_from_stack(
            *,
            failure_reason: str,
            failure_stage: str,
            failure_sig: Tuple[str, str, str, Tuple[int, int, int]],
        ) -> Optional[Tuple[State, List[Action], float]]:
            if failure_stage == "terminal":
                return None
            while stack and stats["backtracks_total"] < int(BacktrackCFG.max_backtracks_total):
                target_idx = len(stack) - 1
                target_key = self._resume_target_key_for_stage(failure_stage)
                if target_key:
                    target_idx = -1
                    for idx in range(len(stack) - 1, -1, -1):
                        frame = stack[idx]
                        if int(frame.get(target_key, 0)) > 0:
                            target_idx = idx
                            break
                    if target_idx < 0:
                        return None

                top = stack[target_idx]
                state_sig = str(top.get("state_sig", ""))
                used = int(retry_count_by_sig.get(state_sig, 0))
                ranked = top.get("ranked") or []
                next_idx = int(top.get("next_idx", 0))
                if used >= int(BacktrackCFG.max_retries_per_state) or next_idx >= len(ranked):
                    stack.pop(target_idx)
                    if target_idx < len(stack):
                        stats["backjumps_total"] += 1
                    continue

                seen_failures = top.setdefault("seen_failures", set())
                if failure_sig in seen_failures:
                    stack.pop(target_idx)
                    if target_idx < len(stack):
                        stats["backjumps_total"] += 1
                    continue
                seen_failures.add(failure_sig)

                top["next_idx"] = next_idx + 1
                retry_count_by_sig[state_sig] = used + 1

                action, next_state, local_score = ranked[next_idx]
                stage = action_decision_stage(action)
                penalty = self._backtrack_penalty(stage)
                stats["backtracks_total"] += 1
                if stage == "lambda":
                    stats["backtracks_lambda"] += 1
                else:
                    stats["backtracks_forward"] += 1
                base_trace = list(top["trace_before"])
                base_score = float(top["score_before"])
                cand_score = base_score + float(local_score) - penalty
                if not _score_improves_state(next_state, cand_score):
                    stats["pruned_revisits"] += 1
                    continue
                _record_state_score(next_state, cand_score)
                if target_idx < len(stack) - 1:
                    stats["backjumps_total"] += 1
                return next_state.clone(), base_trace + [action], cand_score
            return None

        limit = int(max_steps)
        if limit <= 0:
            limit = int(TRAJ_DECODE_EMERGENCY_MAX_STEPS)
        emergency_hit = False
        while True:
            _update_best(state, total_score, trace)

            current_sig = self._search_state_signature(state)
            if current_sig in blacklisted_state_sigs:
                stats["state_blacklist_hits"] += 1
                failure_stage = action_decision_stage(trace[-1]) if trace else "forward"
                failure_sig = self._failure_signature(
                    state,
                    reason="blacklisted_state",
                    stage=failure_stage,
                )
                restored = _resume_from_stack(
                    failure_reason="blacklisted_state",
                    failure_stage=failure_stage,
                    failure_sig=failure_sig,
                )
                if restored is None:
                    break
                state, trace, total_score = restored
                continue

            if self._is_decode_complete_state(state) or state.done or len(trace) >= limit:
                if len(trace) >= limit and not self._is_decode_complete_state(state):
                    emergency_hit = True
                failure_stage = action_decision_stage(trace[-1]) if trace else "forward"
                if failure_stage == "terminal":
                    break
                failure_sig = self._failure_signature(
                    state,
                    reason="step_cap" if len(trace) >= limit else "complete",
                    stage=failure_stage,
                )
                restored = _resume_from_stack(
                    failure_reason="step_cap" if len(trace) >= limit else "complete",
                    failure_stage=failure_stage,
                    failure_sig=failure_sig,
                )
                if restored is None:
                    break
                state, trace, total_score = restored
                continue

            legal = self.legal_transitions(state)
            if not legal:
                stats["dead_ends"] += 1
                _mark_state_blacklisted(state, reason="dead_end")
                failure_stage = action_decision_stage(trace[-1]) if trace else "forward"
                failure_sig = self._failure_signature(
                    state,
                    reason="dead_end",
                    stage=failure_stage,
                )
                restored = _resume_from_stack(
                    failure_reason="dead_end",
                    failure_stage=failure_stage,
                    failure_sig=failure_sig,
                )
                if restored is None:
                    break
                state, trace, total_score = restored
                continue

            ranked = self._ranked_transitions(state, legal, score_fn)
            viable: List[Tuple[Action, State, float]] = []
            for action, next_state, local_score in ranked:
                next_sig = self._search_state_signature(next_state)
                if next_sig in blacklisted_state_sigs:
                    stats["state_blacklist_hits"] += 1
                    stats["pruned_revisits"] += 1
                    continue
                cand_score = total_score + float(local_score)
                if _score_improves_state(next_state, cand_score):
                    viable.append((action, next_state, float(local_score)))
                else:
                    stats["pruned_revisits"] += 1

            if not viable:
                stats["dead_ends"] += 1
                failure_stage = action_decision_stage(trace[-1]) if trace else "forward"
                failure_sig = self._failure_signature(
                    state,
                    reason="no_viable",
                    stage=failure_stage,
                )
                restored = _resume_from_stack(
                    failure_reason="no_viable",
                    failure_stage=failure_stage,
                    failure_sig=failure_sig,
                )
                if restored is None:
                    break
                state, trace, total_score = restored
                continue

            chosen_action, chosen_state, chosen_local = viable[0]
            _record_state_score(chosen_state, total_score + float(chosen_local))

            if len(viable) > 1 and self._is_backtracking_enabled_for_action(chosen_action):
                width = max(1, int(BacktrackCFG.branch_width))
                kept = viable[: 1 + width]
                if len(kept) > 1:
                    remaining_forward = sum(
                        1
                        for action, _, _ in kept[1:]
                        if action_decision_stage(action) == "forward"
                    )
                    remaining_lambda = sum(
                        1
                        for action, _, _ in kept[1:]
                        if action_decision_stage(action) == "lambda"
                    )
                    stack.append(
                        {
                            "trace_before": list(trace),
                            "score_before": float(total_score),
                            "state_sig": self._search_state_signature(state),
                            "ranked": kept,
                            "next_idx": 1,
                            "branch_stage": action_decision_stage(chosen_action),
                            "branch_family": str((getattr(chosen_action, "payload", {}) or {}).get("family", "")),
                            "remaining_forward": int(remaining_forward),
                            "remaining_lambda": int(remaining_lambda),
                            "seen_failures": set(),
                        }
                    )
                    stats["max_stack_depth"] = max(stats["max_stack_depth"], len(stack))

            state = chosen_state
            trace.append(chosen_action)
            total_score += float(chosen_local)

        complete_found = best_complete is not None
        if complete_found:
            best = best_complete
        else:
            best = (init.clone(), float("-inf"), [])
        stats["complete_found"] = bool(complete_found)
        stats["steps_emergency_capped"] = bool(emergency_hit and not complete_found)
        return {
            "state": best[0],
            "score": best[1],
            "trace": best[2],
            "complete": bool(complete_found),
            "search_stats": stats,
        }

    def decode_with_beam(
        self,
        ex: Any,
        score_fn: Any,
        beam_size: int = 4,
        max_steps: int = 8,
        candidate_cap: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Structured decoding with additive trajectory score:
          global_score = sum_t score(state_t, action_t)
        """
        init = self.apply_candidate_cap(
            self.provider.init_state(ex),
            mode="infer",
            candidate_cap=candidate_cap,
        )
        beam: List[Tuple[State, float, List[Action]]] = [(init, 0.0, [])]
        completed: List[Tuple[State, float, List[Action]]] = []
        best_seen_score: Dict[str, float] = {
            self._search_state_signature(init): 0.0,
        }

        def _score_improves_state(s: State, g: float) -> bool:
            sig = self._search_state_signature(s)
            prev = best_seen_score.get(sig)
            return prev is None or float(g) > float(prev) + 1e-9

        def _record_state_score(s: State, g: float) -> None:
            best_seen_score[self._search_state_signature(s)] = float(g)

        def _dedupe_beam_items(
            items: List[Tuple[State, float, List[Action]]],
        ) -> List[Tuple[State, float, List[Action]]]:
            best_by_sig: Dict[str, Tuple[State, float, List[Action]]] = {}
            for cand_state, cand_score, cand_trace in items:
                sig = self._search_state_signature(cand_state)
                prev = best_by_sig.get(sig)
                if prev is None or float(cand_score) > float(prev[1]):
                    best_by_sig[sig] = (cand_state, float(cand_score), list(cand_trace))
            return list(best_by_sig.values())

        limit = int(max_steps)
        if limit <= 0:
            limit = int(TRAJ_DECODE_EMERGENCY_MAX_STEPS)
        pruned_revisits = 0
        emergency_hit = False

        for _ in range(limit):
            expanded: List[Tuple[State, float, List[Action]]] = []
            for state, gscore, trace in beam:
                if self._is_decode_complete_state(state):
                    completed.append((state, gscore, trace))
                    continue
                if state.done:
                    continue
                legal = self.legal_transitions(state)
                if not legal:
                    continue
                if len(legal) == 1:
                    action, next_state = legal[0]
                    shaped = gscore + self._decode_progress_bonus(state, action, next_state)
                    if _score_improves_state(next_state, shaped):
                        _record_state_score(next_state, shaped)
                        expanded.append((next_state, float(shaped), trace + [action]))
                    else:
                        pruned_revisits += 1
                    continue

                for action, next_state, local in self._ranked_transitions(state, legal, score_fn):
                    shaped = gscore + float(local)
                    if _score_improves_state(next_state, shaped):
                        _record_state_score(next_state, shaped)
                        expanded.append((next_state, float(shaped), trace + [action]))
                    else:
                        pruned_revisits += 1

            if not expanded:
                break
            expanded = _dedupe_beam_items(expanded)
            expanded.sort(key=lambda x: x[1], reverse=True)
            beam = expanded[: max(1, beam_size)]
            if all(self._is_decode_complete_state(s) or s.done for s, _, _ in beam):
                completed.extend([x for x in beam if self._is_decode_complete_state(x[0])])
                break
        else:
            emergency_hit = True

        completed = _dedupe_beam_items(completed)
        completed.sort(key=lambda x: x[1], reverse=True)
        complete_found = bool(completed)
        if complete_found:
            best_state, best_score, best_trace = completed[0]
        else:
            best_state, best_score, best_trace = init.clone(), float("-inf"), []
        return {
            "state": best_state,
            "score": best_score,
            "trace": best_trace,
            "complete": bool(complete_found),
            "search_stats": {
                "complete_found": bool(complete_found),
                "steps_emergency_capped": bool(emergency_hit and not complete_found),
                "pruned_revisits": int(pruned_revisits),
                "beam_size": int(beam_size),
            },
        }


# ================================================================
# Build SFT dataset: variable-K action scoring
# ================================================================
def build_sft_dataset(
    examples: List[Any],
    engine: RolloutEngine,
    split_name: str = "train",
    progress_every: int = DATASET_BUILD_PROGRESS_EVERY,
    status_cb: Optional[Any] = None,
    jsonl_out_path: Optional[str] = None,
    resume_state_path: Optional[str] = None,
    resume_id: str = "",
) -> Dataset:
    """
    Convert each decision point into multiple (state, action) items:
      label=1 if action is gold else 0

    This supports variable K actions per state.
    """
    total = len(examples)
    if total == 0:
        return Dataset.from_dict(
            {
                "text": [],
                "label": [],
                "group_id": [],
                "aid": [],
                "gold_aids": [],
            }
        )

    builder = PreferenceDatasetBuilder()
    stream_threshold = 50000
    stream_to_jsonl = bool(jsonl_out_path) or total >= stream_threshold
    stream_path: Optional[str] = None
    stream_is_temp = False
    fout = None

    texts: List[str] = []
    labels: List[float] = []
    group_ids: List[str] = []
    aids: List[str] = []
    gold_aids: List[str] = []

    # Resume support for preempted workers (cache mode only).
    resume_token = str(resume_id or f"{split_name}:default")
    resume_examples_done = 0
    decision_points = 0
    rows_now = 0
    rows_at_resume = 0
    strict_gold = env_flag("CACHE_FAIL_ON_ZERO_GOLD", default=True)

    resume_state: Dict[str, Any] = {}
    if resume_state_path and os.path.exists(resume_state_path):
        try:
            with open(resume_state_path, "r", encoding="utf-8") as f:
                resume_state = dict(json.load(f) or {})
        except Exception:
            resume_state = {}

    if stream_to_jsonl:
        if jsonl_out_path:
            stream_path = str(jsonl_out_path)
            parent = os.path.dirname(stream_path)
            if parent:
                os.makedirs(parent, exist_ok=True)

            # Fast path: this split already finished in a previous attempt.
            if (
                resume_state
                and str(resume_state.get("resume_id", "")) == resume_token
                and bool(resume_state.get("completed", False))
                and int(resume_state.get("examples_done", 0)) >= total
                and os.path.exists(stream_path)
            ):
                try:
                    log_info(
                        f"[SFT][{split_name}] resume state is complete; loading cached split from {stream_path}"
                    )
                    dataset = Dataset.from_json(stream_path)
                    log_info(f"[SFT][{split_name}] streamed dataset ready rows={len(dataset)}")
                    return dataset
                except Exception as exc:
                    log_info(
                        f"[warn] completed resume state load failed for split={split_name}: "
                        f"{type(exc).__name__}: {exc}; rebuilding split."
                    )

            open_mode = "w"
            if (
                resume_state
                and str(resume_state.get("resume_id", "")) == resume_token
                and not bool(resume_state.get("completed", False))
                and os.path.exists(stream_path)
            ):
                saved_done = int(resume_state.get("examples_done", 0))
                saved_rows = int(resume_state.get("rows", 0))
                saved_points = int(resume_state.get("decision_points", 0))
                saved_bytes = int(resume_state.get("stream_bytes", -1))
                if saved_done > 0:
                    resume_examples_done = min(saved_done, total)
                    rows_now = max(0, saved_rows)
                    decision_points = max(0, saved_points)
                    rows_at_resume = rows_now
                    try:
                        file_size = os.path.getsize(stream_path)
                        trunc_to = file_size if saved_bytes < 0 else max(0, min(saved_bytes, file_size))
                        if saved_bytes >= 0 and file_size > 0:
                            mismatch = abs(file_size - saved_bytes)
                            if mismatch > max(64 * 1024 * 1024, int(file_size * 0.20)):
                                log_info(
                                    f"[warn] sft resume bytes mismatch split={split_name}: "
                                    f"saved={saved_bytes} actual={file_size}; "
                                    "ignore saved bytes and keep full file for safety."
                                )
                                trunc_to = file_size
                        with open(stream_path, "rb+") as fb:
                            fb.truncate(trunc_to)
                        open_mode = "a"
                        log_info(
                            f"[SFT][{split_name}] resuming from ex={resume_examples_done}/{total} "
                            f"rows={rows_now} points={decision_points} bytes={trunc_to}"
                        )
                    except Exception as exc:
                        resume_examples_done = 0
                        rows_now = 0
                        decision_points = 0
                        rows_at_resume = 0
                        open_mode = "w"
                        log_info(
                            f"[warn] failed to resume split={split_name}: {type(exc).__name__}: {exc}; "
                            "rebuilding this split from scratch."
                        )

            fout = open(stream_path, open_mode, encoding="utf-8")
        else:
            tmp = tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                suffix=f".{split_name}.jsonl",
                prefix="lambda_drt_sft_",
                delete=False,
            )
            stream_path = tmp.name
            stream_is_temp = True
            fout = tmp
        log_info(f"[SFT][{split_name}] using streamed jsonl writer: {stream_path}")

    def _persist_resume_state(examples_done: int, completed: bool) -> None:
        if not (resume_state_path and stream_to_jsonl and jsonl_out_path and stream_path):
            return
        try:
            if fout is not None and not getattr(fout, "closed", True):
                fout.flush()
            stream_bytes = os.path.getsize(stream_path) if os.path.exists(stream_path) else 0
            payload = {
                "updated_at": datetime.now().isoformat(),
                "resume_id": resume_token,
                "split": split_name,
                "examples_total": int(total),
                "examples_done": int(examples_done),
                "decision_points": int(decision_points),
                "rows": int(rows_now),
                "stream_bytes": int(stream_bytes),
                "completed": bool(completed),
            }
            tmp_path = f"{resume_state_path}.tmp"
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
            os.replace(tmp_path, resume_state_path)
        except Exception as exc:
            log_info(
                f"[warn] failed to persist resume state split={split_name}: {type(exc).__name__}: {exc}"
            )

    def _append_row(text: str, label: float, group_id: str, aid: str, gold: str) -> None:
        nonlocal rows_now
        rows_now += 1
        if stream_to_jsonl and fout is not None:
            fout.write(
                json.dumps(
                    {
                        "text": text,
                        "label": float(label),
                        "group_id": group_id,
                        "aid": aid,
                        "gold_aids": gold,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            return
        texts.append(text)
        labels.append(float(label))
        group_ids.append(group_id)
        aids.append(aid)
        gold_aids.append(gold)

    heartbeat_every = max(1, int(progress_every))
    split_candidate_cap = candidate_cap_for_split(split_name)
    split_candidate_mode = "train" if str(split_name or "").strip().lower().startswith("train") else "eval"
    t0 = time.time()
    last_log_t = t0
    for idx, ex in enumerate(examples, start=1):
        if idx <= resume_examples_done:
            continue
        points = engine.decision_points_from_example(
            ex,
            candidate_cap=split_candidate_cap,
            candidate_cap_mode=split_candidate_mode,
        )
        decision_points += len(points)
        decision_rows = builder.build_rows(points, engine.encoder.encode)
        for r in decision_rows:
            _append_row(
                text=r.text,
                label=float(r.label),
                group_id=str(r.group_id),
                aid=str(r.aid),
                gold=str(r.gold_aids),
            )

        now = time.time()
        if should_emit_dataset_progress(
            idx=idx,
            total=total,
            first_idx=resume_examples_done + 1,
            last_log_t=last_log_t,
            heartbeat_every=heartbeat_every,
            now=now,
        ):
            elapsed = max(1e-6, now - t0)
            built_examples = max(1, idx - resume_examples_done)
            built_rows = max(0, rows_now - rows_at_resume)
            ex_per_s = built_examples / elapsed
            rows_per_s = built_rows / elapsed
            est_rows = int(rows_now / idx * total) if idx > 0 else rows_now
            rss = current_rss_gb()
            sid = str(getattr(ex, "sid", "")) if ex is not None else ""
            sid_msg = f" sid={sid}" if sid else ""
            log_info(
                f"[SFT][{split_name}] build progress ex={idx}/{total} "
                f"({idx/total:.1%}) points={decision_points} rows={rows_now} "
                f"est_rows={est_rows} ex/s={ex_per_s:.2f} rows/s={rows_per_s:.2f} "
                f"rss={rss:.2f}GB{sid_msg}"
            )
            if status_cb is not None:
                try:
                    status_cb(
                        split=split_name,
                        examples_done=idx,
                        examples_total=total,
                        decision_points=decision_points,
                        rows=rows_now,
                        est_rows=est_rows,
                        rss_gb=float(rss),
                    )
                except Exception:
                    pass
            _persist_resume_state(examples_done=idx, completed=False)
            last_log_t = now

        if idx % (heartbeat_every * 4) == 0:
            gc.collect()

    if fout is not None:
        fout.flush()
        fout.close()

    _persist_resume_state(examples_done=total, completed=True)

    if stream_to_jsonl and stream_path is not None:
        log_info(f"[SFT][{split_name}] loading streamed jsonl dataset from {stream_path}")
        try:
            dataset = Dataset.from_json(stream_path)
        except Exception as exc:
            log_info(
                f"[warn] Dataset.from_json failed for split={split_name}: "
                f"{type(exc).__name__}: {exc}; fallback to in-memory load."
            )
            texts.clear()
            labels.clear()
            group_ids.clear()
            aids.clear()
            gold_aids.clear()
            with open(stream_path, "r", encoding="utf-8") as fin:
                for line in fin:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    texts.append(str(obj.get("text", "")))
                    labels.append(float(obj.get("label", 0.0)))
                    group_ids.append(str(obj.get("group_id", "")))
                    aids.append(str(obj.get("aid", "")))
                    gold_aids.append(str(obj.get("gold_aids", "[]")))
            dataset = Dataset.from_dict(
                {
                    "text": texts,
                    "label": labels,
                    "group_id": group_ids,
                    "aid": aids,
                    "gold_aids": gold_aids,
                }
            )
        log_info(f"[SFT][{split_name}] streamed dataset ready rows={len(dataset)}")
        if stream_is_temp:
            try:
                os.remove(stream_path)
            except Exception:
                pass
        return dataset

    return Dataset.from_dict(
        {
            "text": texts,
            "label": labels,
            "group_id": group_ids,
            "aid": aids,
            "gold_aids": gold_aids,
        }
    )


def build_shared_point_dataset(
    examples: List[Any],
    engine: RolloutEngine,
    split_name: str = "train",
    progress_every: int = DATASET_BUILD_PROGRESS_EVERY,
    status_cb: Optional[Any] = None,
    jsonl_out_path: Optional[str] = None,
    resume_state_path: Optional[str] = None,
    resume_id: str = "",
    materialize_dataset: bool = True,
) -> Tuple[Optional[Dataset], int]:
    """
    Build shared state-level cache rows from decision points.
    One row = one decision point with all candidate actions:
      - texts: list[str] (encoded (state, action) prompts)
      - gold_mask: list[bool]
      - aids: list[str]
      - kinds: list[str]
      - semantic_pref: list[float]
      - backtrack_cost: list[float]
      - group_id: str
      - gold_aids: json str
    """
    total = len(examples)
    if total == 0:
        if materialize_dataset:
            ds = Dataset.from_dict(
                {
                    "texts": [],
                    "gold_mask": [],
                    "aids": [],
                    "kinds": [],
                    "families": [],
                    "semantic_pref": [],
                    "backtrack_cost": [],
                    "group_id": [],
                    "gold_aids": [],
                }
            )
            return ds, 0
        return None, 0

    stream_threshold = 50000
    stream_to_jsonl = bool(jsonl_out_path) or total >= stream_threshold
    stream_path: Optional[str] = None
    stream_is_temp = False
    fout = None

    texts_col: List[List[str]] = []
    gold_mask_col: List[List[bool]] = []
    aids_col: List[List[str]] = []
    kinds_col: List[List[str]] = []
    families_col: List[List[str]] = []
    semantic_pref_col: List[List[float]] = []
    backtrack_cost_col: List[List[float]] = []
    group_ids: List[str] = []
    gold_aids_col: List[str] = []

    resume_token = str(resume_id or f"{split_name}:default")
    resume_examples_done = 0
    decision_points = 0
    rows_now = 0
    rows_at_resume = 0

    resume_state: Dict[str, Any] = {}
    if resume_state_path and os.path.exists(resume_state_path):
        try:
            with open(resume_state_path, "r", encoding="utf-8") as f:
                resume_state = dict(json.load(f) or {})
        except Exception:
            resume_state = {}

    if stream_to_jsonl:
        if jsonl_out_path:
            stream_path = str(jsonl_out_path)
            parent = os.path.dirname(stream_path)
            if parent:
                os.makedirs(parent, exist_ok=True)

            if (
                resume_state
                and str(resume_state.get("resume_id", "")) == resume_token
                and bool(resume_state.get("completed", False))
                and int(resume_state.get("examples_done", 0)) >= total
                and os.path.exists(stream_path)
            ):
                try:
                    if materialize_dataset:
                        log_info(
                            f"[SHARED][{split_name}] resume state is complete; "
                            f"loading cached split from {stream_path}"
                        )
                        dataset = Dataset.from_json(stream_path)
                        rows_ready = int(len(dataset))
                        expected_rows = int(resume_state.get("rows", 0))
                        if expected_rows > 0 and rows_ready != expected_rows:
                            raise ValueError(
                                f"completed resume row-count mismatch: resume={expected_rows} actual={rows_ready}"
                            )
                        log_info(f"[SHARED][{split_name}] streamed dataset ready rows={rows_ready}")
                        return dataset, rows_ready
                    rows_ready = scan_grouped_cache_jsonl(
                        stream_path,
                        row_kind="shared",
                        context=f"[SHARED][{split_name}] completed resume",
                    )
                    expected_rows = int(resume_state.get("rows", 0))
                    if expected_rows > 0 and rows_ready != expected_rows:
                        raise ValueError(
                            f"completed resume row-count mismatch: resume={expected_rows} actual={rows_ready}"
                        )
                    log_info(
                        f"[SHARED][{split_name}] resume state is complete; "
                        f"skip materialization and use cached rows={rows_ready}"
                    )
                    return None, int(rows_ready)
                except Exception as exc:
                    log_info(
                        f"[warn] completed resume load failed split={split_name}: "
                        f"{type(exc).__name__}: {exc}; rebuilding split."
                    )

            open_mode = "w"
            if (
                resume_state
                and str(resume_state.get("resume_id", "")) == resume_token
                and not bool(resume_state.get("completed", False))
                and os.path.exists(stream_path)
            ):
                saved_done = int(resume_state.get("examples_done", 0))
                saved_rows = int(resume_state.get("rows", 0))
                saved_points = int(resume_state.get("decision_points", 0))
                saved_bytes = int(resume_state.get("stream_bytes", -1))
                if saved_done > 0:
                    resume_examples_done = min(saved_done, total)
                    rows_now = max(0, saved_rows)
                    decision_points = max(0, saved_points)
                    rows_at_resume = rows_now
                    try:
                        file_size = os.path.getsize(stream_path)
                        trunc_to = file_size if saved_bytes < 0 else max(0, min(saved_bytes, file_size))
                        if saved_bytes >= 0 and file_size > 0:
                            mismatch = abs(file_size - saved_bytes)
                            if mismatch > max(64 * 1024 * 1024, int(file_size * 0.20)):
                                log_info(
                                    f"[warn] shared resume bytes mismatch split={split_name}: "
                                    f"saved={saved_bytes} actual={file_size}; "
                                    "ignore saved bytes and keep full file for safety."
                                )
                                trunc_to = file_size
                        with open(stream_path, "rb+") as fb:
                            fb.truncate(trunc_to)
                        open_mode = "a"
                        log_info(
                            f"[SHARED][{split_name}] resuming from ex={resume_examples_done}/{total} "
                            f"rows={rows_now} points={decision_points} bytes={trunc_to}"
                        )
                    except Exception as exc:
                        resume_examples_done = 0
                        rows_now = 0
                        decision_points = 0
                        rows_at_resume = 0
                        open_mode = "w"
                        log_info(
                            f"[warn] failed to resume shared split={split_name}: "
                            f"{type(exc).__name__}: {exc}; rebuilding from scratch."
                        )

            fout = open(stream_path, open_mode, encoding="utf-8")
        else:
            tmp = tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                suffix=f".{split_name}.jsonl",
                prefix="lambda_drt_shared_",
                delete=False,
            )
            stream_path = tmp.name
            stream_is_temp = True
            fout = tmp
        log_info(f"[SHARED][{split_name}] using streamed jsonl writer: {stream_path}")

    def _persist_resume_state(examples_done: int, completed: bool) -> None:
        if not (resume_state_path and stream_to_jsonl and jsonl_out_path and stream_path):
            return
        try:
            if fout is not None and not getattr(fout, "closed", True):
                fout.flush()
            stream_bytes = os.path.getsize(stream_path) if os.path.exists(stream_path) else 0
            payload = {
                "updated_at": datetime.now().isoformat(),
                "resume_id": resume_token,
                "split": split_name,
                "examples_total": int(total),
                "examples_done": int(examples_done),
                "decision_points": int(decision_points),
                "rows": int(rows_now),
                "stream_bytes": int(stream_bytes),
                "completed": bool(completed),
            }
            tmp_path = f"{resume_state_path}.tmp"
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
            os.replace(tmp_path, resume_state_path)
        except Exception as exc:
            log_info(
                f"[warn] failed to persist shared resume split={split_name}: "
                f"{type(exc).__name__}: {exc}"
            )

    def _append_row(
        texts: List[str],
        gold_mask: List[bool],
        aids: List[str],
        kinds: List[str],
        families: List[str],
        semantic_pref: List[float],
        backtrack_cost: List[float],
        group_id: str,
        gold_aids: str,
    ) -> None:
        nonlocal rows_now
        if strict_gold and (not gold_mask or int(sum(bool(x) for x in gold_mask)) <= 0):
            raise ValueError(
                f"[SHARED][{split_name}] zero-gold decision row group_id={group_id!r} "
                f"gold_aids={gold_aids!r}; exact oracle action is absent from legal candidates."
            )
        rows_now += 1
        if stream_to_jsonl and fout is not None:
            fout.write(
                json.dumps(
                    {
                        "texts": texts,
                        "gold_mask": gold_mask,
                        "aids": aids,
                        "kinds": kinds,
                        "families": families,
                        "semantic_pref": semantic_pref,
                        "backtrack_cost": backtrack_cost,
                        "group_id": group_id,
                        "gold_aids": gold_aids,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            return
        texts_col.append(texts)
        gold_mask_col.append(gold_mask)
        aids_col.append(aids)
        kinds_col.append(kinds)
        families_col.append(families)
        semantic_pref_col.append(semantic_pref)
        backtrack_cost_col.append(backtrack_cost)
        group_ids.append(group_id)
        gold_aids_col.append(gold_aids)

    heartbeat_every = max(1, int(progress_every))
    split_candidate_cap = candidate_cap_for_split(split_name)
    split_candidate_mode = "train" if str(split_name or "").strip().lower().startswith("train") else "eval"
    t0 = time.time()
    last_log_t = t0
    for idx, ex in enumerate(examples, start=1):
        if idx <= resume_examples_done:
            continue
        points = engine.decision_points_from_example(
            ex,
            candidate_cap=split_candidate_cap,
            candidate_cap_mode=split_candidate_mode,
        )
        decision_points += len(points)
        for pt in points:
            state = pt["state"]
            actions = pt["actions"]
            gold_ids = pt["gold_aids"]
            oracle_step = int(pt.get("oracle_step", 0))
            gold_set = set(gold_ids)
            texts = [engine.encoder.encode(state, a) for a in actions]
            semantic_pref = [
                float(engine.provider.semantic_preference_score(ex, state, a, oracle_step=oracle_step))
                for a in actions
            ]
            backtrack_cost = [float(backtrack_cost_for_action(a)) for a in actions]
            _append_row(
                texts=texts,
                gold_mask=[a.aid in gold_set for a in actions],
                aids=[str(a.aid) for a in actions],
                kinds=[str(a.kind) for a in actions],
                families=[str((a.payload or {}).get("family", "")) for a in actions],
                semantic_pref=semantic_pref,
                backtrack_cost=backtrack_cost,
                group_id=f'{state.data.get("sentence_id", "")}_step{state.step}',
                gold_aids=json.dumps(sorted(gold_ids)),
            )

        now = time.time()
        if should_emit_dataset_progress(
            idx=idx,
            total=total,
            first_idx=resume_examples_done + 1,
            last_log_t=last_log_t,
            heartbeat_every=heartbeat_every,
            now=now,
        ):
            elapsed = max(1e-6, now - t0)
            built_examples = max(1, idx - resume_examples_done)
            built_rows = max(0, rows_now - rows_at_resume)
            ex_per_s = built_examples / elapsed
            rows_per_s = built_rows / elapsed
            est_rows = int(rows_now / idx * total) if idx > 0 else rows_now
            rss = current_rss_gb()
            sid = str(getattr(ex, "sid", "")) if ex is not None else ""
            sid_msg = f" sid={sid}" if sid else ""
            log_info(
                f"[SHARED][{split_name}] build progress ex={idx}/{total} "
                f"({idx/total:.1%}) points={decision_points} rows={rows_now} "
                f"est_rows={est_rows} ex/s={ex_per_s:.2f} rows/s={rows_per_s:.2f} "
                f"rss={rss:.2f}GB{sid_msg}"
            )
            if status_cb is not None:
                try:
                    status_cb(
                        split=split_name,
                        examples_done=idx,
                        examples_total=total,
                        decision_points=decision_points,
                        rows=rows_now,
                        est_rows=est_rows,
                        rss_gb=float(rss),
                    )
                except Exception:
                    pass
            _persist_resume_state(examples_done=idx, completed=False)
            last_log_t = now

        if idx % (heartbeat_every * 4) == 0:
            gc.collect()

    if fout is not None:
        fout.flush()
        fout.close()

    _persist_resume_state(examples_done=total, completed=True)

    if stream_to_jsonl and stream_path is not None:
        if materialize_dataset:
            log_info(f"[SHARED][{split_name}] loading streamed jsonl dataset from {stream_path}")
            try:
                dataset = Dataset.from_json(stream_path)
            except Exception as exc:
                log_info(
                    f"[warn] Dataset.from_json failed for shared split={split_name}: "
                    f"{type(exc).__name__}: {exc}; fallback to in-memory load."
                )
                texts_col.clear()
                gold_mask_col.clear()
                aids_col.clear()
                kinds_col.clear()
                semantic_pref_col.clear()
                backtrack_cost_col.clear()
                group_ids.clear()
                gold_aids_col.clear()
                with open(stream_path, "r", encoding="utf-8") as fin:
                    for line in fin:
                        line = line.strip()
                        if not line:
                            continue
                        obj = json.loads(line)
                        texts_col.append(list(obj.get("texts", [])))
                        gold_mask_col.append([bool(x) for x in obj.get("gold_mask", [])])
                        aids_col.append([str(x) for x in obj.get("aids", [])])
                        kinds_col.append([str(x) for x in obj.get("kinds", [])])
                        families_col.append([str(x) for x in obj.get("families", [])])
                        semantic_pref_col.append([float(x) for x in obj.get("semantic_pref", [])])
                        backtrack_cost_col.append([float(x) for x in obj.get("backtrack_cost", [])])
                        group_ids.append(str(obj.get("group_id", "")))
                        gold_aids_col.append(str(obj.get("gold_aids", "[]")))
                dataset = Dataset.from_dict(
                    {
                        "texts": texts_col,
                        "gold_mask": gold_mask_col,
                        "aids": aids_col,
                        "kinds": kinds_col,
                        "families": families_col,
                        "semantic_pref": semantic_pref_col,
                        "backtrack_cost": backtrack_cost_col,
                        "group_id": group_ids,
                        "gold_aids": gold_aids_col,
                    }
                )
            rows_ready = int(len(dataset))
            log_info(f"[SHARED][{split_name}] streamed dataset ready rows={rows_ready}")
            if stream_is_temp:
                try:
                    os.remove(stream_path)
                except Exception:
                    pass
            return dataset, rows_ready

        rows_ready = int(rows_now)
        log_info(
            f"[SHARED][{split_name}] stream completed rows={rows_ready}; "
            "skip Dataset.from_json materialization."
        )
        if stream_is_temp:
            try:
                os.remove(stream_path)
            except Exception:
                pass
        return None, rows_ready

    if materialize_dataset:
        dataset = Dataset.from_dict(
            {
                "texts": texts_col,
                "gold_mask": gold_mask_col,
                "aids": aids_col,
                "kinds": kinds_col,
                "families": families_col,
                "semantic_pref": semantic_pref_col,
                "backtrack_cost": backtrack_cost_col,
                "group_id": group_ids,
                "gold_aids": gold_aids_col,
            }
        )
        return dataset, int(len(dataset))

    return None, int(rows_now)


def build_sft_dataset_from_shared_points(
    shared_points: Iterable[Dict[str, Any]],
    tokenizer: AutoTokenizer,
    split_name: str = "train",
    progress_every: int = DATASET_BUILD_PROGRESS_EVERY,
    jsonl_out_path: Optional[str] = None,
    resume_state_path: Optional[str] = None,
    resume_id: str = "",
    total_points_hint: int = 0,
    materialize_dataset: bool = True,
) -> Tuple[Optional[Dataset], int]:
    total_points = int(total_points_hint if total_points_hint > 0 else len(shared_points))  # type: ignore[arg-type]
    if total_points == 0:
        if materialize_dataset:
            ds = Dataset.from_dict(
                {
                    "input_ids": [],
                    "attention_mask": [],
                    "gold_mask": [],
                    "aids": [],
                    "kinds": [],
                    "families": [],
                    "input_lens": [],
                    "truncated": [],
                    "group_id": [],
                    "gold_aids": [],
                }
            )
            return ds, 0
        return None, 0

    stream_threshold = 50000
    stream_to_jsonl = bool(jsonl_out_path) or total_points >= stream_threshold
    stream_path: Optional[str] = None
    stream_is_temp = False
    fout = None

    input_ids_col: List[List[List[int]]] = []
    attention_mask_col: List[List[List[int]]] = []
    gold_mask_col: List[List[bool]] = []
    aids_col: List[List[str]] = []
    kinds_col: List[List[str]] = []
    families_col: List[List[str]] = []
    input_lens_col: List[List[int]] = []
    truncated_col: List[List[bool]] = []
    group_ids: List[str] = []
    gold_aids: List[str] = []
    resume_token = str(resume_id or f"{split_name}:default")
    resume_points_done = 0
    rows_now = 0
    rows_at_resume = 0

    resume_state: Dict[str, Any] = {}
    if resume_state_path and os.path.exists(resume_state_path):
        try:
            with open(resume_state_path, "r", encoding="utf-8") as f:
                resume_state = dict(json.load(f) or {})
        except Exception:
            resume_state = {}

    if stream_to_jsonl:
        if jsonl_out_path:
            stream_path = str(jsonl_out_path)
            parent = os.path.dirname(stream_path)
            if parent:
                os.makedirs(parent, exist_ok=True)

            if (
                resume_state
                and str(resume_state.get("resume_id", "")) == resume_token
                and bool(resume_state.get("completed", False))
                and int(resume_state.get("points_done", 0)) >= total_points
                and os.path.exists(stream_path)
            ):
                try:
                    if materialize_dataset:
                        log_info(
                            f"[SFT][{split_name}] shared->point-cache resume state complete; "
                            f"loading cached split from {stream_path}"
                        )
                        dataset = Dataset.from_json(stream_path)
                        rows_ready = int(len(dataset))
                        expected_rows = int(resume_state.get("rows", 0))
                        if expected_rows > 0 and rows_ready != expected_rows:
                            raise ValueError(
                                f"completed resume row-count mismatch: resume={expected_rows} actual={rows_ready}"
                            )
                        log_info(f"[SFT][{split_name}] grouped point dataset ready rows={rows_ready}")
                        return dataset, rows_ready
                    rows_ready = scan_grouped_cache_jsonl(
                        stream_path,
                        row_kind="sft",
                        context=f"[SFT][{split_name}] completed resume",
                    )
                    expected_rows = int(resume_state.get("rows", 0))
                    if expected_rows > 0 and rows_ready != expected_rows:
                        raise ValueError(
                            f"completed resume row-count mismatch: resume={expected_rows} actual={rows_ready}"
                        )
                    log_info(
                        f"[SFT][{split_name}] shared->point-cache resume state complete; "
                        f"skip materialization and use cached rows={rows_ready}"
                    )
                    return None, int(rows_ready)
                except Exception as exc:
                    log_info(
                        f"[warn] shared->point-cache completed resume load failed split={split_name}: "
                        f"{type(exc).__name__}: {exc}; rebuilding split."
                    )

            open_mode = "w"
            if (
                resume_state
                and str(resume_state.get("resume_id", "")) == resume_token
                and not bool(resume_state.get("completed", False))
                and os.path.exists(stream_path)
            ):
                saved_done = int(resume_state.get("points_done", 0))
                saved_rows = int(resume_state.get("rows", 0))
                saved_bytes = int(resume_state.get("stream_bytes", -1))
                if saved_done > 0:
                    resume_points_done = min(saved_done, total_points)
                    rows_now = max(0, saved_rows)
                    rows_at_resume = rows_now
                    try:
                        file_size = os.path.getsize(stream_path)
                        trunc_to = file_size if saved_bytes < 0 else max(0, min(saved_bytes, file_size))
                        with open(stream_path, "rb+") as fb:
                            fb.truncate(trunc_to)
                        open_mode = "a"
                        log_info(
                            f"[SFT][{split_name}] shared->point-cache resume from point="
                            f"{resume_points_done}/{total_points} rows={rows_now} bytes={trunc_to}"
                        )
                    except Exception as exc:
                        resume_points_done = 0
                        rows_now = 0
                        rows_at_resume = 0
                        open_mode = "w"
                        log_info(
                            f"[warn] shared->point-cache resume failed split={split_name}: "
                            f"{type(exc).__name__}: {exc}; rebuilding from scratch."
                        )

            fout = open(stream_path, open_mode, encoding="utf-8")
        else:
            tmp = tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                suffix=f".{split_name}.jsonl",
                prefix="lambda_drt_sft_from_shared_",
                delete=False,
            )
            stream_path = tmp.name
            stream_is_temp = True
            fout = tmp
        log_info(f"[SFT][{split_name}] using grouped-point jsonl writer: {stream_path}")

    def _persist_resume(points_done: int, completed: bool) -> None:
        if not (resume_state_path and stream_to_jsonl and jsonl_out_path and stream_path):
            return
        try:
            if fout is not None and not getattr(fout, "closed", True):
                fout.flush()
            stream_bytes = os.path.getsize(stream_path) if os.path.exists(stream_path) else 0
            payload = {
                "updated_at": datetime.now().isoformat(),
                "resume_id": resume_token,
                "split": split_name,
                "points_total": int(total_points),
                "points_done": int(points_done),
                "rows": int(rows_now),
                "stream_bytes": int(stream_bytes),
                "completed": bool(completed),
            }
            tmp_path = f"{resume_state_path}.tmp"
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
            os.replace(tmp_path, resume_state_path)
        except Exception as exc:
            log_info(
                f"[warn] failed to persist grouped-point resume split={split_name}: "
                f"{type(exc).__name__}: {exc}"
            )

    def _append_row(
        input_ids: List[List[int]],
        attention_mask: List[List[int]],
        gold_mask: List[bool],
        aids: List[str],
        kinds: List[str],
        families: List[str],
        input_lens: List[int],
        truncated: List[bool],
        group_id: str,
        gold: str,
    ) -> None:
        nonlocal rows_now
        if not gold_mask or int(sum(bool(x) for x in gold_mask)) <= 0:
            raise ValueError(
                f"[SFT][{split_name}] zero-gold tokenized row group_id={group_id!r} "
                f"gold_aids={gold!r}; tokenization/candidate alignment removed all gold candidates."
            )
        rows_now += 1
        if stream_to_jsonl and fout is not None:
            fout.write(
                json.dumps(
                    {
                        "input_ids": input_ids,
                        "attention_mask": attention_mask,
                        "gold_mask": gold_mask,
                        "aids": aids,
                        "kinds": kinds,
                        "families": families,
                        "input_lens": input_lens,
                        "truncated": truncated,
                        "group_id": group_id,
                        "gold_aids": gold,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            return
        input_ids_col.append(input_ids)
        attention_mask_col.append(attention_mask)
        gold_mask_col.append(gold_mask)
        aids_col.append(aids)
        kinds_col.append(kinds)
        families_col.append(families)
        input_lens_col.append(input_lens)
        truncated_col.append(truncated)
        group_ids.append(group_id)
        gold_aids.append(gold)

    heartbeat_every = max(1, int(progress_every))
    t0 = time.time()
    last_log_t = t0
    for idx, row in enumerate(shared_points, start=1):
        if idx <= resume_points_done:
            continue
        row_texts = [str(x) for x in row.get("texts", [])]
        row_gold = [bool(x) for x in row.get("gold_mask", [])]
        row_aids = [str(x) for x in row.get("aids", [])]
        row_kinds = [str(x) for x in row.get("kinds", [])]
        row_families = [str(x) for x in row.get("families", [])]
        group_id = str(row.get("group_id", ""))

        k = min(len(row_texts), len(row_gold), len(row_aids))
        if k <= 0:
            continue
        enc = tokenizer(
            row_texts[:k],
            truncation=True,
            padding=False,
            max_length=MAX_LEN,
            return_attention_mask=True,
        )
        enc_full = tokenizer(
            row_texts[:k],
            truncation=False,
            padding=False,
            return_attention_mask=False,
            verbose=False,
        )
        input_ids = [list(seq) for seq in enc.get("input_ids", [])[:k]]
        attention_mask = [list(seq) for seq in enc.get("attention_mask", [])[:k]]
        original_lens = [int(len(seq)) for seq in enc_full.get("input_ids", [])[:k]]
        k_tok = min(len(input_ids), len(attention_mask), k)
        if k_tok <= 0:
            continue
        clipped_gold_mask = list(row_gold[:k_tok])
        clipped_aids = list(row_aids[:k_tok])
        _append_row(
            input_ids=input_ids[:k_tok],
            attention_mask=attention_mask[:k_tok],
            gold_mask=clipped_gold_mask,
            aids=clipped_aids,
            kinds=[str(row_kinds[j]) if j < len(row_kinds) else "" for j in range(k_tok)],
            families=[str(row_families[j]) if j < len(row_families) else "" for j in range(k_tok)],
            input_lens=[int(len(input_ids[j])) for j in range(k_tok)],
            truncated=[
                bool(j < len(original_lens) and int(original_lens[j]) > int(len(input_ids[j])))
                for j in range(k_tok)
            ],
            group_id=group_id,
            gold=gold_aids_json_from_mask(clipped_aids, clipped_gold_mask),
        )

        now = time.time()
        if should_emit_dataset_progress(
            idx=idx,
            total=total_points,
            first_idx=resume_points_done + 1,
            last_log_t=last_log_t,
            heartbeat_every=heartbeat_every,
            now=now,
        ):
            elapsed = max(1e-6, now - t0)
            built_points = max(1, idx - resume_points_done)
            built_rows = max(0, rows_now - rows_at_resume)
            pt_per_s = built_points / elapsed
            row_per_s = built_rows / elapsed
            est_rows = int(rows_now / idx * total_points) if idx > 0 else rows_now
            rss = current_rss_gb()
            log_info(
                f"[SFT][{split_name}] grouped-point progress points={idx}/{total_points} "
                f"({idx/total_points:.1%}) rows={rows_now} est_rows={est_rows} "
                f"points/s={pt_per_s:.2f} rows/s={row_per_s:.2f} rss={rss:.2f}GB"
            )
            _persist_resume(points_done=idx, completed=False)
            last_log_t = now

    if fout is not None:
        fout.flush()
        fout.close()

    _persist_resume(points_done=total_points, completed=True)

    if stream_to_jsonl and stream_path is not None:
        if materialize_dataset:
            log_info(f"[SFT][{split_name}] loading grouped-point jsonl dataset from {stream_path}")
            dataset = Dataset.from_json(stream_path)
            rows_ready = int(len(dataset))
            log_info(f"[SFT][{split_name}] grouped point dataset ready rows={rows_ready}")
            if stream_is_temp:
                try:
                    os.remove(stream_path)
                except Exception:
                    pass
            return dataset, rows_ready

        rows_ready = int(rows_now)
        log_info(
            f"[SFT][{split_name}] grouped-point stream completed rows={rows_ready}; "
            "skip Dataset.from_json materialization."
        )
        if stream_is_temp:
            try:
                os.remove(stream_path)
            except Exception:
                pass
        return None, rows_ready

    if materialize_dataset:
        dataset = Dataset.from_dict(
            {
                "input_ids": input_ids_col,
                "attention_mask": attention_mask_col,
                "gold_mask": gold_mask_col,
                "aids": aids_col,
                "kinds": kinds_col,
                "families": families_col,
                "input_lens": input_lens_col,
                "truncated": truncated_col,
                "group_id": group_ids,
                "gold_aids": gold_aids,
            }
        )
        return dataset, int(len(dataset))

    return None, int(rows_now)


def ensure_shared_point_dataset_cache(
    provider: Provider,
    engine: RolloutEngine,
    training_bytes: bytes,
    dev_bytes: bytes,
    test_bytes: bytes,
    dataset: str,
    max_examples: int = 0,
) -> Dict[str, Any]:
    cache_key, cache_payload = build_shared_point_dataset_cache_key(
        dataset=dataset,
        provider_name=provider.name,
        training_bytes=training_bytes,
        dev_bytes=dev_bytes,
        test_bytes=test_bytes,
        max_examples=max_examples,
    )
    cache_dir = shared_point_dataset_cache_dir(cache_key)
    cache_meta_path = os.path.join(cache_dir, "meta.json")
    cache_train_path = shared_point_dataset_cache_split_path(cache_dir, "train")
    cache_dev_path = shared_point_dataset_cache_split_path(cache_dir, "dev")
    cache_test_path = shared_point_dataset_cache_split_path(cache_dir, "test")
    cache_train_resume_path = shared_point_dataset_resume_state_path(cache_dir, "train")
    cache_dev_resume_path = shared_point_dataset_resume_state_path(cache_dir, "dev")
    cache_test_resume_path = shared_point_dataset_resume_state_path(cache_dir, "test")

    os.makedirs(cache_dir, exist_ok=True)
    log_info(f"[SHARED-CACHE] key={cache_key} dir={cache_dir}")

    cache_hit = False
    tr_rows = 0
    dv_rows = 0
    te_rows = 0
    examples_meta: Dict[str, int] = {"train": 0, "dev": 0, "test": 0}
    if (
        os.path.exists(cache_meta_path)
        and os.path.exists(cache_train_path)
        and os.path.exists(cache_dev_path)
        and os.path.exists(cache_test_path)
    ):
        try:
            hit = validate_shared_point_dataset_cache_hit(
                meta_path=cache_meta_path,
                cache_key=cache_key,
                cache_payload=cache_payload,
                train_path=cache_train_path,
                dev_path=cache_dev_path,
                test_path=cache_test_path,
                context="[SHARED-CACHE]",
            )
            rows_meta = dict(hit.get("rows", {}) or {})
            tr_rows = int(rows_meta.get("train", 0))
            dv_rows = int(rows_meta.get("dev", 0))
            te_rows = int(rows_meta.get("test", 0))
            examples_meta = dict(hit.get("examples", {}) or {})
            cache_hit = True
            log_info(f"[SHARED-CACHE] hit rows train/dev/test={tr_rows}/{dv_rows}/{te_rows}")
        except Exception as exc:
            cache_hit = False
            log_info(f"[warn] [SHARED-CACHE] invalid existing cache: {type(exc).__name__}: {exc}; rebuild.")

    if not cache_hit:
        tr_ex, dv_ex, te_ex = provider.parse_examples(training_bytes, dev_bytes, test_bytes)
        tr_ex, dv_ex, te_ex = maybe_limit_splits(tr_ex, dv_ex, te_ex, max_examples)
        examples_meta = {"train": len(tr_ex), "dev": len(dv_ex), "test": len(te_ex)}

        _, tr_rows = build_shared_point_dataset(
            tr_ex,
            engine,
            split_name="train",
            jsonl_out_path=cache_train_path,
            resume_state_path=cache_train_resume_path,
            resume_id=f"{cache_key}:train",
            materialize_dataset=False,
        )
        gc.collect()
        _, dv_rows = build_shared_point_dataset(
            dv_ex,
            engine,
            split_name="dev",
            jsonl_out_path=cache_dev_path,
            resume_state_path=cache_dev_resume_path,
            resume_id=f"{cache_key}:dev",
            materialize_dataset=False,
        )
        gc.collect()
        _, te_rows = build_shared_point_dataset(
            te_ex,
            engine,
            split_name="test",
            jsonl_out_path=cache_test_path,
            resume_state_path=cache_test_resume_path,
            resume_id=f"{cache_key}:test",
            materialize_dataset=False,
        )
        gc.collect()

        zero_gold_rows = ensure_no_zero_gold_rows(
            {"train": cache_train_path, "dev": cache_dev_path, "test": cache_test_path},
            context="SHARED-CACHE",
        )
        actual_rows = {
            "train": scan_grouped_cache_jsonl(cache_train_path, row_kind="shared", context="[SHARED-CACHE]"),
            "dev": scan_grouped_cache_jsonl(cache_dev_path, row_kind="shared", context="[SHARED-CACHE]"),
            "test": scan_grouped_cache_jsonl(cache_test_path, row_kind="shared", context="[SHARED-CACHE]"),
        }
        expected_rows = {"train": int(tr_rows), "dev": int(dv_rows), "test": int(te_rows)}
        if actual_rows != expected_rows:
            raise RuntimeError(f"[SHARED-CACHE] built row-count mismatch: returned={expected_rows} actual={actual_rows}")
        if min(actual_rows.values()) <= 0:
            raise RuntimeError(f"[SHARED-CACHE] built cache has empty split rows: {actual_rows}")
        meta = {
            "created_at": datetime.now().isoformat(),
            "cache_key": cache_key,
            "payload": cache_payload,
            "examples": examples_meta,
            "rows": actual_rows,
            "zero_gold_rows": zero_gold_rows,
            "paths": {"train": cache_train_path, "dev": cache_dev_path, "test": cache_test_path},
        }
        _write_json_file(cache_meta_path, meta)
        log_info("[SHARED-CACHE] saved meta.")
        tr_rows = int(actual_rows["train"])
        dv_rows = int(actual_rows["dev"])
        te_rows = int(actual_rows["test"])

    return {
        "cache_key": cache_key,
        "cache_dir": cache_dir,
        "cache_hit": bool(cache_hit),
        "examples": examples_meta,
        "rows": {"train": tr_rows, "dev": dv_rows, "test": te_rows},
        "zero_gold_rows": ensure_no_zero_gold_rows(
            {"train": cache_train_path, "dev": cache_dev_path, "test": cache_test_path},
            context="SHARED-CACHE",
        ),
        "paths": {"train": cache_train_path, "dev": cache_dev_path, "test": cache_test_path},
    }


# ================================================================
# Collate
# ================================================================
def collate_scorer(tokenizer: AutoTokenizer):
    def f(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        texts = [x["text"] for x in batch]
        labels = torch.tensor([float(x["label"]) for x in batch], dtype=torch.float32)
        enc = tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=MAX_LEN,
            return_tensors="pt",
        )
        enc["labels"] = labels
        # keep metadata for grouping if needed
        enc["group_id"] = [x.get("group_id", "") for x in batch]
        enc["aid"] = [x.get("aid", "") for x in batch]
        enc["gold_aids"] = [x.get("gold_aids", "[]") for x in batch]
        return enc

    return f


def collate_pretokenized_scorer(tokenizer: AutoTokenizer):
    def f(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        enc = tokenizer.pad(
            {
                "input_ids": [list(x["input_ids"]) for x in batch],
                "attention_mask": [list(x["attention_mask"]) for x in batch],
            },
            padding=True,
            return_tensors="pt",
        )
        enc["labels"] = torch.tensor([float(x["label"]) for x in batch], dtype=torch.float32)
        enc["group_id"] = [x.get("group_id", "") for x in batch]
        enc["aid"] = [x.get("aid", "") for x in batch]
        enc["gold_aids"] = [x.get("gold_aids", "[]") for x in batch]
        return enc

    return f


def collate_grouped_scorer_points(tokenizer: AutoTokenizer):
    pad_id = int(tokenizer.pad_token_id or 0)

    def f(items: List[Dict[str, Any]]) -> Dict[str, Any]:
        B = len(items)
        Kmax = max((len(x.get("input_ids", [])) for x in items), default=1)
        Tmax = max(
            (
                max((len(seq) for seq in x.get("input_ids", [])), default=0)
                for x in items
            ),
            default=1,
        )
        Tmax = max(1, int(Tmax))

        input_ids = torch.full((B * Kmax, Tmax), fill_value=pad_id, dtype=torch.long)
        attention_mask = torch.zeros((B * Kmax, Tmax), dtype=torch.long)
        mask = torch.zeros((B, Kmax), dtype=torch.bool)
        gold_mask = torch.zeros((B, Kmax), dtype=torch.bool)
        aids: List[List[str]] = []
        kinds: List[List[str]] = []
        families: List[List[str]] = []
        group_ids: List[str] = []
        gold_aids: List[str] = []

        flat_idx = 0
        for i, row in enumerate(items):
            row_ids = list(row.get("input_ids", []) or [])
            row_attn = list(row.get("attention_mask", []) or [])
            row_gold = [bool(x) for x in row.get("gold_mask", [])]
            row_aids = [str(x) for x in row.get("aids", [])]
            row_kinds = [str(x) for x in row.get("kinds", [])]
            row_families = [str(x) for x in row.get("families", [])]
            k = min(len(row_ids), len(row_attn), len(row_gold), len(row_aids))
            row_aids_out: List[str] = []
            row_kinds_out: List[str] = []
            row_families_out: List[str] = []
            for j in range(Kmax):
                if j < k:
                    seq = list(row_ids[j])
                    att = list(row_attn[j])
                    L = min(len(seq), len(att))
                    if L > 0:
                        input_ids[flat_idx, :L] = torch.tensor(seq[:L], dtype=torch.long)
                        attention_mask[flat_idx, :L] = torch.tensor(att[:L], dtype=torch.long)
                    mask[i, j] = True
                    gold_mask[i, j] = bool(row_gold[j])
                    row_aids_out.append(str(row_aids[j]))
                    row_kinds_out.append(str(row_kinds[j]) if j < len(row_kinds) else "")
                    row_families_out.append(str(row_families[j]) if j < len(row_families) else "")
                else:
                    row_aids_out.append("PAD")
                    row_kinds_out.append("")
                    row_families_out.append("")
                flat_idx += 1
            aids.append(row_aids_out)
            kinds.append(row_kinds_out)
            families.append(row_families_out)
            group_ids.append(str(row.get("group_id", "")))
            gold_aids.append(str(row.get("gold_aids", "[]")))

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "mask": mask,
            "gold_mask": gold_mask,
            "aids": aids,
            "kinds": kinds,
            "families": families,
            "group_id": group_ids,
            "gold_aids": gold_aids,
        }

    return f


def grouped_point_shape(row: Dict[str, Any]) -> Tuple[int, int, int]:
    seqs = list(row.get("input_ids", []) or [])
    k = int(len(seqs))
    tmax = int(max((len(seq) for seq in seqs), default=0))
    total_tokens = int(sum(len(seq) for seq in seqs))
    return k, tmax, total_tokens


def estimate_grouped_truncation_rate(dataset: Dataset, sample_rows: int = 2048) -> float:
    try:
        n = min(int(len(dataset)), max(0, int(sample_rows)))
    except Exception:
        return 0.0
    if n <= 0:
        return 0.0
    total = 0
    truncated = 0
    for idx in range(n):
        try:
            flags = list((dataset[idx] or {}).get("truncated", []) or [])
        except Exception:
            flags = []
        for flag in flags:
            total += 1
            truncated += 1 if bool(flag) else 0
    return float(truncated / max(1, total))


class GroupedPointBatchSampler(Sampler[List[int]]):
    def __init__(
        self,
        dataset: Dataset,
        batch_size: int,
        *,
        shuffle: bool,
        bucket_mult: int = SFT_BUCKET_MULT,
        seed: int = 0,
        drop_last: bool = False,
    ) -> None:
        self.dataset = dataset
        self.batch_size = max(1, int(batch_size))
        self.shuffle = bool(shuffle)
        self.bucket_mult = max(1, int(bucket_mult))
        self.seed = int(seed)
        self.drop_last = bool(drop_last)
        self.epoch = 0
        self._indices = list(range(len(dataset)))
        self._shapes = [grouped_point_shape(dataset[idx]) for idx in self._indices]

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        if self.drop_last:
            return len(self._indices) // self.batch_size
        return (len(self._indices) + self.batch_size - 1) // self.batch_size

    def describe(self) -> Dict[str, float]:
        if not self._shapes:
            return {
                "points": 0.0,
                "actions_mean": 0.0,
                "max_seq_len_mean": 0.0,
                "tokens_mean": 0.0,
            }
        actions = [float(x[0]) for x in self._shapes]
        tmaxes = [float(x[1]) for x in self._shapes]
        totals = [float(x[2]) for x in self._shapes]
        return {
            "points": float(len(self._shapes)),
            "actions_mean": float(sum(actions) / max(1.0, float(len(actions)))),
            "max_seq_len_mean": float(sum(tmaxes) / max(1.0, float(len(tmaxes)))),
            "tokens_mean": float(sum(totals) / max(1.0, float(len(totals)))),
        }

    def __iter__(self) -> Iterator[List[int]]:
        if not self._indices:
            return iter([])

        rng = random.Random(self.seed + self.epoch)
        indices = list(self._indices)
        if self.shuffle:
            rng.shuffle(indices)

        bucket_size = max(self.batch_size, self.batch_size * self.bucket_mult)
        batches: List[List[int]] = []
        for start in range(0, len(indices), bucket_size):
            chunk = indices[start : start + bucket_size]
            chunk.sort(key=lambda idx: self._shapes[idx])
            for b_start in range(0, len(chunk), self.batch_size):
                batch = chunk[b_start : b_start + self.batch_size]
                if len(batch) < self.batch_size and self.drop_last:
                    continue
                batches.append(batch)

        if self.shuffle:
            rng.shuffle(batches)
        return iter(batches)


def pretokenize_scorer_dataset(
    dataset: Dataset,
    tokenizer: AutoTokenizer,
    split_name: str,
) -> Dataset:
    if len(dataset) == 0:
        return dataset

    tokenize_batch_size = max(1, int(os.environ.get("SFT_TOKENIZE_BATCH_SIZE", "512")))
    remove_columns = ["text"] if "text" in set(dataset.column_names) else []

    def _tokenize(batch: Dict[str, List[Any]]) -> Dict[str, Any]:
        enc = tokenizer(
            [str(x) for x in batch["text"]],
            truncation=True,
            padding=False,
            max_length=MAX_LEN,
        )
        enc["input_len"] = [len(ids) for ids in enc["input_ids"]]
        return enc

    log_info(
        f"[SFT] pretokenizing split={split_name} rows={len(dataset)} "
        f"batch_size={tokenize_batch_size} max_len={MAX_LEN}"
    )
    tokenized = dataset.map(
        _tokenize,
        batched=True,
        batch_size=tokenize_batch_size,
        remove_columns=remove_columns,
        desc=f"[SFT] tokenize {split_name}",
    )
    return tokenized


def compute_grouped_sft_loss(
    scores_flat: torch.Tensor,
    mask: torch.Tensor,
    gold_mask: torch.Tensor,
) -> Dict[str, Any]:
    B, Kmax = mask.shape
    scores = scores_flat.view(B, Kmax)
    mask = mask.to(device=scores.device, dtype=torch.bool)
    gold_mask = gold_mask.to(device=scores.device, dtype=torch.bool) & mask

    neg_inf = torch.finfo(scores.dtype).min
    scores_masked = torch.where(mask, scores, neg_inf)
    valid_gold = gold_mask.any(dim=-1)
    if not bool(valid_gold.any().item()):
        raise RuntimeError("Grouped SFT batch has no gold actions; cannot compute point-level loss.")

    gold_scores = torch.where(gold_mask, scores, neg_inf)
    log_gold = torch.logsumexp(gold_scores, dim=-1)
    log_all = torch.logsumexp(scores_masked, dim=-1)
    loss_per_point = -(log_gold - log_all)
    loss = loss_per_point[valid_gold].mean()

    probs = torch.softmax(scores_masked, dim=-1)
    gold_mass = (probs * gold_mask.float()).sum(dim=-1)
    pred_idx = torch.argmax(scores_masked, dim=-1)
    pred_is_gold = gold_mask.gather(1, pred_idx.unsqueeze(1)).squeeze(1)

    return {
        "loss": loss,
        "scores": scores,
        "scores_masked": scores_masked,
        "loss_per_point": loss_per_point,
        "gold_mass": gold_mass,
        "valid_gold": valid_gold,
        "pred_is_gold": pred_is_gold,
    }


def build_sft_probe_batch(
    tokenized_ds: Dataset,
    batch_size: int,
    tokenizer: AutoTokenizer,
) -> Dict[str, Any]:
    if len(tokenized_ds) <= 0:
        raise ValueError("Cannot autotune SFT micro-batch on an empty dataset.")

    probe_rows = max(batch_size, int(os.environ.get("SFT_MICRO_BATCH_PROBE_ROWS", "512")))
    probe_rows = min(len(tokenized_ds), probe_rows)

    ranked: List[Tuple[int, Dict[str, Any]]] = []
    for idx in range(probe_rows):
        row = dict(tokenized_ds[idx])
        seqs = list(row.get("input_ids", []) or [])
        total_tokens = int(sum(len(seq) for seq in seqs))
        ranked.append((total_tokens, row))
    ranked.sort(key=lambda x: x[0], reverse=True)

    picked = [row for _, row in ranked[:batch_size]]
    if not picked:
        picked = [dict(tokenized_ds[0])]
    while len(picked) < batch_size:
        picked.append(dict(picked[len(picked) % len(picked)]))

    return collate_grouped_scorer_points(tokenizer)(picked)


def autotune_qwen_fallback_micro_batch(
    *,
    model: nn.Module,
    tokenizer: AutoTokenizer,
    tokenized_ds: Dataset,
    requested_batch: int,
    fallback_micro_batch: int,
) -> int:
    if requested_batch <= 1:
        return int(requested_batch)
    if not torch.cuda.is_available():
        return int(requested_batch)
    if not env_flag("QWEN35_AUTOTUNE_MICRO_BATCH", default=True):
        return int(min(requested_batch, fallback_micro_batch))

    lower_bound = max(1, int(fallback_micro_batch))
    candidate = max(lower_bound, int(requested_batch))
    previous_mode = bool(model.training)

    log_info(
        f"[SFT] qwen torch-fallback micro-batch autotune requested={requested_batch} "
        f"floor={lower_bound}"
    )

    while candidate >= lower_bound:
        probe = None
        out = None
        loss = None
        try:
            probe = build_sft_probe_batch(tokenized_ds, candidate, tokenizer)
            model.train()
            out = model(
                input_ids=probe["input_ids"],
                attention_mask=probe["attention_mask"],
            )
            grouped = compute_grouped_sft_loss(out["score"], probe["mask"], probe["gold_mask"])
            loss = grouped["loss"]
            loss.backward()
            model.zero_grad(set_to_none=True)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
            gc.collect()
            log_info(f"[SFT] qwen torch-fallback micro-batch autotune selected={candidate}")
            if not previous_mode:
                model.eval()
            return int(candidate)
        except RuntimeError as exc:
            model.zero_grad(set_to_none=True)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()
            if not is_cuda_oom_error(exc):
                if not previous_mode:
                    model.eval()
                raise
            log_info(
                f"[warn] [SFT] qwen torch-fallback probe OOM at micro_batch={candidate}: "
                f"{type(exc).__name__}: {exc}"
            )
            if candidate == lower_bound:
                break
            next_candidate = max(lower_bound, candidate // 2)
            if next_candidate == candidate:
                next_candidate = candidate - 1
            candidate = max(lower_bound, next_candidate)
        finally:
            del loss
            del out
            del probe

    if not previous_mode:
        model.eval()
    log_info(f"[SFT] qwen torch-fallback autotune exhausted; using floor={lower_bound}")
    return int(lower_bound)


# ================================================================
# Model: Qwen Action Scorer (score(s,a))
# ================================================================
class QwenActionScorer(nn.Module):
    """
    Backbone + pooling -> scalar score for a candidate action given state.
    Used as:
      scores = [score(s,a1), score(s,a2), ...]
      π(a|s) = softmax(scores)
    """

    def __init__(self):
        super().__init__()
        base = load_text_backbone_for_scoring()
        try:
            base.config.use_cache = False
        except Exception:
            pass

        use_gc = env_flag("ENABLE_GRADIENT_CHECKPOINTING", default=True)
        try:
            if use_gc:
                base.gradient_checkpointing_enable()
            else:
                base.gradient_checkpointing_disable()
        except Exception:
            pass

        try:
            base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=use_gc)
        except Exception:
            pass

        hidden = resolve_model_hidden_size(base)
        self.base_model = base

        # scalar scorer
        self.scorer = nn.Linear(hidden * 2, 1)
        base_param = next(self.base_model.parameters())
        self.scorer = self.scorer.to(device=base_param.device, dtype=torch.float32)

        self.config = base.config

    def forward(self, input_ids, attention_mask, labels=None, **kwargs):
        device = next(self.parameters()).device
        input_ids = input_ids.to(device=device, dtype=torch.long, non_blocking=True)
        attention_mask = attention_mask.to(device=device, dtype=torch.long, non_blocking=True)

        if device.type == "cuda":
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                out = self.base_model(input_ids=input_ids, attention_mask=attention_mask, **kwargs)
                hidden = out.last_hidden_state  # (B, T, H)

                cls = hidden[:, 0, :]
                mask = attention_mask.unsqueeze(-1)
                masked = hidden * mask
                lengths = mask.sum(dim=1).clamp(min=1)
                mean = masked.sum(dim=1) / lengths
        else:
            out = self.base_model(input_ids=input_ids, attention_mask=attention_mask, **kwargs)
            hidden = out.last_hidden_state  # (B, T, H)

            cls = hidden[:, 0, :]
            mask = attention_mask.unsqueeze(-1)
            masked = hidden * mask
            lengths = mask.sum(dim=1).clamp(min=1)
            mean = masked.sum(dim=1) / lengths

        pooled = torch.cat([cls, mean], dim=-1)
        pooled = pooled.to(dtype=self.scorer.weight.dtype)
        score = self.scorer(pooled).squeeze(-1)  # (B,)

        loss = None
        if labels is not None:
            # BCEWithLogitsLoss for binary label {0,1}
            # You can set pos_weight for imbalance; for PP it's usually ok.
            labels = labels.to(device=device, dtype=torch.float32, non_blocking=True)
            loss_fn = nn.BCEWithLogitsLoss()
            loss = loss_fn(score.float(), labels)

        return {"loss": loss, "score": score}


# ================================================================
# Evaluation at decision-level (group by state)
# ================================================================
@torch.no_grad()
def eval_decision_accuracy(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    progress_desc: str = "",
    prediction_rows_out: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, float]:
    """
    Decision-level evaluation for multi-action / multi-positive settings.
    - top1_accuracy: predicted best action is inside gold set
    - macro_*: one-vs-rest macro precision/recall/F1 across action labels
    - baseline metrics: random expected top1 and first-action top1
    - kind_*: same metrics after collapsing actions to semantic action kind
    """
    model.eval()

    group_scores: Dict[str, List[Tuple[str, float, Set[str], str, int, str]]] = {}
    # group_id -> [(aid, score, gold_set, kind, position, family), ...]

    batch_iter, batch_bar = wrap_with_progress(
        loader,
        desc=progress_desc,
        total=len(loader) if hasattr(loader, "__len__") else None,
        leave=False,
    )
    try:
        for batch in batch_iter:
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            out = model(input_ids=input_ids, attention_mask=attention_mask)

            if "mask" in batch and "gold_mask" in batch and "aids" in batch:
                mask = batch["mask"].to(device, non_blocking=True)
                gold_mask = batch["gold_mask"].to(device, non_blocking=True)
                B, Kmax = mask.shape
                scores = out["score"].detach().float().view(B, Kmax).cpu()
                gids = list(batch.get("group_id", []))
                golds = list(batch.get("gold_aids", []))
                batch_aids = list(batch.get("aids", []))
                batch_kinds = list(batch.get("kinds", []))
                batch_families = list(batch.get("families", []))

                for i in range(B):
                    gid = str(gids[i]) if i < len(gids) else f"group_{len(group_scores)}"
                    valid_k = int(mask[i].sum().item())
                    row_aids = [str(x) for x in list(batch_aids[i])[:valid_k]] if i < len(batch_aids) else []
                    row_kinds = [str(x) for x in list(batch_kinds[i])[:valid_k]] if i < len(batch_kinds) else []
                    row_families = (
                        [str(x) for x in list(batch_families[i])[:valid_k]]
                        if i < len(batch_families)
                        else []
                    )
                    try:
                        gold_set = set(json.loads(golds[i])) if i < len(golds) else set()
                    except Exception:
                        gold_set = set()
                    if not gold_set:
                        gold_set = {row_aids[j] for j in range(valid_k) if bool(gold_mask[i, j].item())}
                    for j in range(valid_k):
                        kind = str(row_kinds[j]) if j < len(row_kinds) else ""
                        family = str(row_families[j]) if j < len(row_families) else ""
                        group_scores.setdefault(gid, []).append(
                            (row_aids[j], float(scores[i, j].item()), gold_set, kind, j, family)
                        )
                continue

            scores = out["score"].detach().float().cpu().tolist()

            gids = batch["group_id"]
            aids = batch["aid"]
            golds = batch["gold_aids"]
            kinds = batch.get("kind", [""] * len(gids))
            families = batch.get("family", [""] * len(gids))

            for pos, (gid, aid, gold, sc, kind, family) in enumerate(zip(gids, aids, golds, scores, kinds, families)):
                try:
                    gold_set = set(json.loads(gold))
                except Exception:
                    gold_set = set()
                group_scores.setdefault(gid, []).append((aid, float(sc), gold_set, str(kind), pos, str(family)))
    finally:
        if batch_bar is not None:
            batch_bar.close()

    if not group_scores:
        return empty_decision_metrics()

    decision_rows: List[Tuple[str, Set[str]]] = []
    kind_rows: List[Tuple[str, Set[str]]] = []
    family_rows: List[Tuple[str, Set[str]]] = []
    top1_hits: List[float] = []
    kind_top1_hits: List[float] = []
    family_top1_hits: List[float] = []
    first_action_hits: List[float] = []
    first_action_kind_hits: List[float] = []
    first_action_family_hits: List[float] = []
    random_top1_expected: List[float] = []
    num_candidates: List[float] = []
    gold_sizes: List[float] = []
    family_hit_values: Dict[str, List[float]] = {}

    for group_id, items in group_scores.items():
        gold_sets = [set(item[2]) for item in items if set(item[2])]
        if not gold_sets:
            raise RuntimeError(f"[EVAL] group_id={group_id!r} has no gold action set.")
        gold_set = gold_sets[0]
        if any(gs != gold_set for gs in gold_sets[1:]):
            raise RuntimeError(f"[EVAL] group_id={group_id!r} has inconsistent gold action sets.")
        items_in_order = sorted(items, key=lambda x: x[4])
        best = max(items, key=lambda x: x[1])
        pred = best[0]
        pred_kind = str(best[3] or "")
        pred_family = str(best[5] or "")
        first_pred = str(items_in_order[0][0])
        first_kind = str(items_in_order[0][3] or "")
        first_family = str(items_in_order[0][5] or "")
        gold_kind_set = {str(kind) for aid, _, _, kind, _, _ in items if aid in gold_set and str(kind)}
        gold_family_set = {str(family) for aid, _, _, _, _, family in items if aid in gold_set and str(family)}
        decision_rows.append((pred, gold_set))
        top1_hits.append(1.0 if pred in gold_set else 0.0)
        first_action_hits.append(1.0 if first_pred in gold_set else 0.0)
        random_top1_expected.append(float(len(gold_set)) / max(1.0, float(len(items))))
        num_candidates.append(float(len(items)))
        gold_sizes.append(float(len(gold_set)))
        if pred_kind and gold_kind_set:
            kind_rows.append((pred_kind, gold_kind_set))
            kind_top1_hits.append(1.0 if pred_kind in gold_kind_set else 0.0)
        if first_kind and gold_kind_set:
            first_action_kind_hits.append(1.0 if first_kind in gold_kind_set else 0.0)
        if pred_family and gold_family_set:
            family_rows.append((pred_family, gold_family_set))
            fam_hit = 1.0 if pred_family in gold_family_set else 0.0
            family_top1_hits.append(fam_hit)
            for fam in gold_family_set:
                family_hit_values.setdefault(fam, []).append(fam_hit)
        if first_family and gold_family_set:
            first_action_family_hits.append(1.0 if first_family in gold_family_set else 0.0)
        if prediction_rows_out is not None:
            items_by_score = sorted(items, key=lambda x: x[1], reverse=True)
            best_score = float(items_by_score[0][1]) if items_by_score else 0.0
            second_score = float(items_by_score[1][1]) if len(items_by_score) > 1 else best_score
            score_margin = float(best_score - second_score)
            prediction_rows_out.append(
                {
                    "group_id": str(group_id),
                    "pred_aid": str(pred),
                    "pred_kind": str(pred_kind),
                    "pred_family": str(pred_family),
                    "first_aid": str(first_pred),
                    "first_kind": str(first_kind),
                    "first_family": str(first_family),
                    "gold_aids": sorted([str(x) for x in gold_set]),
                    "gold_kinds": sorted([str(x) for x in gold_kind_set]),
                    "gold_families": sorted([str(x) for x in gold_family_set]),
                    "top1_hit": bool(pred in gold_set),
                    "first_hit": bool(first_pred in gold_set),
                    "kind_top1_hit": bool(pred_kind in gold_kind_set) if gold_kind_set else None,
                    "family_top1_hit": bool(pred_family in gold_family_set) if gold_family_set else None,
                    "num_candidates": int(len(items)),
                    "gold_size": int(len(gold_set)),
                    "random_top1_expected": float(len(gold_set)) / max(1.0, float(len(items))),
                    "best_score": best_score,
                    "second_score": second_score,
                    "score_margin": score_margin,
                }
            )

    macro_pr, macro_re, macro_f1 = macro_multilabel_scores(decision_rows)
    kind_macro_pr, kind_macro_re, kind_macro_f1 = macro_multilabel_scores(kind_rows)
    family_macro_pr, family_macro_re, family_macro_f1 = macro_multilabel_scores(family_rows)
    top1 = float(np.mean(top1_hits))
    family_metrics = {
        f"family_top1_{re.sub(r'[^a-zA-Z0-9_]+', '_', fam).strip('_') or 'unknown'}": float(np.mean(vals))
        for fam, vals in sorted(family_hit_values.items())
        if vals
    }

    # Keep legacy keys for compatibility with existing logging code.
    metrics = {
        "top1_accuracy": top1,
        "macro_precision": float(macro_pr),
        "macro_recall": float(macro_re),
        "macro_f1": float(macro_f1),
        "random_top1_expected": float(np.mean(random_top1_expected)) if random_top1_expected else 0.0,
        "first_action_top1_accuracy": float(np.mean(first_action_hits)) if first_action_hits else 0.0,
        "num_candidates_mean": float(np.mean(num_candidates)) if num_candidates else 0.0,
        "gold_size_mean": float(np.mean(gold_sizes)) if gold_sizes else 0.0,
        "kind_top1_accuracy": float(np.mean(kind_top1_hits)) if kind_top1_hits else 0.0,
        "kind_macro_precision": float(kind_macro_pr),
        "kind_macro_recall": float(kind_macro_re),
        "kind_macro_f1": float(kind_macro_f1),
        "first_action_kind_top1_accuracy": (
            float(np.mean(first_action_kind_hits)) if first_action_kind_hits else 0.0
        ),
        "family_top1_accuracy": float(np.mean(family_top1_hits)) if family_top1_hits else 0.0,
        "family_macro_precision": float(family_macro_pr),
        "family_macro_recall": float(family_macro_re),
        "family_macro_f1": float(family_macro_f1),
        "first_action_family_top1_accuracy": (
            float(np.mean(first_action_family_hits)) if first_action_family_hits else 0.0
        ),
        "accuracy": top1,
        "precision": float(macro_pr),
        "recall": float(macro_re),
        "f1": float(macro_f1),
    }
    metrics.update(family_metrics)
    return metrics


@torch.no_grad()
def _score_actions_for_state(
    model: nn.Module,
    tokenizer: AutoTokenizer,
    encoder: PromptEncoder,
    state: State,
    actions: List[Action],
    device: torch.device,
    chunk_size: int = INFER_SCORE_CHUNK_SIZE,
) -> List[float]:
    if not actions:
        return []
    scores_out: List[float] = []
    micro = max(1, int(chunk_size))
    for start in range(0, len(actions), micro):
        chunk = actions[start : start + micro]
        texts = [encoder.encode(state, a) for a in chunk]
        enc = tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=MAX_LEN,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].to(device, non_blocking=True)
        attention_mask = enc["attention_mask"].to(device, non_blocking=True)
        out = model(input_ids=input_ids, attention_mask=attention_mask)
        scores = out["score"].detach().float().cpu().tolist()
        scores_out.extend([float(s) for s in scores])
    return scores_out


def _trajectory_decode_step_budget(engine: RolloutEngine, ex: Any) -> int:
    """
    Trajectory decode defaults to "effectively unbounded" search and relies on
    monotonic state progress plus state deduplication to stop.

    `TRAJ_DECODE_MAX_STEPS` remains available as an explicit override; when it
    is set, we still make sure it comfortably exceeds the oracle trace length.
    """
    if int(TRAJ_DECODE_MAX_STEPS) <= 0:
        return 0

    init_state: Optional[State] = None
    unit_budget = 8
    try:
        init_state = engine.provider.init_state(ex)
        unit_budget = max(8, int(len(init_state.pending_semantic_units) + 2))
    except Exception:
        init_state = None

    oracle_budget = 0
    if init_state is not None and hasattr(engine.provider, "build_oracle_trace"):
        try:
            oracle_budget = int(len(engine.provider.build_oracle_trace(ex, init_state)))
        except Exception:
            oracle_budget = 0

    base_budget = max(
        int(MAX_DECISION_STEPS_PER_EX),
        int(unit_budget),
        int(oracle_budget + TRAJ_DECODE_ORACLE_MARGIN),
    )
    return max(int(TRAJ_DECODE_MAX_STEPS), int(base_budget))


def build_gold_final_state_for_equivalence(engine: RolloutEngine, ex: Any) -> Optional[State]:
    """
    Replay the provider's gold policy to a final state for structural DRS eval.
    """
    try:
        state = engine.apply_candidate_cap(engine.provider.init_state(ex), mode="infer")
        oracle_trace = []
        if hasattr(engine.provider, "build_oracle_trace"):
            try:
                oracle_trace = list(engine.provider.build_oracle_trace(ex, state))
            except Exception:
                oracle_trace = []
        max_steps = max(32, len(oracle_trace) + TRAJ_DECODE_ORACLE_MARGIN)
        for step_idx in range(max_steps):
            if engine._is_decode_complete_state(state):
                return state
            legal_pairs = engine.legal_transitions(state)
            legal_actions = [a for a, _ in legal_pairs]
            if not legal_actions:
                return state if engine._is_decode_complete_state(state) else None
            gold_ids = set(engine.provider.gold_action_ids(ex, state, legal_actions, oracle_step=step_idx))
            nxt = next((candidate_state for action, candidate_state in legal_pairs if action.aid in gold_ids), None)
            if nxt is None:
                return None
            state = engine.apply_candidate_cap(nxt, mode="infer")
        return state if engine._is_decode_complete_state(state) else None
    except Exception:
        return None


@torch.no_grad()
def eval_trajectory_metrics(
    model: nn.Module,
    tokenizer: AutoTokenizer,
    examples: List[Any],
    engine: RolloutEngine,
    device: torch.device,
    beam_size: int = TRAJ_BEAM_SIZE,
    max_examples: int = TRAJ_EVAL_MAX_EXAMPLES,
    use_backtracking: bool = BacktrackCFG.enabled,
    progress_desc: str = "",
) -> Dict[str, float]:
    model.eval()
    subset = examples[:max_examples] if max_examples > 0 else examples
    if not subset:
        return empty_trajectory_metrics()

    traj_hits: List[float] = []
    sem_hits: List[float] = []
    well_rates: List[float] = []
    lengths: List[float] = []
    legal_rates: List[float] = []
    bt_total: List[float] = []
    bt_forward: List[float] = []
    bt_lambda: List[float] = []
    drs_precisions: List[float] = []
    drs_recalls: List[float] = []
    drs_f1s: List[float] = []
    gold_replay_success: List[float] = []
    gold_replay_failure_ids: List[str] = []
    decode_complete_rates: List[float] = []
    decode_emergency_caps: List[float] = []
    pruned_revisits: List[float] = []

    ex_iter, ex_bar = wrap_with_progress(
        subset,
        desc=progress_desc,
        total=len(subset),
        leave=False,
    )
    try:
        for ex in ex_iter:
            max_steps = _trajectory_decode_step_budget(engine, ex)
            if use_backtracking:
                decode = engine.decode_with_backtracking(
                    ex,
                    score_fn=lambda s, a: _score_actions_for_state(model, tokenizer, engine.encoder, s, a, device),
                    max_steps=max_steps,
                )
            else:
                decode = engine.decode_with_beam(
                    ex,
                    score_fn=lambda s, a: _score_actions_for_state(model, tokenizer, engine.encoder, s, a, device),
                    beam_size=beam_size,
                    max_steps=max_steps,
                )
            final_state = decode["state"]
            trace = decode["trace"]
            search_stats = dict(decode.get("search_stats") or {})
            decode_complete_rates.append(1.0 if bool(decode.get("complete", False)) else 0.0)
            decode_emergency_caps.append(1.0 if bool(search_stats.get("steps_emergency_capped", False)) else 0.0)
            pruned_revisits.append(float(search_stats.get("pruned_revisits", 0.0)))
            hit = 0.0

            if hasattr(engine.provider, "is_well_formed"):
                well_formed = 1.0 if engine.provider.is_well_formed(final_state) else 0.0
            else:
                well_formed = 1.0 if final_state.done else 0.0

            # Verify that the chosen trajectory is legal under verifier transitions.
            replay = engine.apply_candidate_cap(engine.provider.init_state(ex), mode="infer")
            legal_ok = 1.0
            oracle_step_hits: List[float] = []
            for step_idx, action in enumerate(trace):
                legal_pairs = engine.legal_transitions(replay)
                legal_actions = [a for a, _ in legal_pairs]
                if legal_actions:
                    gold_ids = engine.provider.gold_action_ids(ex, replay, legal_actions, oracle_step=step_idx)
                    oracle_step_hits.append(1.0 if action.aid in set(gold_ids) else 0.0)
                nxt = engine.provider.verify_and_apply(replay, action)
                if nxt is None:
                    legal_ok = 0.0
                    break
                replay = nxt
            replay_complete = bool(replay.done)
            if legal_ok == 1.0 and hasattr(engine.provider, "is_well_formed"):
                try:
                    replay_complete = bool(engine.provider.is_well_formed(replay))
                except Exception:
                    replay_complete = bool(replay.done)
            if legal_ok == 1.0 and not replay_complete:
                legal_ok = 0.0
            if legal_ok == 1.0 and replay_complete and oracle_step_hits:
                hit = float(min(oracle_step_hits))
            else:
                hit = 0.0

            semantic_hit = 0.0
            sig_scores = {"precision": 0.0, "recall": 0.0, "f1": 0.0}
            gold_final = build_gold_final_state_for_equivalence(engine, ex)
            if gold_final is not None:
                gold_replay_success.append(1.0)
                pred_sig = canonical_drs_signature(final_state.partial_drs)
                gold_sig = canonical_drs_signature(gold_final.partial_drs)
                semantic_hit = 1.0 if pred_sig == gold_sig else 0.0
                sig_scores = drs_signature_f1(pred_sig, gold_sig)
            else:
                gold_replay_success.append(0.0)
                if len(gold_replay_failure_ids) < 20:
                    gold_replay_failure_ids.append(str(getattr(ex, "sid", "")))

            traj_hits.append(hit)
            sem_hits.append(semantic_hit)
            drs_precisions.append(float(sig_scores.get("precision", 0.0)))
            drs_recalls.append(float(sig_scores.get("recall", 0.0)))
            drs_f1s.append(float(sig_scores.get("f1", 0.0)))
            well_rates.append(well_formed)
            lengths.append(float(len(trace)))
            legal_rates.append(legal_ok)
            bt_total.append(float(search_stats.get("backtracks_total", 0.0)))
            bt_forward.append(float(search_stats.get("backtracks_forward", 0.0)))
            bt_lambda.append(float(search_stats.get("backtracks_lambda", 0.0)))
    finally:
        if ex_bar is not None:
            ex_bar.close()

    gold_replay_failure_count = int(sum(1 for x in gold_replay_success if x <= 0.0))
    if TRAJ_REQUIRE_GOLD_REPLAY and gold_replay_failure_count > 0:
        raise RuntimeError(
            "[EVAL] gold trajectory replay failed for "
            f"{gold_replay_failure_count} sampled examples; first ids={gold_replay_failure_ids}. "
            "Set TRAJ_REQUIRE_GOLD_REPLAY=0 only for diagnostic runs."
        )

    return {
        "trajectory_accuracy": float(np.mean(traj_hits)),
        "semantic_equivalence_accuracy": float(np.mean(sem_hits)),
        "semantic_signature_precision": float(np.mean(drs_precisions)),
        "semantic_signature_recall": float(np.mean(drs_recalls)),
        "semantic_signature_f1": float(np.mean(drs_f1s)),
        "well_formedness_rate": float(np.mean(well_rates)),
        "avg_trajectory_length": float(np.mean(lengths)),
        "legality_pass_rate": float(np.mean(legal_rates)),
        "avg_backtracks": float(np.mean(bt_total)),
        "avg_backtracks_forward": float(np.mean(bt_forward)),
        "avg_backtracks_lambda": float(np.mean(bt_lambda)),
        "evaluated_examples": float(len(subset)),
        "gold_replay_success_rate": float(np.mean(gold_replay_success)) if gold_replay_success else 0.0,
        "gold_replay_failures": float(gold_replay_failure_count),
        "decode_complete_rate": float(np.mean(decode_complete_rates)) if decode_complete_rates else 0.0,
        "decode_emergency_cap_rate": float(np.mean(decode_emergency_caps)) if decode_emergency_caps else 0.0,
        "avg_pruned_revisits": float(np.mean(pruned_revisits)) if pruned_revisits else 0.0,
    }


# ================================================================
# Paths
# ================================================================
def _resolve_project_dir() -> Path:
    p = Path(__file__).resolve()
    for _ in range(8):
        if (p / "datalake").exists() or (p / ".git").exists():
            return p
        if p.parent == p:
            break
        p = p.parent
    return Path(__file__).resolve().parent


def resolve_pmb_paths() -> Tuple[Path, Path, Path]:
    """
    Reads PMB-converted semantic preference JSONL files.

    Preferred local output (from data_preprocessing/prepare_pmb_semantic_preferences.py):
      <project_root>/artifacts/pmb_semantic_preference/train.jsonl
      <project_root>/artifacts/pmb_semantic_preference/dev.jsonl
      <project_root>/artifacts/pmb_semantic_preference/test.jsonl
    """
    env_train = os.environ.get("PMB_TRAIN_PATH")
    env_dev = os.environ.get("PMB_DEV_PATH")
    env_test = os.environ.get("PMB_TEST_PATH")
    if env_train and env_dev and env_test:
        return Path(env_train), Path(env_dev), Path(env_test)

    project_dir = _resolve_project_dir()
    d = project_dir / "artifacts" / "pmb_semantic_preference"
    return d / "train.jsonl", d / "dev.jsonl", d / "test.jsonl"


def resolve_data_paths(dataset: str) -> Tuple[Path, Path, Path]:
    key = (dataset or DATASET_PMB).strip().lower()
    if key != DATASET_PMB:
        raise ValueError(f"dataset must be one of {sorted(SUPPORTED_DATASETS)}; got {dataset!r}")
    train, dev, test = resolve_pmb_paths()
    missing = [str(p) for p in (train, dev, test) if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "PMB data files not found. Run:\n"
            "python3 data_preprocessing/prepare_pmb_semantic_preferences.py\n"
            f"Missing: {missing}"
        )
    return train, dev, test


def format_short_sha(value: Any, width: int = 12) -> str:
    text = str(value or "").strip()
    if not text:
        return "-"
    return text[: max(4, int(width))]


def format_shared_cache_summary(record: Dict[str, Any]) -> str:
    payload = dict(record.get("payload", {}) or {})
    rows = dict(record.get("rows", {}) or {})
    examples = dict(record.get("examples", {}) or {})
    return (
        f"key={record.get('cache_key', '')} "
        f"dataset={payload.get('dataset', '?')} "
        f"max_examples={payload.get('max_examples', '?')} "
        f"sha(train/dev/test)={format_short_sha(payload.get('train_sha256'))}/"
        f"{format_short_sha(payload.get('dev_sha256'))}/"
        f"{format_short_sha(payload.get('test_sha256'))} "
        f"examples(train/dev/test)={examples.get('train', 0)}/{examples.get('dev', 0)}/{examples.get('test', 0)} "
        f"rows(train/dev/test)={rows.get('train', 0)}/{rows.get('dev', 0)}/{rows.get('test', 0)}"
    )


def maybe_resolve_shared_cache_key_from_local_data(
    dataset: str,
    max_examples: int = 0,
    require_existing: bool = False,
) -> Optional[str]:
    """
    Best-effort local key resolver to avoid accidentally selecting the wrong
    shared cache when multiple caches exist for the same dataset name.
    """
    try:
        train_path, dev_path, test_path = resolve_data_paths(dataset)
    except Exception as exc:
        log_info(
            "[warn] [main] cannot auto-resolve shared cache key from local data paths: "
            f"{type(exc).__name__}: {exc}"
        )
        return None

    try:
        provider = build_provider_for_dataset(dataset)
        train_sha = file_sha256_hex(train_path)
        dev_sha = file_sha256_hex(dev_path)
        test_sha = file_sha256_hex(test_path)
        key, _ = build_shared_point_dataset_cache_key_from_hashes(
            dataset=dataset,
            provider_name=provider.name,
            train_sha256=train_sha,
            dev_sha256=dev_sha,
            test_sha256=test_sha,
            max_examples=max_examples,
        )
        if require_existing:
            try:
                load_shared_point_cache_record(str(key))
            except Exception as exc:
                log_info(
                    "[warn] [main] local data resolves to shared cache key "
                    f"{key}, but complete artifacts are not available: {type(exc).__name__}: {exc}"
                )
                return None
        return str(key)
    except Exception as exc:
        log_info(
            "[warn] [main] failed to auto-compute shared cache key from local files: "
            f"{type(exc).__name__}: {exc}"
        )
        return None


def ensure_local_data_matches_shared_cache(
    *,
    dataset: str,
    max_examples: int,
    shared_cache: Dict[str, Any],
    context: str,
) -> None:
    if not env_flag("CHECK_CACHE_LOCAL_DATA_MATCH", default=True):
        return
    selected_key = str(shared_cache.get("cache_key", "")).strip()
    expected_key = maybe_resolve_shared_cache_key_from_local_data(
        dataset=dataset,
        max_examples=max_examples,
        require_existing=False,
    )
    if not expected_key:
        raise RuntimeError(
            f"[{context}] cannot verify local PMB files against selected shared cache. "
            "Set CHECK_CACHE_LOCAL_DATA_MATCH=0 only for cache-only debugging."
        )
    if selected_key != expected_key:
        raise ValueError(
            f"[{context}] local PMB files do not match selected shared cache: "
            f"local_expected_key={expected_key} selected_key={selected_key}. "
            "Use the matching PMB_* paths or pass the matching --shared-cache-key."
        )


def maybe_read_eval_split_bytes(dataset: str) -> Tuple[bytes, bytes]:
    try:
        _, dev_path, test_path = resolve_data_paths(dataset)
        with open(dev_path, "rb") as fdv, open(test_path, "rb") as fte:
            return fdv.read(), fte.read()
    except Exception as exc:
        log_info(
            f"[warn] failed to read local dev/test bytes for trajectory eval: "
            f"{type(exc).__name__}: {exc}. Continue without raw eval bytes."
        )
        return b"", b""


def maybe_load_eval_examples_from_paths(
    provider: Provider,
    dataset: str,
    max_examples: int = 0,
    dev_bytes: bytes = b"",
    test_bytes: bytes = b"",
) -> Tuple[List[Any], List[Any]]:
    """
    Best-effort loader for dev/test raw examples.
    Training can proceed without raw eval bytes by falling back to empty splits
    (trajectory metrics become zero in that case).
    """
    try:
        if dev_bytes or test_bytes:
            if not dev_bytes or not test_bytes:
                raise ValueError("both dev_bytes and test_bytes are required when passing raw eval splits")
            _, dv_ex, te_ex = provider.parse_examples(b"", dev_bytes, test_bytes)
        else:
            _, dev_path, test_path = resolve_data_paths(dataset)
            with open(dev_path, "rb") as fdv, open(test_path, "rb") as fte:
                _, dv_ex, te_ex = provider.parse_examples(b"", fdv.read(), fte.read())
    except Exception as exc:
        if env_flag("REQUIRE_RAW_EVAL_EXAMPLES", default=True):
            raise RuntimeError(
                "Failed to load raw dev/test examples required for trajectory evaluation. "
                "Set REQUIRE_RAW_EVAL_EXAMPLES=0 only for cache-only debugging."
            ) from exc
        log_info(
            f"[warn] failed to load raw dev/test examples for trajectory eval: "
            f"{type(exc).__name__}: {exc}. Continue with cache-only metrics "
            "(training cache selection/data are unaffected)."
        )
        return [], []

    if env_flag("REQUIRE_RAW_EVAL_EXAMPLES", default=True) and (not dv_ex or not te_ex):
        raise RuntimeError(
            "Raw dev/test examples for trajectory evaluation are empty. "
            "Check PMB_DEV_PATH/PMB_TEST_PATH or set REQUIRE_RAW_EVAL_EXAMPLES=0 only for cache-only debugging."
        )

    if max_examples > 0:
        eval_limit = max(64, max_examples // 4)
        dv_ex = dv_ex[:eval_limit]
        te_ex = te_ex[:eval_limit]
    return list(dv_ex), list(te_ex)


def debug_pipeline_examples(training_bytes: bytes, limit: int = 5, dataset: str = DATASET_PMB) -> None:
    provider = build_provider_for_dataset(dataset)
    tr_ex, _, _ = provider.parse_examples(training_bytes, b"", b"")
    for ex in tr_ex[:limit]:
        state = provider.init_state(ex)
        diag = state.data.get("search_space_diagnostics", {})
        gold_label = str(getattr(ex, "metadata", {}).get("semantic_relation", "n/a"))
        print("=" * 72)
        print(
            f"sid={getattr(ex, 'sid', '?')} gold={gold_label} source={diag.get('source','unknown')} "
            f"fallback={diag.get('used_fallback','?')} analyses={diag.get('num_analyses','?')} "
            f"candidates={diag.get('num_candidates','?')}"
        )
        search_notes = diag.get("notes", {}).get("search_space", {})
        if search_notes:
            print(
                f"  search_space: ace_enabled={search_notes.get('ace_enabled')} "
                f"has_pydelphin={search_notes.get('has_pydelphin')} "
                f"ace_bin={bool(search_notes.get('ace_bin'))} "
                f"erg_dat={bool(search_notes.get('erg_dat'))}"
            )
            if search_notes.get("pydelphin_error"):
                print(f"  pydelphin_error={search_notes.get('pydelphin_error')}")
        step = 0
        while not state.done and step < 8:
            actions = provider.enumerate_actions(state)
            legal_pairs: List[Tuple[Action, State]] = []
            for a in actions:
                ns = provider.verify_and_apply(state, a)
                if ns is not None:
                    legal_pairs.append((a, ns))
            legal = [a for a, _ in legal_pairs]
            gold = provider.gold_action_ids(ex, state, legal, oracle_step=step)
            print(
                f"  step={state.step} focus={state.data.get('decision_focus')} "
                f"skeleton={state.data.get('partial_semantic_skeleton')}"
            )
            for a in legal:
                print(
                    f"    - {a.aid} kind={a.kind} head={a.payload.get('attach_head')} "
                    f"token={action_token_for_action(a)} "
                    f"typed={a.typed_signature or a.payload.get('typed_signature')} "
                    f"support={a.payload.get('evidence', {}).get('support', 0)}"
                )
            print(f"    gold_action_ids={gold}")
            chosen = None
            for a, ns in legal_pairs:
                if a.aid in gold:
                    chosen = ns
                    break
            if chosen is None:
                break
            state = chosen
            step += 1
        print(
            f"  final: done={state.done} attach_head={state.data.get('attach_head')} "
            f"history={state.history}"
        )


def _build_sft_dataset_cache_from_shared(
    shared_cache: Dict[str, Any],
    cache_key: str,
    cache_payload: Dict[str, Any],
) -> Dict[str, Any]:
    cache_dir = sft_dataset_cache_dir(cache_key)
    cache_meta_path = os.path.join(cache_dir, "meta.json")
    cache_train_path = sft_dataset_cache_split_path(cache_dir, "train")
    cache_dev_path = sft_dataset_cache_split_path(cache_dir, "dev")
    cache_test_path = sft_dataset_cache_split_path(cache_dir, "test")
    cache_train_resume_path = sft_dataset_resume_state_path(cache_dir, "train")
    cache_dev_resume_path = sft_dataset_resume_state_path(cache_dir, "dev")
    cache_test_resume_path = sft_dataset_resume_state_path(cache_dir, "test")

    os.makedirs(cache_dir, exist_ok=True)
    log_info(f"[SFT-CACHE] key={cache_key} dir={cache_dir}")

    cache_hit = False
    tr_rows = 0
    dv_rows = 0
    te_rows = 0
    if (
        os.path.exists(cache_meta_path)
        and os.path.exists(cache_train_path)
        and os.path.exists(cache_dev_path)
        and os.path.exists(cache_test_path)
    ):
        try:
            hit_rows = validate_sft_dataset_cache_hit(
                meta_path=cache_meta_path,
                cache_key=cache_key,
                cache_payload=cache_payload,
                shared_cache_key=str(shared_cache.get("cache_key", "")),
                train_path=cache_train_path,
                dev_path=cache_dev_path,
                test_path=cache_test_path,
                context="[SFT-CACHE]",
            )
            tr_rows = int(hit_rows["train"])
            dv_rows = int(hit_rows["dev"])
            te_rows = int(hit_rows["test"])
            cache_hit = True
            log_info(f"[SFT-CACHE] hit points train/dev/test={tr_rows}/{dv_rows}/{te_rows}")
        except Exception as exc:
            cache_hit = False
            log_info(f"[warn] [SFT-CACHE] invalid existing cache: {type(exc).__name__}: {exc}; rebuild.")

    if not cache_hit:
        log_info(f"[SFT-CACHE] loading tokenizer: {BASE_MODEL}")
        tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True, **hf_auth_kwargs())
        if tokenizer.pad_token is None and tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"
        add_action_tokens_to_tokenizer(tokenizer)

        shared_paths = dict(shared_cache.get("paths", {}) or {})
        shared_rows = dict(shared_cache.get("rows", {}) or {})
        shared_train_path = str(shared_paths.get("train", ""))
        shared_dev_path = str(shared_paths.get("dev", ""))
        shared_test_path = str(shared_paths.get("test", ""))
        if not (shared_train_path and shared_dev_path and shared_test_path):
            raise RuntimeError(
                f"[SFT-CACHE] shared cache paths are missing: {shared_paths}"
            )

        tr_shared_total = int(shared_rows.get("train", 0))
        dv_shared_total = int(shared_rows.get("dev", 0))
        te_shared_total = int(shared_rows.get("test", 0))
        tr_shared = JsonlDatasetView(shared_train_path, tr_shared_total)
        dv_shared = JsonlDatasetView(shared_dev_path, dv_shared_total)
        te_shared = JsonlDatasetView(shared_test_path, te_shared_total)
        if tr_shared_total <= 0:
            tr_shared_total = len(tr_shared)
        if dv_shared_total <= 0:
            dv_shared_total = len(dv_shared)
        if te_shared_total <= 0:
            te_shared_total = len(te_shared)
        log_info(
            f"[SFT-CACHE] shared points train/dev/test="
            f"{tr_shared_total}/{dv_shared_total}/{te_shared_total}"
        )

        _, tr_rows = build_sft_dataset_from_shared_points(
            tr_shared,
            tokenizer=tokenizer,
            split_name="train",
            jsonl_out_path=cache_train_path,
            resume_state_path=cache_train_resume_path,
            resume_id=f"{cache_key}:train",
            total_points_hint=tr_shared_total,
            materialize_dataset=False,
        )
        gc.collect()
        _, dv_rows = build_sft_dataset_from_shared_points(
            dv_shared,
            tokenizer=tokenizer,
            split_name="dev",
            jsonl_out_path=cache_dev_path,
            resume_state_path=cache_dev_resume_path,
            resume_id=f"{cache_key}:dev",
            total_points_hint=dv_shared_total,
            materialize_dataset=False,
        )
        gc.collect()
        _, te_rows = build_sft_dataset_from_shared_points(
            te_shared,
            tokenizer=tokenizer,
            split_name="test",
            jsonl_out_path=cache_test_path,
            resume_state_path=cache_test_resume_path,
            resume_id=f"{cache_key}:test",
            total_points_hint=te_shared_total,
            materialize_dataset=False,
        )
        gc.collect()
        actual_rows = {
            "train": scan_grouped_cache_jsonl(cache_train_path, row_kind="sft", context="[SFT-CACHE]"),
            "dev": scan_grouped_cache_jsonl(cache_dev_path, row_kind="sft", context="[SFT-CACHE]"),
            "test": scan_grouped_cache_jsonl(cache_test_path, row_kind="sft", context="[SFT-CACHE]"),
        }
        expected_rows = {"train": int(tr_rows), "dev": int(dv_rows), "test": int(te_rows)}
        if actual_rows != expected_rows:
            raise RuntimeError(f"[SFT-CACHE] built row-count mismatch: returned={expected_rows} actual={actual_rows}")
        if min(actual_rows.values()) <= 0:
            raise RuntimeError(f"[SFT-CACHE] built cache has empty split rows: {actual_rows}")
        meta = {
            "created_at": datetime.now().isoformat(),
            "cache_key": cache_key,
            "payload": cache_payload,
            "shared_cache_key": str(shared_cache.get("cache_key", "")),
            "examples": dict(shared_cache.get("examples", {}) or {}),
            "rows": actual_rows,
            "paths": {"train": cache_train_path, "dev": cache_dev_path, "test": cache_test_path},
        }
        _write_json_file(cache_meta_path, meta)
        log_info("[SFT-CACHE] saved meta.")
        tr_rows = int(actual_rows["train"])
        dv_rows = int(actual_rows["dev"])
        te_rows = int(actual_rows["test"])

    return {
        "cache_key": cache_key,
        "cache_dir": cache_dir,
        "cache_hit": bool(cache_hit),
        "shared_cache_key": str(shared_cache.get("cache_key", "")),
        "rows": {"train": tr_rows, "dev": dv_rows, "test": te_rows},
    }


def _build_grpo_dataset_cache_from_shared(
    shared_cache: Dict[str, Any],
    cache_key: str,
    cache_payload: Dict[str, Any],
) -> Dict[str, Any]:
    cache_dir = grpo_dataset_cache_dir(cache_key)
    cache_meta_path = os.path.join(cache_dir, "meta.json")
    cache_points_path = grpo_dataset_cache_points_path(cache_dir)
    cache_resume_path = grpo_dataset_resume_state_path(cache_dir)

    os.makedirs(cache_dir, exist_ok=True)
    log_info(f"[GRPO-CACHE] key={cache_key} dir={cache_dir}")

    cache_hit = False
    points_ready_from_resume = False
    points_rows = 0
    if os.path.exists(cache_meta_path) and os.path.exists(cache_points_path):
        try:
            hit_rows = validate_grpo_dataset_cache_hit(
                meta_path=cache_meta_path,
                cache_key=cache_key,
                cache_payload=cache_payload,
                shared_cache_key=str(shared_cache.get("cache_key", "")),
                points_path=cache_points_path,
                context="[GRPO-CACHE]",
            )
            points_rows = int(hit_rows["train_points"])
            cache_hit = True
            log_info(f"[GRPO-CACHE] hit train_points={points_rows}")
        except Exception as exc:
            cache_hit = False
            log_info(f"[warn] [GRPO-CACHE] invalid existing cache: {type(exc).__name__}: {exc}; rebuild.")

    if not cache_hit:
        log_info(f"[GRPO-CACHE] loading tokenizer: {BASE_MODEL}")
        tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True, **hf_auth_kwargs())
        if tokenizer.pad_token is None and tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"
        add_action_tokens_to_tokenizer(tokenizer)

        shared_paths = dict(shared_cache.get("paths", {}) or {})
        shared_rows = dict(shared_cache.get("rows", {}) or {})
        shared_train_path = str(shared_paths.get("train", ""))
        if not shared_train_path:
            raise RuntimeError(f"[GRPO-CACHE] shared train path is missing: {shared_paths}")
        total_points_hint = int(shared_rows.get("train", 0))
        shared_train_ds = JsonlDatasetView(shared_train_path, total_points_hint)
        total_points = len(shared_train_ds)
        log_info(
            f"[GRPO-CACHE] using shared train points stream from {shared_train_path} "
            f"(rows={total_points})"
        )
        if total_points <= 0:
            raise RuntimeError("[GRPO-CACHE] shared train points are empty.")

        resume_token = f"{cache_key}:train_points"
        resume_points_done = 0
        points_rows = 0
        open_mode = "w"

        resume_state: Dict[str, Any] = {}
        if os.path.exists(cache_resume_path):
            try:
                with open(cache_resume_path, "r", encoding="utf-8") as f:
                    resume_state = dict(json.load(f) or {})
            except Exception:
                resume_state = {}

        if (
            resume_state
            and str(resume_state.get("resume_id", "")) == resume_token
            and bool(resume_state.get("completed", False))
            and int(resume_state.get("points_done", resume_state.get("examples_done", 0))) >= total_points
            and os.path.exists(cache_points_path)
        ):
            try:
                points_rows = int(resume_state.get("rows", 0))
                if points_rows <= 0:
                    points_rows = scan_grouped_cache_jsonl(cache_points_path, row_kind="grpo", context="[GRPO-CACHE]")
                actual_rows = scan_grouped_cache_jsonl(cache_points_path, row_kind="grpo", context="[GRPO-CACHE]")
                if actual_rows != int(points_rows) or actual_rows <= 0:
                    raise ValueError(
                        f"completed resume row-count mismatch: resume={points_rows} actual={actual_rows}"
                    )
                points_ready_from_resume = True
                log_info(f"[GRPO-CACHE] completed resume recovered train_points={points_rows}")
            except Exception as exc:
                points_ready_from_resume = False
                log_info(
                    f"[warn] [GRPO-CACHE] completed resume load failed: {type(exc).__name__}: {exc}; rebuild."
                )

        if not cache_hit and not points_ready_from_resume:
            if (
                resume_state
                and str(resume_state.get("resume_id", "")) == resume_token
                and not bool(resume_state.get("completed", False))
                and os.path.exists(cache_points_path)
            ):
                saved_done = int(resume_state.get("points_done", resume_state.get("examples_done", 0)))
                saved_rows = int(resume_state.get("rows", 0))
                saved_bytes = int(resume_state.get("stream_bytes", -1))
                if saved_done > 0:
                    resume_points_done = min(saved_done, total_points)
                    points_rows = max(0, saved_rows)
                    try:
                        file_size = os.path.getsize(cache_points_path)
                        trunc_to = file_size if saved_bytes < 0 else max(0, min(saved_bytes, file_size))
                        with open(cache_points_path, "rb+") as fb:
                            fb.truncate(trunc_to)
                        open_mode = "a"
                        log_info(
                            f"[GRPO-CACHE] resuming from point={resume_points_done}/{total_points} "
                            f"rows={points_rows} bytes={trunc_to}"
                        )
                    except Exception as exc:
                        resume_points_done = 0
                        points_rows = 0
                        open_mode = "w"
                        log_info(
                            f"[warn] [GRPO-CACHE] resume failed: {type(exc).__name__}: {exc}; rebuild from scratch."
                        )

            fout = open(cache_points_path, open_mode, encoding="utf-8")

            def _persist_resume(points_done: int, completed: bool) -> None:
                try:
                    if not fout.closed:
                        fout.flush()
                    stream_bytes = os.path.getsize(cache_points_path) if os.path.exists(cache_points_path) else 0
                    payload = {
                        "updated_at": datetime.now().isoformat(),
                        "resume_id": resume_token,
                        "points_total": int(total_points),
                        "points_done": int(points_done),
                        "rows": int(points_rows),
                        "stream_bytes": int(stream_bytes),
                        "completed": bool(completed),
                    }
                    tmp_path = f"{cache_resume_path}.tmp"
                    with open(tmp_path, "w", encoding="utf-8") as f:
                        json.dump(payload, f, ensure_ascii=False, indent=2)
                    os.replace(tmp_path, cache_resume_path)
                except Exception as exc:
                    log_info(f"[warn] [GRPO-CACHE] failed to persist resume: {type(exc).__name__}: {exc}")

            t0 = time.time()
            heartbeat_every = max(1, int(DATASET_BUILD_PROGRESS_EVERY))
            last_log_t = t0
            for idx, row in enumerate(shared_train_ds, start=1):
                if idx <= resume_points_done:
                    continue
                texts = [str(x) for x in row.get("texts", [])]
                if not texts:
                    continue
                enc = tokenizer(
                    texts,
                    truncation=True,
                    padding=False,
                    max_length=MAX_LEN,
                    return_attention_mask=True,
                )
                enc_full = tokenizer(
                    texts,
                    truncation=False,
                    padding=False,
                    return_attention_mask=False,
                    verbose=False,
                )
                row_gold_mask = [bool(x) for x in row.get("gold_mask", [])]
                row_aids = [str(x) for x in row.get("aids", [])]
                row_families = [str(x) for x in row.get("families", [])]
                row_sem = [float(x) for x in row.get("semantic_pref", [])]
                row_backtrack = [float(x) for x in row.get("backtrack_cost", [])]
                k = min(
                    len(enc.get("input_ids", [])),
                    len(enc.get("attention_mask", [])),
                    len(row_gold_mask),
                    len(row_aids),
                    len(row_sem),
                    len(row_backtrack),
                )
                if k <= 0:
                    continue
                original_lens = [int(len(seq)) for seq in enc_full.get("input_ids", [])[:k]]
                clipped_gold_mask = list(row_gold_mask[:k])
                clipped_aids = list(row_aids[:k])
                if not clipped_gold_mask or int(sum(bool(x) for x in clipped_gold_mask)) <= 0:
                    raise ValueError(
                        "[GRPO-CACHE] zero-gold tokenized row "
                        f"group_id={str(row.get('group_id', ''))!r} "
                        f"gold_aids={str(row.get('gold_aids', '[]'))!r}; "
                        "tokenization/candidate alignment removed all gold candidates."
                    )

                fout.write(
                    json.dumps(
                        {
                            "input_ids": list(enc["input_ids"][:k]),
                            "attention_mask": list(enc["attention_mask"][:k]),
                            "gold_mask": clipped_gold_mask,
                            "aids": clipped_aids,
                            "families": [
                                str(row_families[j]) if j < len(row_families) else "" for j in range(k)
                            ],
                            "input_lens": [int(len(enc["input_ids"][j])) for j in range(k)],
                            "truncated": [
                                bool(j < len(original_lens) and int(original_lens[j]) > int(len(enc["input_ids"][j])))
                                for j in range(k)
                            ],
                            "semantic_pref": list(row_sem[:k]),
                            "backtrack_cost": list(row_backtrack[:k]),
                            "group_id": str(row.get("group_id", "")),
                            "gold_aids": gold_aids_json_from_mask(clipped_aids, clipped_gold_mask),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                points_rows += 1

                now = time.time()
                if should_emit_dataset_progress(
                    idx=idx,
                    total=total_points,
                    first_idx=resume_points_done + 1,
                    last_log_t=last_log_t,
                    heartbeat_every=heartbeat_every,
                    now=now,
                ):
                    elapsed = max(1e-6, now - t0)
                    built_points = max(1, idx - resume_points_done)
                    pt_per_s = built_points / elapsed
                    row_per_s = points_rows / max(1e-6, elapsed)
                    est_rows = int(points_rows / idx * total_points) if idx > 0 else points_rows
                    rss = current_rss_gb()
                    gid = str(row.get("group_id", ""))
                    log_info(
                        f"[GRPO-CACHE] progress point={idx}/{total_points} ({idx/total_points:.1%}) "
                        f"rows={points_rows} est_rows={est_rows} points/s={pt_per_s:.2f} "
                        f"rows/s={row_per_s:.2f} rss={rss:.2f}GB gid={gid}"
                    )
                    _persist_resume(points_done=idx, completed=False)
                    last_log_t = now

                if idx % (heartbeat_every * 4) == 0:
                    gc.collect()

            fout.flush()
            fout.close()
            _persist_resume(points_done=total_points, completed=True)

        if not cache_hit:
            points_rows = scan_grouped_cache_jsonl(cache_points_path, row_kind="grpo", context="[GRPO-CACHE]")
            if int(points_rows) <= 0:
                raise RuntimeError("[GRPO-CACHE] built cache has no train points.")
            meta = {
                "created_at": datetime.now().isoformat(),
                "cache_key": cache_key,
                "payload": cache_payload,
                "shared_cache_key": str(shared_cache.get("cache_key", "")),
                "examples": dict(shared_cache.get("examples", {}) or {}),
                "rows": {"train_points": int(points_rows)},
                "paths": {"train_points": cache_points_path},
            }
            _write_json_file(cache_meta_path, meta)
            log_info("[GRPO-CACHE] saved meta.")

    return {
        "cache_key": cache_key,
        "cache_dir": cache_dir,
        "cache_hit": bool(cache_hit),
        "shared_cache_key": str(shared_cache.get("cache_key", "")),
        "rows": {"train_points": int(points_rows)},
    }


# ================================================================
# SFT
# ================================================================
def prepare_shared_point_dataset_cache(
    training_bytes: bytes,
    dev_bytes: bytes,
    test_bytes: bytes,
    dataset: str = DATASET_PMB,
    max_examples: int = 0,
):
    """
    Build or verify ONLY shared-point cache on the local cache root.
    Later stages can consume shared cache directly.
    """
    require_training_deps()
    set_seed(SEED)

    provider = build_provider_for_dataset(dataset)
    encoder = PromptEncoder()
    engine = RolloutEngine(provider, encoder)
    return ensure_shared_point_dataset_cache(
        provider=provider,
        engine=engine,
        training_bytes=training_bytes,
        dev_bytes=dev_bytes,
        test_bytes=test_bytes,
        dataset=dataset,
        max_examples=max_examples,
    )


def prepare_sft_dataset_cache(
    training_bytes: bytes,
    dev_bytes: bytes,
    test_bytes: bytes,
    dataset: str = DATASET_PMB,
    max_examples: int = 0,
):
    """
    Build or verify SFT dataset cache locally without reserving GPU.
    This is intended to avoid burning expensive GPU time on long dataset expansion.
    """
    require_training_deps()
    set_seed(SEED)

    provider = build_provider_for_dataset(dataset)
    encoder = PromptEncoder()
    engine = RolloutEngine(provider, encoder)
    shared_cache = ensure_shared_point_dataset_cache(
        provider=provider,
        engine=engine,
        training_bytes=training_bytes,
        dev_bytes=dev_bytes,
        test_bytes=test_bytes,
        dataset=dataset,
        max_examples=max_examples,
    )

    cache_key, cache_payload = build_sft_dataset_cache_key(
        dataset=dataset,
        provider_name=provider.name,
        training_bytes=training_bytes,
        dev_bytes=dev_bytes,
        test_bytes=test_bytes,
        max_examples=max_examples,
    )
    cache_dir = sft_dataset_cache_dir(cache_key)
    cache_meta_path = os.path.join(cache_dir, "meta.json")
    cache_train_path = sft_dataset_cache_split_path(cache_dir, "train")
    cache_dev_path = sft_dataset_cache_split_path(cache_dir, "dev")
    cache_test_path = sft_dataset_cache_split_path(cache_dir, "test")
    cache_train_resume_path = sft_dataset_resume_state_path(cache_dir, "train")
    cache_dev_resume_path = sft_dataset_resume_state_path(cache_dir, "dev")
    cache_test_resume_path = sft_dataset_resume_state_path(cache_dir, "test")

    os.makedirs(cache_dir, exist_ok=True)
    log_info(f"[SFT-CACHE] key={cache_key} dir={cache_dir}")

    cache_hit = False
    tr_rows = 0
    dv_rows = 0
    te_rows = 0
    if (
        os.path.exists(cache_meta_path)
        and os.path.exists(cache_train_path)
        and os.path.exists(cache_dev_path)
        and os.path.exists(cache_test_path)
    ):
        try:
            hit_rows = validate_sft_dataset_cache_hit(
                meta_path=cache_meta_path,
                cache_key=cache_key,
                cache_payload=cache_payload,
                shared_cache_key=str(shared_cache.get("cache_key", "")),
                train_path=cache_train_path,
                dev_path=cache_dev_path,
                test_path=cache_test_path,
                context="[SFT-CACHE]",
            )
            tr_rows = int(hit_rows["train"])
            dv_rows = int(hit_rows["dev"])
            te_rows = int(hit_rows["test"])
            cache_hit = True
            log_info(f"[SFT-CACHE] hit points train/dev/test={tr_rows}/{dv_rows}/{te_rows}")
        except Exception as exc:
            cache_hit = False
            log_info(f"[warn] [SFT-CACHE] invalid existing cache: {type(exc).__name__}: {exc}; rebuild.")

    if not cache_hit:
        log_info(f"[SFT-CACHE] loading tokenizer: {BASE_MODEL}")
        tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True, **hf_auth_kwargs())
        if tokenizer.pad_token is None and tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"
        add_action_tokens_to_tokenizer(tokenizer)

        shared_paths = dict(shared_cache.get("paths", {}) or {})
        shared_rows = dict(shared_cache.get("rows", {}) or {})
        shared_train_path = str(shared_paths.get("train", ""))
        shared_dev_path = str(shared_paths.get("dev", ""))
        shared_test_path = str(shared_paths.get("test", ""))
        if not (shared_train_path and shared_dev_path and shared_test_path):
            raise RuntimeError(
                f"[SFT-CACHE] shared cache paths are missing: {shared_paths}"
            )

        tr_shared_total = int(shared_rows.get("train", 0))
        dv_shared_total = int(shared_rows.get("dev", 0))
        te_shared_total = int(shared_rows.get("test", 0))
        tr_shared = JsonlDatasetView(shared_train_path, tr_shared_total)
        dv_shared = JsonlDatasetView(shared_dev_path, dv_shared_total)
        te_shared = JsonlDatasetView(shared_test_path, te_shared_total)
        if tr_shared_total <= 0:
            tr_shared_total = len(tr_shared)
        if dv_shared_total <= 0:
            dv_shared_total = len(dv_shared)
        if te_shared_total <= 0:
            te_shared_total = len(te_shared)
        log_info(
            f"[SFT-CACHE] shared points train/dev/test="
            f"{tr_shared_total}/{dv_shared_total}/{te_shared_total}"
        )

        _, tr_rows = build_sft_dataset_from_shared_points(
            tr_shared,
            tokenizer=tokenizer,
            split_name="train",
            jsonl_out_path=cache_train_path,
            resume_state_path=cache_train_resume_path,
            resume_id=f"{cache_key}:train",
            total_points_hint=tr_shared_total,
            materialize_dataset=False,
        )
        gc.collect()
        _, dv_rows = build_sft_dataset_from_shared_points(
            dv_shared,
            tokenizer=tokenizer,
            split_name="dev",
            jsonl_out_path=cache_dev_path,
            resume_state_path=cache_dev_resume_path,
            resume_id=f"{cache_key}:dev",
            total_points_hint=dv_shared_total,
            materialize_dataset=False,
        )
        gc.collect()
        _, te_rows = build_sft_dataset_from_shared_points(
            te_shared,
            tokenizer=tokenizer,
            split_name="test",
            jsonl_out_path=cache_test_path,
            resume_state_path=cache_test_resume_path,
            resume_id=f"{cache_key}:test",
            total_points_hint=te_shared_total,
            materialize_dataset=False,
        )
        gc.collect()
        actual_rows = {
            "train": scan_grouped_cache_jsonl(cache_train_path, row_kind="sft", context="[SFT-CACHE]"),
            "dev": scan_grouped_cache_jsonl(cache_dev_path, row_kind="sft", context="[SFT-CACHE]"),
            "test": scan_grouped_cache_jsonl(cache_test_path, row_kind="sft", context="[SFT-CACHE]"),
        }
        expected_rows = {"train": int(tr_rows), "dev": int(dv_rows), "test": int(te_rows)}
        if actual_rows != expected_rows:
            raise RuntimeError(f"[SFT-CACHE] built row-count mismatch: returned={expected_rows} actual={actual_rows}")
        if min(actual_rows.values()) <= 0:
            raise RuntimeError(f"[SFT-CACHE] built cache has empty split rows: {actual_rows}")
        meta = {
            "created_at": datetime.now().isoformat(),
            "cache_key": cache_key,
            "payload": cache_payload,
            "shared_cache_key": str(shared_cache.get("cache_key", "")),
            "examples": dict(shared_cache.get("examples", {}) or {}),
            "rows": actual_rows,
            "paths": {"train": cache_train_path, "dev": cache_dev_path, "test": cache_test_path},
        }
        _write_json_file(cache_meta_path, meta)
        log_info("[SFT-CACHE] saved meta.")
        tr_rows = int(actual_rows["train"])
        dv_rows = int(actual_rows["dev"])
        te_rows = int(actual_rows["test"])

    return {
        "cache_key": cache_key,
        "cache_dir": cache_dir,
        "cache_hit": bool(cache_hit),
        "shared_cache_key": str(shared_cache.get("cache_key", "")),
        "rows": {"train": tr_rows, "dev": dv_rows, "test": te_rows},
    }


def prepare_grpo_dataset_cache(
    training_bytes: bytes,
    dev_bytes: bytes,
    test_bytes: bytes,
    dataset: str = DATASET_PMB,
    max_examples: int = 0,
):
    """
    Build GRPO training-point cache locally without reserving GPU.
    Cache rows are pre-tokenized state-action groups used directly by GRPO.
    """
    require_training_deps()
    set_seed(SEED)

    provider = build_provider_for_dataset(dataset)
    encoder = PromptEncoder()
    engine = RolloutEngine(provider, encoder)
    shared_cache = ensure_shared_point_dataset_cache(
        provider=provider,
        engine=engine,
        training_bytes=training_bytes,
        dev_bytes=dev_bytes,
        test_bytes=test_bytes,
        dataset=dataset,
        max_examples=max_examples,
    )

    cache_key, cache_payload = build_grpo_dataset_cache_key(
        dataset=dataset,
        provider_name=provider.name,
        training_bytes=training_bytes,
        dev_bytes=dev_bytes,
        test_bytes=test_bytes,
        max_examples=max_examples,
    )
    cache_dir = grpo_dataset_cache_dir(cache_key)
    cache_meta_path = os.path.join(cache_dir, "meta.json")
    cache_points_path = grpo_dataset_cache_points_path(cache_dir)
    cache_resume_path = grpo_dataset_resume_state_path(cache_dir)

    os.makedirs(cache_dir, exist_ok=True)
    log_info(f"[GRPO-CACHE] key={cache_key} dir={cache_dir}")

    cache_hit = False
    points_ready_from_resume = False
    points_rows = 0
    if os.path.exists(cache_meta_path) and os.path.exists(cache_points_path):
        try:
            hit_rows = validate_grpo_dataset_cache_hit(
                meta_path=cache_meta_path,
                cache_key=cache_key,
                cache_payload=cache_payload,
                shared_cache_key=str(shared_cache.get("cache_key", "")),
                points_path=cache_points_path,
                context="[GRPO-CACHE]",
            )
            points_rows = int(hit_rows["train_points"])
            cache_hit = True
            log_info(f"[GRPO-CACHE] hit train_points={points_rows}")
        except Exception as exc:
            cache_hit = False
            log_info(f"[warn] [GRPO-CACHE] invalid existing cache: {type(exc).__name__}: {exc}; rebuild.")

    if not cache_hit:
        log_info(f"[GRPO-CACHE] loading tokenizer: {BASE_MODEL}")
        tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True, **hf_auth_kwargs())
        if tokenizer.pad_token is None and tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"
        add_action_tokens_to_tokenizer(tokenizer)

        shared_paths = dict(shared_cache.get("paths", {}) or {})
        shared_rows = dict(shared_cache.get("rows", {}) or {})
        shared_train_path = str(shared_paths.get("train", ""))
        if not shared_train_path:
            raise RuntimeError(f"[GRPO-CACHE] shared train path is missing: {shared_paths}")
        total_points_hint = int(shared_rows.get("train", 0))
        shared_train_ds = JsonlDatasetView(shared_train_path, total_points_hint)
        total_points = len(shared_train_ds)
        log_info(
            f"[GRPO-CACHE] using shared train points stream from {shared_train_path} "
            f"(rows={total_points})"
        )
        if total_points <= 0:
            raise RuntimeError("[GRPO-CACHE] shared train points are empty.")

        resume_token = f"{cache_key}:train_points"
        resume_points_done = 0
        points_rows = 0
        open_mode = "w"

        resume_state: Dict[str, Any] = {}
        if os.path.exists(cache_resume_path):
            try:
                with open(cache_resume_path, "r", encoding="utf-8") as f:
                    resume_state = dict(json.load(f) or {})
            except Exception:
                resume_state = {}

        if (
            resume_state
            and str(resume_state.get("resume_id", "")) == resume_token
            and bool(resume_state.get("completed", False))
            and int(resume_state.get("points_done", resume_state.get("examples_done", 0))) >= total_points
            and os.path.exists(cache_points_path)
        ):
            try:
                points_rows = int(resume_state.get("rows", 0))
                if points_rows <= 0:
                    points_rows = scan_grouped_cache_jsonl(cache_points_path, row_kind="grpo", context="[GRPO-CACHE]")
                actual_rows = scan_grouped_cache_jsonl(cache_points_path, row_kind="grpo", context="[GRPO-CACHE]")
                if actual_rows != int(points_rows) or actual_rows <= 0:
                    raise ValueError(
                        f"completed resume row-count mismatch: resume={points_rows} actual={actual_rows}"
                    )
                points_ready_from_resume = True
                log_info(f"[GRPO-CACHE] completed resume recovered train_points={points_rows}")
            except Exception as exc:
                points_ready_from_resume = False
                log_info(
                    f"[warn] [GRPO-CACHE] completed resume load failed: {type(exc).__name__}: {exc}; rebuild."
                )

        if not cache_hit and not points_ready_from_resume:
            if (
                resume_state
                and str(resume_state.get("resume_id", "")) == resume_token
                and not bool(resume_state.get("completed", False))
                and os.path.exists(cache_points_path)
            ):
                saved_done = int(resume_state.get("points_done", resume_state.get("examples_done", 0)))
                saved_rows = int(resume_state.get("rows", 0))
                saved_bytes = int(resume_state.get("stream_bytes", -1))
                if saved_done > 0:
                    resume_points_done = min(saved_done, total_points)
                    points_rows = max(0, saved_rows)
                    try:
                        file_size = os.path.getsize(cache_points_path)
                        trunc_to = file_size if saved_bytes < 0 else max(0, min(saved_bytes, file_size))
                        with open(cache_points_path, "rb+") as fb:
                            fb.truncate(trunc_to)
                        open_mode = "a"
                        log_info(
                            f"[GRPO-CACHE] resuming from point={resume_points_done}/{total_points} "
                            f"rows={points_rows} bytes={trunc_to}"
                        )
                    except Exception as exc:
                        resume_points_done = 0
                        points_rows = 0
                        open_mode = "w"
                        log_info(
                            f"[warn] [GRPO-CACHE] resume failed: {type(exc).__name__}: {exc}; rebuild from scratch."
                        )

            fout = open(cache_points_path, open_mode, encoding="utf-8")

            def _persist_resume(points_done: int, completed: bool) -> None:
                try:
                    if not fout.closed:
                        fout.flush()
                    stream_bytes = os.path.getsize(cache_points_path) if os.path.exists(cache_points_path) else 0
                    payload = {
                        "updated_at": datetime.now().isoformat(),
                        "resume_id": resume_token,
                        "points_total": int(total_points),
                        "points_done": int(points_done),
                        "rows": int(points_rows),
                        "stream_bytes": int(stream_bytes),
                        "completed": bool(completed),
                    }
                    tmp_path = f"{cache_resume_path}.tmp"
                    with open(tmp_path, "w", encoding="utf-8") as f:
                        json.dump(payload, f, ensure_ascii=False, indent=2)
                    os.replace(tmp_path, cache_resume_path)
                except Exception as exc:
                    log_info(f"[warn] [GRPO-CACHE] failed to persist resume: {type(exc).__name__}: {exc}")

            t0 = time.time()
            heartbeat_every = max(1, int(DATASET_BUILD_PROGRESS_EVERY))
            last_log_t = t0
            for idx, row in enumerate(shared_train_ds, start=1):
                if idx <= resume_points_done:
                    continue
                texts = [str(x) for x in row.get("texts", [])]
                if not texts:
                    continue
                enc = tokenizer(
                    texts,
                    truncation=True,
                    padding=False,
                    max_length=MAX_LEN,
                    return_attention_mask=True,
                )
                enc_full = tokenizer(
                    texts,
                    truncation=False,
                    padding=False,
                    return_attention_mask=False,
                    verbose=False,
                )
                row_gold_mask = [bool(x) for x in row.get("gold_mask", [])]
                row_aids = [str(x) for x in row.get("aids", [])]
                row_families = [str(x) for x in row.get("families", [])]
                row_sem = [float(x) for x in row.get("semantic_pref", [])]
                row_backtrack = [float(x) for x in row.get("backtrack_cost", [])]
                k = min(
                    len(enc.get("input_ids", [])),
                    len(enc.get("attention_mask", [])),
                    len(row_gold_mask),
                    len(row_aids),
                    len(row_sem),
                    len(row_backtrack),
                )
                if k <= 0:
                    continue
                original_lens = [int(len(seq)) for seq in enc_full.get("input_ids", [])[:k]]
                clipped_gold_mask = list(row_gold_mask[:k])
                clipped_aids = list(row_aids[:k])
                if not clipped_gold_mask or int(sum(bool(x) for x in clipped_gold_mask)) <= 0:
                    raise ValueError(
                        "[GRPO-CACHE] zero-gold tokenized row "
                        f"group_id={str(row.get('group_id', ''))!r} "
                        f"gold_aids={str(row.get('gold_aids', '[]'))!r}; "
                        "tokenization/candidate alignment removed all gold candidates."
                    )

                fout.write(
                    json.dumps(
                        {
                            "input_ids": list(enc["input_ids"][:k]),
                            "attention_mask": list(enc["attention_mask"][:k]),
                            "gold_mask": clipped_gold_mask,
                            "aids": clipped_aids,
                            "families": [
                                str(row_families[j]) if j < len(row_families) else "" for j in range(k)
                            ],
                            "input_lens": [int(len(enc["input_ids"][j])) for j in range(k)],
                            "truncated": [
                                bool(j < len(original_lens) and int(original_lens[j]) > int(len(enc["input_ids"][j])))
                                for j in range(k)
                            ],
                            "semantic_pref": list(row_sem[:k]),
                            "backtrack_cost": list(row_backtrack[:k]),
                            "group_id": str(row.get("group_id", "")),
                            "gold_aids": gold_aids_json_from_mask(clipped_aids, clipped_gold_mask),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                points_rows += 1

                now = time.time()
                if should_emit_dataset_progress(
                    idx=idx,
                    total=total_points,
                    first_idx=resume_points_done + 1,
                    last_log_t=last_log_t,
                    heartbeat_every=heartbeat_every,
                    now=now,
                ):
                    elapsed = max(1e-6, now - t0)
                    built_points = max(1, idx - resume_points_done)
                    pt_per_s = built_points / elapsed
                    row_per_s = points_rows / max(1e-6, elapsed)
                    est_rows = int(points_rows / idx * total_points) if idx > 0 else points_rows
                    rss = current_rss_gb()
                    gid = str(row.get("group_id", ""))
                    log_info(
                        f"[GRPO-CACHE] progress point={idx}/{total_points} ({idx/total_points:.1%}) "
                        f"rows={points_rows} est_rows={est_rows} points/s={pt_per_s:.2f} "
                        f"rows/s={row_per_s:.2f} rss={rss:.2f}GB gid={gid}"
                    )
                    _persist_resume(points_done=idx, completed=False)
                    last_log_t = now

                if idx % (heartbeat_every * 4) == 0:
                    gc.collect()

            fout.flush()
            fout.close()
            _persist_resume(points_done=total_points, completed=True)

        if not cache_hit:
            points_rows = scan_grouped_cache_jsonl(cache_points_path, row_kind="grpo", context="[GRPO-CACHE]")
            if int(points_rows) <= 0:
                raise RuntimeError("[GRPO-CACHE] built cache has no train points.")
            meta = {
                "created_at": datetime.now().isoformat(),
                "cache_key": cache_key,
                "payload": cache_payload,
                "shared_cache_key": str(shared_cache.get("cache_key", "")),
                "examples": dict(shared_cache.get("examples", {}) or {}),
                "rows": {"train_points": int(points_rows)},
                "paths": {"train_points": cache_points_path},
            }
            _write_json_file(cache_meta_path, meta)
            log_info("[GRPO-CACHE] saved meta.")

    return {
        "cache_key": cache_key,
        "cache_dir": cache_dir,
        "cache_hit": bool(cache_hit),
        "shared_cache_key": str(shared_cache.get("cache_key", "")),
        "rows": {"train_points": int(points_rows)},
    }


def prepare_sft_dataset_cache_from_shared(
    shared_cache_key: str = "",
    dataset: str = DATASET_PMB,
):
    """
    Build SFT cache from an existing shared-point cache key.
    No local dataset re-read is required.
    """
    require_training_deps()
    set_seed(SEED)

    key = str(shared_cache_key or "").strip() or str(resolve_latest_shared_point_cache_key() or "")
    if not key:
        raise RuntimeError(
            "[SFT-CACHE] No shared cache key provided and no shared cache found. "
            "Run build_shared/build_cache first."
        )
    shared_cache = load_shared_point_cache_record(key)
    log_info(f"[SFT-CACHE] shared cache resolved: {format_shared_cache_summary(shared_cache)}")
    shared_payload = dict(shared_cache.get("payload", {}) or {})
    ensure_shared_cache_payload_compatible(shared_payload, shared_cache_key=key)
    shared_dataset = str(shared_payload.get("dataset", "")).strip().lower()
    want_dataset = str(dataset or "").strip().lower()
    if want_dataset and shared_dataset and want_dataset != shared_dataset:
        raise ValueError(
            f"[SFT-CACHE] shared cache dataset mismatch: key={key} "
            f"dataset={shared_dataset} expected={want_dataset}"
        )
    cache_key, cache_payload = build_sft_dataset_cache_key_from_shared_payload(shared_payload)
    return _build_sft_dataset_cache_from_shared(shared_cache, cache_key, cache_payload)


def prepare_grpo_dataset_cache_from_shared(
    shared_cache_key: str = "",
    dataset: str = DATASET_PMB,
):
    """
    Build GRPO cache from an existing shared-point cache key.
    No local dataset re-read is required.
    """
    require_training_deps()
    set_seed(SEED)

    key = str(shared_cache_key or "").strip() or str(resolve_latest_shared_point_cache_key() or "")
    if not key:
        raise RuntimeError(
            "[GRPO-CACHE] No shared cache key provided and no shared cache found. "
            "Run build_shared/build_cache first."
        )
    shared_cache = load_shared_point_cache_record(key)
    log_info(f"[GRPO-CACHE] shared cache resolved: {format_shared_cache_summary(shared_cache)}")
    shared_payload = dict(shared_cache.get("payload", {}) or {})
    ensure_shared_cache_payload_compatible(shared_payload, shared_cache_key=key)
    shared_dataset = str(shared_payload.get("dataset", "")).strip().lower()
    want_dataset = str(dataset or "").strip().lower()
    if want_dataset and shared_dataset and want_dataset != shared_dataset:
        raise ValueError(
            f"[GRPO-CACHE] shared cache dataset mismatch: key={key} "
            f"dataset={shared_dataset} expected={want_dataset}"
        )
    cache_key, cache_payload = build_grpo_dataset_cache_key_from_shared_payload(shared_payload)
    return _build_grpo_dataset_cache_from_shared(shared_cache, cache_key, cache_payload)


def verify_prebuilt_dataset_caches(
    dataset: str = DATASET_PMB,
    max_examples: int = 0,
    shared_cache_key: str = "",
    *,
    require_sft: bool = True,
    require_grpo: bool = True,
    check_local_data_match: bool = True,
    require_no_zero_gold: bool = False,
) -> Dict[str, Any]:
    """
    Validate that the current run can train from already-built caches.

    This is intentionally read-only. It is used by migration/start scripts to
    fail before a GPU job can accidentally fall back to an expensive cache
    rebuild path.
    """
    shared_cache = resolve_shared_point_cache_record_for_training(
        dataset=dataset,
        max_examples=max_examples,
        shared_cache_key=shared_cache_key,
    )
    shared_key = str(shared_cache.get("cache_key", ""))
    shared_payload = dict(shared_cache.get("payload", {}) or {})
    log_info(f"[CACHE-CHECK] shared cache: {format_shared_cache_summary(shared_cache)}")

    if check_local_data_match:
        expected_key = maybe_resolve_shared_cache_key_from_local_data(
            dataset=dataset,
            max_examples=max_examples,
        )
        if not expected_key:
            raise RuntimeError(
                "[CACHE-CHECK] cannot verify local PMB files against selected shared cache. "
                "Set CHECK_CACHE_LOCAL_DATA_MATCH=0 only for cache-only debugging."
            )
        if expected_key != shared_key:
            raise ValueError(
                "[CACHE-CHECK] local PMB files do not match the selected shared cache: "
                f"local_expected_key={expected_key} selected_key={shared_key}. "
                "Check PMB_* paths/PMB_SUBSET_ENV or pass the matching --shared-cache-key."
            )

    missing: List[str] = []
    result: Dict[str, Any] = {
        "shared_cache_key": shared_key,
        "shared_cache_dir": str(shared_cache.get("cache_dir", "")),
        "shared_rows": dict(shared_cache.get("rows", {}) or {}),
        "sft_cache_key": "",
        "grpo_cache_key": "",
    }

    if require_no_zero_gold:
        result["zero_gold_rows"] = ensure_no_zero_gold_rows(
            dict(shared_cache.get("paths", {}) or {}),
            context="CACHE-CHECK",
        )

    if require_sft:
        sft_key, sft_payload = build_sft_dataset_cache_key_from_shared_payload(shared_payload)
        sft_dir = sft_dataset_cache_dir(sft_key)
        sft_meta_path = os.path.join(sft_dir, "meta.json")
        sft_train_path = sft_dataset_cache_split_path(sft_dir, "train")
        sft_dev_path = sft_dataset_cache_split_path(sft_dir, "dev")
        sft_test_path = sft_dataset_cache_split_path(sft_dir, "test")
        sft_paths = [sft_meta_path, sft_train_path, sft_dev_path, sft_test_path]
        missing.extend([p for p in sft_paths if not os.path.exists(p)])
        if not missing:
            sft_rows = validate_sft_dataset_cache_hit(
                meta_path=sft_meta_path,
                cache_key=sft_key,
                cache_payload=sft_payload,
                shared_cache_key=shared_key,
                train_path=sft_train_path,
                dev_path=sft_dev_path,
                test_path=sft_test_path,
                context="[CACHE-CHECK] SFT cache",
            )
            result.update(
                {
                    "sft_cache_key": sft_key,
                    "sft_cache_dir": sft_dir,
                    "sft_rows": sft_rows,
                }
            )

    if require_grpo:
        grpo_key, grpo_payload = build_grpo_dataset_cache_key_from_shared_payload(shared_payload)
        grpo_dir = grpo_dataset_cache_dir(grpo_key)
        grpo_meta_path = os.path.join(grpo_dir, "meta.json")
        grpo_points_path = grpo_dataset_cache_points_path(grpo_dir)
        grpo_paths = [grpo_meta_path, grpo_points_path]
        missing.extend([p for p in grpo_paths if not os.path.exists(p)])
        if not missing:
            grpo_rows = validate_grpo_dataset_cache_hit(
                meta_path=grpo_meta_path,
                cache_key=grpo_key,
                cache_payload=grpo_payload,
                shared_cache_key=shared_key,
                points_path=grpo_points_path,
                context="[CACHE-CHECK] GRPO cache",
            )
            result.update(
                {
                    "grpo_cache_key": grpo_key,
                    "grpo_cache_dir": grpo_dir,
                    "grpo_rows": grpo_rows,
                }
            )

    if missing:
        raise FileNotFoundError(
            "[CACHE-CHECK] required prebuilt cache artifacts are missing:\n"
            + "\n".join(f"- {p}" for p in missing)
        )

    log_info(f"[CACHE-CHECK] ok: {result}")
    return result


def audit_prebuilt_dataset_caches(
    dataset: str = DATASET_PMB,
    max_examples: int = 0,
    shared_cache_key: str = "",
    out_path: str = "",
) -> Dict[str, Any]:
    """
    Produce a lightweight research-readiness audit from the shared cache.

    This is meant for paper-quality hygiene checks: split overlap, action-family
    coverage, candidate/gold-set sizes, and reward-shaping distributions.
    """
    shared_cache = resolve_shared_point_cache_record_for_training(
        dataset=dataset,
        max_examples=max_examples,
        shared_cache_key=shared_cache_key,
    )
    paths = dict(shared_cache.get("paths", {}) or {})
    split_reports: Dict[str, Any] = {}
    example_ids_by_split: Dict[str, Set[str]] = {}

    for split_name in ("train", "dev", "test"):
        path = str(paths.get(split_name, ""))
        if not path or not os.path.exists(path):
            split_reports[split_name] = {"missing": True, "path": path}
            example_ids_by_split[split_name] = set()
            continue
        scan_grouped_cache_jsonl(path, row_kind="shared", context=f"AUDIT {split_name}")

        rows = 0
        no_gold_rows = 0
        multi_gold_rows = 0
        candidate_counts: List[float] = []
        gold_counts: List[float] = []
        semantic_gold: List[float] = []
        semantic_non_gold: List[float] = []
        backtrack_values: List[float] = []
        kind_counts: Counter[str] = Counter()
        family_counts: Counter[str] = Counter()
        no_gold_examples: List[Dict[str, Any]] = []
        example_ids: Set[str] = set()

        for row in iter_jsonl_rows_strict(path, context=f"AUDIT {split_name}"):
            rows += 1
            aids = [str(x) for x in row.get("aids", [])]
            kinds = [str(x) for x in row.get("kinds", [])]
            families = [str(x) for x in row.get("families", [])]
            gold_mask = [bool(x) for x in row.get("gold_mask", [])]
            semantic_pref = [float(x) for x in row.get("semantic_pref", [])]
            backtrack_cost = [float(x) for x in row.get("backtrack_cost", [])]
            k = max(len(aids), len(kinds), len(gold_mask), len(semantic_pref))
            candidate_counts.append(float(k))
            gold_n = int(sum(gold_mask))
            gold_counts.append(float(gold_n))
            if gold_n <= 0:
                no_gold_rows += 1
                if len(no_gold_examples) < 20:
                    no_gold_examples.append(
                        {
                            "group_id": str(row.get("group_id", "")),
                            "num_candidates": int(k),
                            "kinds": kinds[:8],
                            "families": families[:8],
                            "aids": aids[:8],
                            "semantic_pref_max": float(max(semantic_pref) if semantic_pref else 0.0),
                        }
                    )
            if gold_n > 1:
                multi_gold_rows += 1
            for kind in kinds:
                kind_counts[kind] += 1
            for family in families:
                family_counts[family] += 1
            for idx, val in enumerate(semantic_pref):
                if idx < len(gold_mask) and gold_mask[idx]:
                    semantic_gold.append(float(val))
                else:
                    semantic_non_gold.append(float(val))
            backtrack_values.extend(float(x) for x in backtrack_cost)

            gid = str(row.get("group_id", ""))
            if gid:
                example_ids.add(gid.rsplit("_step", 1)[0])

        example_ids_by_split[split_name] = example_ids
        split_reports[split_name] = {
            "missing": False,
            "path": path,
            "rows": rows,
            "example_ids": len(example_ids),
            "no_gold_rows": no_gold_rows,
            "no_gold_examples": no_gold_examples,
            "multi_gold_rows": multi_gold_rows,
            "candidate_count": _summarize_numeric(candidate_counts),
            "gold_count": _summarize_numeric(gold_counts),
            "semantic_pref_gold": _summarize_numeric(semantic_gold),
            "semantic_pref_non_gold": _summarize_numeric(semantic_non_gold),
            "backtrack_cost": _summarize_numeric(backtrack_values),
            "top_action_kinds": kind_counts.most_common(25),
            "top_families": family_counts.most_common(25),
            "bind_lambda_actions": int(kind_counts.get("BIND_LAMBDA", 0)),
            "bind_role_target_actions": int(kind_counts.get("BIND_ROLE_TARGET", 0)),
        }

    split_overlap = {
        "train_dev": len(example_ids_by_split.get("train", set()) & example_ids_by_split.get("dev", set())),
        "train_test": len(example_ids_by_split.get("train", set()) & example_ids_by_split.get("test", set())),
        "dev_test": len(example_ids_by_split.get("dev", set()) & example_ids_by_split.get("test", set())),
    }
    report = {
        "created_at": datetime.now().isoformat(),
        "dataset": dataset,
        "shared_cache": {
            "key": str(shared_cache.get("cache_key", "")),
            "dir": str(shared_cache.get("cache_dir", "")),
            "summary": format_shared_cache_summary(shared_cache),
            "payload": dict(shared_cache.get("payload", {}) or {}),
        },
        "splits": split_reports,
        "split_overlap_example_ids": split_overlap,
        "paper_readiness_flags": {
            "has_split_overlap": any(v > 0 for v in split_overlap.values()),
            "has_no_gold_rows": any(
                int((split_reports.get(s, {}) or {}).get("no_gold_rows", 0)) > 0
                for s in ("train", "dev", "test")
            ),
            "has_bind_lambda_coverage": any(
                int((split_reports.get(s, {}) or {}).get("bind_lambda_actions", 0)) > 0
                for s in ("train", "dev", "test")
            ),
        },
    }

    target = str(out_path or os.environ.get("AUDIT_OUT", "")).strip()
    if not target:
        audit_dir = os.path.join(SEQ_CKPT_ROOT, "research_audits")
        os.makedirs(audit_dir, exist_ok=True)
        target = os.path.join(audit_dir, f"cache_audit_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.json")
    _write_json_file(target, report)
    log_info(f"[AUDIT] wrote research cache audit: {target}")
    return report


def _data_split_manifest(path: Path) -> Dict[str, Any]:
    rows = 0
    sid_set: Set[str] = set()
    normalized_texts: Set[str] = set()
    source_files: Set[str] = set()
    language_counts: Counter[str] = Counter()
    variant_counts: Counter[str] = Counter()
    relation_counts: Counter[str] = Counter()
    decision_type_counts: Counter[str] = Counter()
    missing_sid_count = 0
    missing_normalized_text_count = 0
    sid_observed_count = 0
    normalized_text_observed_count = 0
    raw_bytes = path.read_bytes()

    for row in iter_jsonl_rows_strict(str(path), context=f"PROVENANCE {path}"):
        rows += 1
        sid = str(row.get("sid", "")).strip()
        if sid:
            sid_observed_count += 1
            sid_set.add(sid)
        else:
            missing_sid_count += 1
        text = row_normalized_text_for_overlap(row)
        if text:
            normalized_text_observed_count += 1
            normalized_texts.add(text)
        else:
            missing_normalized_text_count += 1
        src = str(row.get("source_file", "")).strip()
        if src:
            source_files.add(src)
        language_counts[str(row.get("language", "") or "unknown")] += 1
        variant_counts[str(row.get("split_variant", "") or "unknown")] += 1
        relation_counts[str(row.get("semantic_relation", "") or "unknown")] += 1
        decision_type_counts[str(row.get("decision_type", "") or "unknown")] += 1

    return {
        "path": str(path),
        "exists": bool(path.exists()),
        "bytes": int(len(raw_bytes)),
        "sha256": sha256_hex(raw_bytes),
        "rows": int(rows),
        "unique_sid_count": int(len(sid_set)),
        "unique_normalized_text_count": int(len(normalized_texts)),
        "unique_source_file_count": int(len(source_files)),
        "missing_sid_count": int(missing_sid_count),
        "missing_normalized_text_count": int(missing_normalized_text_count),
        "duplicate_sid_count": int(max(0, sid_observed_count - len(sid_set))) if sid_set else 0,
        "duplicate_normalized_text_count": (
            int(max(0, normalized_text_observed_count - len(normalized_texts))) if normalized_texts else 0
        ),
        "languages": language_counts.most_common(),
        "split_variants": variant_counts.most_common(),
        "semantic_relations_top50": relation_counts.most_common(50),
        "decision_types": decision_type_counts.most_common(),
        "_sid_set": sid_set,
        "_text_set": normalized_texts,
        "_source_file_set": source_files,
    }


def write_provenance_manifest(
    dataset: str = DATASET_PMB,
    max_examples: int = 0,
    out_path: str = "",
) -> Dict[str, Any]:
    """
    Freeze dataset/runtime provenance for paper reproducibility.
    """
    train_path, dev_path, test_path = resolve_data_paths(dataset)
    split_paths = {"train": train_path, "dev": dev_path, "test": test_path}
    split_reports: Dict[str, Dict[str, Any]] = {}
    private_sets: Dict[str, Dict[str, Set[str]]] = {}
    for split, path in split_paths.items():
        rep = _data_split_manifest(path)
        private_sets[split] = {
            "sid": set(rep.pop("_sid_set", set())),
            "text": set(rep.pop("_text_set", set())),
            "source_file": set(rep.pop("_source_file_set", set())),
        }
        split_reports[split] = rep

    def _overlap(kind: str, a: str, b: str) -> int:
        return len(private_sets.get(a, {}).get(kind, set()) & private_sets.get(b, {}).get(kind, set()))

    overlap = {
        "sid": {
            "train_dev": _overlap("sid", "train", "dev"),
            "train_test": _overlap("sid", "train", "test"),
            "dev_test": _overlap("sid", "dev", "test"),
        },
        "normalized_text": {
            "train_dev": _overlap("text", "train", "dev"),
            "train_test": _overlap("text", "train", "test"),
            "dev_test": _overlap("text", "dev", "test"),
        },
        "source_file": {
            "train_dev": _overlap("source_file", "train", "dev"),
            "train_test": _overlap("source_file", "train", "test"),
            "dev_test": _overlap("source_file", "dev", "test"),
        },
    }
    provider = build_provider_for_dataset(dataset)
    shared_key = maybe_resolve_shared_cache_key_from_local_data(dataset=dataset, max_examples=max_examples)
    if not shared_key:
        raise RuntimeError(
            "[PROVENANCE] failed to compute expected shared cache key from the current "
            "PMB files and cache-defining settings; refusing to write an ambiguous manifest."
        )
    manifest = {
        "created_at": datetime.now().isoformat(),
        "dataset": str(dataset),
        "max_examples": int(max_examples),
        "provider": str(provider.name),
        "task_framing": "transition-policy learning over PMB gold_sbn_graph candidates",
        "search_space_source": "gold_sbn_graph",
        "base_model": str(BASE_MODEL),
        "max_len": int(MAX_LEN),
        "seed": int(SEED),
        "candidate_caps": symbolic_candidate_cache_payload(),
        "guard": current_decision_steps_guard_payload(),
        "candidate_order": current_candidate_order_payload(),
        "expected_shared_cache_key": str(shared_key),
        "runtime": {
            "hostname": str(socket.gethostname()),
            "platform": str(platform.platform()),
            "python_version": str(sys.version.split()[0]),
            "git": _git_info(),
            "package_versions": _package_versions(
                ["torch", "transformers", "datasets", "peft", "accelerate", "numpy", "pandas", "scikit-learn"]
            ),
        },
        "splits": split_reports,
        "overlap": overlap,
        "paper_readiness_flags": {
            "has_sid_overlap": any(v > 0 for v in overlap["sid"].values()),
            "has_normalized_text_overlap": any(v > 0 for v in overlap["normalized_text"].values()),
            "has_source_file_overlap": any(v > 0 for v in overlap["source_file"].values()),
            "has_within_split_sid_duplicates": any(
                int((split_reports.get(s, {}) or {}).get("duplicate_sid_count", 0)) > 0
                for s in ("train", "dev", "test")
            ),
            "has_within_split_text_duplicates": any(
                int((split_reports.get(s, {}) or {}).get("duplicate_normalized_text_count", 0)) > 0
                for s in ("train", "dev", "test")
            ),
            "has_missing_sid": any(
                int((split_reports.get(s, {}) or {}).get("missing_sid_count", 0)) > 0
                for s in ("train", "dev", "test")
            ),
            "has_missing_normalized_text": any(
                int((split_reports.get(s, {}) or {}).get("missing_normalized_text_count", 0)) > 0
                for s in ("train", "dev", "test")
            ),
            "uses_gold_graph_candidates": True,
        },
    }

    target = str(out_path or os.environ.get("PROVENANCE_OUT", "")).strip()
    if not target:
        out_dir = os.path.join(SEQ_CKPT_ROOT, "research_audits")
        os.makedirs(out_dir, exist_ok=True)
        target = os.path.join(out_dir, f"provenance_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.json")
    os.makedirs(os.path.dirname(target) or ".", exist_ok=True)
    _write_json_file(target, manifest)
    log_info(f"[PROVENANCE] wrote manifest: {target}")
    return manifest


def baseline_prebuilt_dataset_caches(
    dataset: str = DATASET_PMB,
    max_examples: int = 0,
    shared_cache_key: str = "",
    out_path: str = "",
) -> Dict[str, Any]:
    """
    Compute non-neural grouped-decision baselines from the shared cache.
    """
    shared_cache = resolve_shared_point_cache_record_for_training(
        dataset=dataset,
        max_examples=max_examples,
        shared_cache_key=shared_cache_key,
    )
    paths = dict(shared_cache.get("paths", {}) or {})
    if env_flag("CHECK_CACHE_REQUIRE_NO_ZERO_GOLD", default=True):
        ensure_no_zero_gold_rows(paths, context="BASELINE")
    split_reports: Dict[str, Any] = {}

    for split_name in ("train", "dev", "test"):
        path = str(paths.get(split_name, ""))
        if not path or not os.path.exists(path):
            split_reports[split_name] = {"missing": True, "path": path}
            continue
        scan_grouped_cache_jsonl(path, row_kind="shared", context=f"BASELINE {split_name}")
        rows = 0
        random_expected: List[float] = []
        first_hits: List[float] = []
        semantic_argmax_hits: List[float] = []
        min_backtrack_hits: List[float] = []
        candidate_counts: List[float] = []
        gold_counts: List[float] = []
        by_family: Dict[str, List[float]] = {}
        by_kind: Dict[str, List[float]] = {}

        for row in iter_jsonl_rows_strict(path, context=f"BASELINE {split_name}"):
            gold_mask = [bool(x) for x in row.get("gold_mask", [])]
            if not gold_mask:
                continue
            rows += 1
            k = len(gold_mask)
            gold_n = int(sum(gold_mask))
            candidate_counts.append(float(k))
            gold_counts.append(float(gold_n))
            random_expected.append(float(gold_n) / max(1.0, float(k)))
            first_hit = 1.0 if gold_mask[0] else 0.0
            first_hits.append(first_hit)

            sem = [float(x) for x in row.get("semantic_pref", [])]
            if len(sem) >= k:
                best_sem_idx = max(range(k), key=lambda idx: sem[idx])
                semantic_argmax_hits.append(1.0 if gold_mask[best_sem_idx] else 0.0)

            bt = [float(x) for x in row.get("backtrack_cost", [])]
            if len(bt) >= k:
                best_bt_idx = min(range(k), key=lambda idx: bt[idx])
                min_backtrack_hits.append(1.0 if gold_mask[best_bt_idx] else 0.0)

            fams = [str(x) for x in row.get("families", [])]
            kinds = [str(x) for x in row.get("kinds", [])]
            gold_fam = next((fams[i] for i in range(min(k, len(fams))) if gold_mask[i]), "")
            gold_kind = next((kinds[i] for i in range(min(k, len(kinds))) if gold_mask[i]), "")
            if gold_fam:
                by_family.setdefault(gold_fam, []).append(first_hit)
            if gold_kind:
                by_kind.setdefault(gold_kind, []).append(first_hit)

        split_reports[split_name] = {
            "missing": False,
            "path": path,
            "rows": int(rows),
            "candidate_count": _summarize_numeric(candidate_counts),
            "gold_count": _summarize_numeric(gold_counts),
            "random_top1_expected": float(np.mean(random_expected)) if random_expected else 0.0,
            "first_action_top1": float(np.mean(first_hits)) if first_hits else 0.0,
            "semantic_pref_argmax_top1": (
                float(np.mean(semantic_argmax_hits)) if semantic_argmax_hits else 0.0
            ),
            "min_backtrack_cost_top1": float(np.mean(min_backtrack_hits)) if min_backtrack_hits else 0.0,
            "first_action_top1_by_gold_family": {
                fam: float(np.mean(vals)) for fam, vals in sorted(by_family.items()) if vals
            },
            "first_action_top1_by_gold_kind": {
                kind: float(np.mean(vals)) for kind, vals in sorted(by_kind.items()) if vals
            },
        }

    report = {
        "created_at": datetime.now().isoformat(),
        "dataset": str(dataset),
        "shared_cache_key": str(shared_cache.get("cache_key", "")),
        "shared_cache_summary": format_shared_cache_summary(shared_cache),
        "shared_cache": {
            "key": str(shared_cache.get("cache_key", "")),
            "dir": str(shared_cache.get("cache_dir", "")),
            "payload": dict(shared_cache.get("payload", {}) or {}),
            "rows": dict(shared_cache.get("rows", {}) or {}),
            "examples": dict(shared_cache.get("examples", {}) or {}),
        },
        "splits": split_reports,
        "baseline_notes": {
            "random_top1_expected": "Expected top-1 accuracy under uniform random legal action.",
            "first_action_top1": "Detects candidate-order leakage; should be near random after order randomization.",
            "semantic_pref_argmax_top1": "Non-neural oracle-feature heuristic over precomputed semantic_pref.",
            "min_backtrack_cost_top1": "Weak structural heuristic using the action rollback prior.",
        },
    }
    target = str(out_path or os.environ.get("BASELINE_OUT", "")).strip()
    if not target:
        out_dir = os.path.join(SEQ_CKPT_ROOT, "research_audits")
        os.makedirs(out_dir, exist_ok=True)
        target = os.path.join(out_dir, f"baselines_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.json")
    os.makedirs(os.path.dirname(target) or ".", exist_ok=True)
    _write_json_file(target, report)
    log_info(f"[BASELINE] wrote cache baselines: {target}")
    return report


def train_sft(
    ref_dir: Optional[str] = None,
    dataset: str = DATASET_PMB,
    max_examples: int = 0,
    epochs: int = 0,
    batch_size: int = 0,
    shared_cache_key: str = "",
    dev_bytes: bytes = b"",
    test_bytes: bytes = b"",
):
    require_training_deps()
    set_seed(SEED)
    run_started_at = time.time()
    os.makedirs(SFT_CKPT_ROOT, exist_ok=True)
    RUN = make_run_dir(SFT_CKPT_ROOT, "sft_run")
    os.makedirs(RUN, exist_ok=True)
    write_run_manifest(
        RUN,
        "sft",
        dataset=str(dataset),
        max_examples=int(max_examples),
        ref_dir=str(ref_dir or ""),
        requested_shared_cache_key=str(shared_cache_key or "").strip(),
        **trajectory_eval_protocol_payload(),
    )
    write_run_status(
        RUN,
        stage="initializing",
        dataset=dataset,
        max_examples=int(max_examples),
        shared_cache_key=str(shared_cache_key or "").strip(),
    )
    log_info(
        f"[SFT] init dataset={dataset} max_examples={max_examples} "
        f"shared_cache_key={str(shared_cache_key or '').strip() or 'auto'} run_dir={RUN}"
    )

    provider = build_provider_for_dataset(dataset)
    encoder = PromptEncoder()
    engine = RolloutEngine(provider, encoder)

    write_run_status(RUN, stage="parsing_examples")
    log_info("[SFT] loading optional raw dev/test examples for trajectory eval...")
    dv_ex, te_ex = maybe_load_eval_examples_from_paths(
        provider=provider,
        dataset=dataset,
        max_examples=max_examples,
        dev_bytes=dev_bytes,
        test_bytes=test_bytes,
    )
    sft_epochs = epochs if epochs > 0 else SFT_EPOCHS
    sft_batch = batch_size if batch_size > 0 else SFT_BATCH
    log_info(
        f"[SFT] parsed examples train=(from_cache) dev/test={len(dv_ex)}/{len(te_ex)} "
        f"epochs={sft_epochs} batch={sft_batch} grad_accum={SFT_GRAD_ACCUM} eval_batch={SFT_EVAL_BATCH}"
    )

    hf_tok = (os.environ.get("HF_TOKEN") or HF_TOKEN or "").strip()
    write_run_status(
        RUN,
        stage="hf_preflight",
        base_model=BASE_MODEL,
        hf_token_present=bool(hf_tok),
    )
    log_info(f"[SFT] hf preflight model={BASE_MODEL} token_present={bool(hf_tok)}")
    preflight = hf_model_preflight(BASE_MODEL)
    log_info(
        f"[SFT] hf preflight ok={preflight.get('ok')} "
        f"private={preflight.get('private')} sha={preflight.get('sha', '')} "
        f"err={preflight.get('error', '')}"
    )
    write_run_status(RUN, stage="hf_preflight_done", hf_preflight=preflight)
    write_run_manifest(RUN, "sft", hf_preflight=preflight)
    strict_hf = str(os.environ.get("STRICT_HF_PREFLIGHT", "")).strip().lower() in {"1", "true", "yes"}
    if strict_hf and not bool(preflight.get("ok")):
        raise RuntimeError(f"HF preflight failed for {BASE_MODEL}: {preflight.get('error', 'unknown error')}")

    fastpath = qwen_fast_path_preflight()
    log_info(
        "[SFT] qwen fast-path preflight "
        f"cuda={fastpath.get('torch_cuda')} fla={fastpath.get('fla_available')} "
        f"causal_conv1d={fastpath.get('causal_conv1d_available')} "
        f"ready={fastpath.get('fast_path_available')} "
        f"full_ready={fastpath.get('full_fast_path_available')} "
        f"transformers={fastpath.get('transformers_version', '')} "
        f"versions={fastpath.get('package_versions')} "
        f"imports={fastpath.get('import_probes')} "
        f"rec={fastpath.get('recommendation', '')} "
        f"err={fastpath.get('error', '')}"
    )
    write_run_status(RUN, stage="qwen_fastpath_preflight_done", qwen_fastpath=fastpath)
    write_run_manifest(RUN, "sft", qwen_fastpath=fastpath)
    if env_flag("STRICT_QWEN_FAST_PATH", default=False) and not bool(fastpath.get("fast_path_available")):
        raise RuntimeError(
            "Qwen fast path is unavailable. Install/enable `fla` "
            "or unset STRICT_QWEN_FAST_PATH."
        )
    fallback_micro_batch = max(1, int(os.environ.get("QWEN35_FALLBACK_MICRO_BATCH", "1")))

    # Load prebuilt SFT dataset cache (GPU path never builds cache).
    cache_disabled = env_flag("DISABLE_SFT_DATASET_CACHE", default=False)
    if cache_disabled:
        raise RuntimeError(
            "[SFT] DISABLE_SFT_DATASET_CACHE=1 is not supported in training mode now. "
            "Build cache first, then train from cache."
        )
    shared_cache = resolve_shared_point_cache_record_for_training(
        dataset=dataset,
        max_examples=max_examples,
        shared_cache_key=shared_cache_key,
    )
    ensure_local_data_matches_shared_cache(
        dataset=dataset,
        max_examples=max_examples,
        shared_cache=shared_cache,
        context="SFT",
    )
    if env_flag("CHECK_CACHE_REQUIRE_NO_ZERO_GOLD", default=True):
        ensure_no_zero_gold_rows(dict(shared_cache.get("paths", {}) or {}), context="SFT")
    log_info(f"[SFT] shared cache resolved: {format_shared_cache_summary(shared_cache)}")
    shared_payload = dict(shared_cache.get("payload", {}) or {})
    write_run_manifest(
        RUN,
        "sft",
        shared_cache_key=str(shared_cache.get("cache_key", "")),
        shared_payload=shared_payload,
    )
    cache_key, cache_payload = build_sft_dataset_cache_key_from_shared_payload(shared_payload)
    cache_dir = sft_dataset_cache_dir(cache_key)
    cache_meta_path = os.path.join(cache_dir, "meta.json")
    cache_train_path = sft_dataset_cache_split_path(cache_dir, "train")
    cache_dev_path = sft_dataset_cache_split_path(cache_dir, "dev")
    cache_test_path = sft_dataset_cache_split_path(cache_dir, "test")

    tr_ds: Dataset
    dv_ds: Dataset
    te_ds: Dataset
    cache_meta: Dict[str, Any] = {}
    write_run_status(
        RUN,
        stage="preparing_sft_datasets",
        cache_key=cache_key,
        shared_cache_key=str(shared_cache.get("cache_key", "")),
        shared_cache_payload=shared_payload,
        cache_disabled=cache_disabled,
        cache_dir=cache_dir,
    )
    log_info(
        f"[SFT] dataset cache key={cache_key} shared_cache_key={shared_cache.get('cache_key', '')} "
        f"disabled={cache_disabled} cache_dir={cache_dir}"
    )
    if not (
        os.path.exists(cache_meta_path)
        and os.path.exists(cache_train_path)
        and os.path.exists(cache_dev_path)
        and os.path.exists(cache_test_path)
    ):
        raise FileNotFoundError(
            "[SFT] Required dataset cache is missing.\n"
            f"Missing one of: {[cache_meta_path, cache_train_path, cache_dev_path, cache_test_path]}\n"
            "Please build cache first:\n"
            f"python -m src.lambda_DRT --cmd build_cache --dataset {dataset}"
            + (f" --sft-max-examples {max_examples}" if max_examples > 0 else "")
        )
    try:
        write_run_status(RUN, stage="loading_cached_sft_datasets", cache_key=cache_key)
        validate_sft_dataset_cache_hit(
            meta_path=cache_meta_path,
            cache_key=cache_key,
            cache_payload=cache_payload,
            shared_cache_key=str(shared_cache.get("cache_key", "")),
            train_path=cache_train_path,
            dev_path=cache_dev_path,
            test_path=cache_test_path,
            context="[SFT] dataset cache",
        )
        cache_meta = _read_json_file(cache_meta_path)
        log_info("[SFT] loading prebuilt SFT datasets (train/dev/test)...")
        tr_ds = Dataset.from_json(cache_train_path)
        dv_ds = Dataset.from_json(cache_dev_path)
        te_ds = Dataset.from_json(cache_test_path)
        write_run_status(RUN, stage="loading_cached_sft_datasets_done", cache_key=cache_key, cache_hit=True)
        log_info(f"[SFT] cache points train/dev/test={len(tr_ds)}/{len(dv_ds)}/{len(te_ds)}")
        log_info(
            f"[SFT] truncation_rate(sampled actions) train/dev/test="
            f"{estimate_grouped_truncation_rate(tr_ds):.2%}/"
            f"{estimate_grouped_truncation_rate(dv_ds):.2%}/"
            f"{estimate_grouped_truncation_rate(te_ds):.2%} max_len={MAX_LEN}"
        )
    except Exception as exc:
        raise RuntimeError(
            f"[SFT] Failed to load required cache (key={cache_key}) from {cache_dir}: "
            f"{type(exc).__name__}: {exc}\n"
            "Rebuild cache first with:\n"
            f"python -m src.lambda_DRT --cmd build_cache --dataset {dataset}"
            + (f" --sft-max-examples {max_examples}" if max_examples > 0 else "")
        ) from exc

    dv_ds = maybe_sample_eval_point_dataset(
        dv_ds,
        DEV_DECISION_EVAL_MAX_POINTS,
        EVAL_SUBSET_SEED + 17,
        "SFT DEV decision-eval",
    )
    te_ds = maybe_sample_eval_point_dataset(
        te_ds,
        TEST_DECISION_EVAL_MAX_POINTS,
        EVAL_SUBSET_SEED + 19,
        "SFT TEST decision-eval",
    )
    write_data_manifest(
        RUN,
        dataset=str(dataset),
        stage="sft",
        shared_cache_key=str(shared_cache.get("cache_key", "")),
        shared_payload=shared_payload,
        sft_cache_key=str(cache_key),
        sft_cache_payload=cache_payload,
        cache_meta=cache_meta,
        cache_paths={
            "train": str(cache_train_path),
            "dev": str(cache_dev_path),
            "test": str(cache_test_path),
        },
        cache_rows={
            "train_points": int(len(tr_ds)),
            "dev_points": int(len(dv_ds)),
            "test_points": int(len(te_ds)),
        },
        eval_examples={
            "dev": int(len(dv_ex)),
            "test": int(len(te_ex)),
        },
        eval_limits={
            "dev_decision_eval_max_points": int(DEV_DECISION_EVAL_MAX_POINTS),
            "test_decision_eval_max_points": int(TEST_DECISION_EVAL_MAX_POINTS),
            "dev_traj_eval_max_examples": int(DEV_TRAJ_EVAL_MAX_EXAMPLES),
            "test_traj_eval_max_examples": int(TEST_TRAJ_EVAL_MAX_EXAMPLES),
            "eval_subset_seed": int(EVAL_SUBSET_SEED),
        },
    )

    write_run_status(RUN, stage="loading_tokenizer")
    log_info(f"[SFT] loading tokenizer: {BASE_MODEL}")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True, **hf_auth_kwargs())
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    added_action_tokens = add_action_tokens_to_tokenizer(tokenizer)

    device = require_cuda_device("SFT")

    # Base model + QLoRA (checkpointing disabled)
    write_run_status(RUN, stage="loading_model", base_model=BASE_MODEL)
    log_info(f"[SFT] loading model: {BASE_MODEL}")
    base = QwenActionScorer()
    maybe_resize_token_embeddings(base.base_model, tokenizer, added_action_tokens)

    if ref_dir and ref_dir != "BASE":
        adapter_dir = os.path.join(ref_dir, "adapters")
        if os.path.exists(os.path.join(adapter_dir, "adapter_config.json")):
            log_info(f"[SFT] warm-start adapters from: {adapter_dir}")
            model = PeftModel.from_pretrained(base, adapter_dir, is_trainable=True)
            model.set_adapter("default")
        else:
            raise RuntimeError(
                f"[SFT] ref_dir was provided but adapters are missing: {adapter_dir}. "
                "Pass --ref-best-dir BASE for an explicit from-scratch SFT run."
            )
    else:
        model = get_peft_model(base, LORA_CFG)

    if get_model_device(model).type != "cuda":
        model = model.to(device)

    if (
        "qwen3.5" in BASE_MODEL.lower()
        and not bool(fastpath.get("fast_path_available"))
        and sft_batch > fallback_micro_batch
    ):
        original_batch = int(sft_batch)
        sft_batch = autotune_qwen_fallback_micro_batch(
            model=model,
            tokenizer=tokenizer,
            tokenized_ds=tr_ds,
            requested_batch=original_batch,
            fallback_micro_batch=fallback_micro_batch,
        )
        if sft_batch != original_batch:
            log_info(
                f"[SFT] qwen3.5 torch-fallback fast-path unavailable -> resolved micro_batch "
                f"from requested={original_batch} to usable={sft_batch}. "
                "Tune floor with QWEN35_FALLBACK_MICRO_BATCH or disable autotune with "
                "QWEN35_AUTOTUNE_MICRO_BATCH=0."
            )

    train_batch_sampler: Optional[GroupedPointBatchSampler] = None
    dev_batch_sampler: Optional[GroupedPointBatchSampler] = None
    test_batch_sampler: Optional[GroupedPointBatchSampler] = None
    if SFT_LENGTH_AWARE_BATCHING:
        train_batch_sampler = GroupedPointBatchSampler(
            tr_ds,
            sft_batch,
            shuffle=True,
            bucket_mult=SFT_BUCKET_MULT,
            seed=SEED,
        )
        dev_batch_sampler = GroupedPointBatchSampler(
            dv_ds,
            SFT_EVAL_BATCH,
            shuffle=False,
            bucket_mult=SFT_BUCKET_MULT,
            seed=SEED,
        )
        test_batch_sampler = GroupedPointBatchSampler(
            te_ds,
            SFT_EVAL_BATCH,
            shuffle=False,
            bucket_mult=SFT_BUCKET_MULT,
            seed=SEED,
        )
        train_desc = train_batch_sampler.describe()
        log_info(
            f"[SFT] length-aware batching enabled bucket_mult={SFT_BUCKET_MULT} "
            f"train_points={int(train_desc['points'])} "
            f"actions/point~{train_desc['actions_mean']:.2f} "
            f"max_seq_len/point~{train_desc['max_seq_len_mean']:.1f} "
            f"tokens/point~{train_desc['tokens_mean']:.1f}"
        )

    if train_batch_sampler is not None:
        train_loader = DataLoader(
            tr_ds,
            batch_sampler=train_batch_sampler,
            collate_fn=collate_grouped_scorer_points(tokenizer),
        )
        dev_loader = DataLoader(
            dv_ds,
            batch_sampler=dev_batch_sampler,
            collate_fn=collate_grouped_scorer_points(tokenizer),
        )
        test_loader = DataLoader(
            te_ds,
            batch_sampler=test_batch_sampler,
            collate_fn=collate_grouped_scorer_points(tokenizer),
        )
    else:
        train_loader = DataLoader(
            tr_ds,
            batch_size=sft_batch,
            shuffle=True,
            collate_fn=collate_grouped_scorer_points(tokenizer),
        )
        dev_loader = DataLoader(
            dv_ds,
            batch_size=SFT_EVAL_BATCH,
            shuffle=False,
            collate_fn=collate_grouped_scorer_points(tokenizer),
        )
        test_loader = DataLoader(
            te_ds,
            batch_size=SFT_EVAL_BATCH,
            shuffle=False,
            collate_fn=collate_grouped_scorer_points(tokenizer),
        )
    require_nonempty_loader(train_loader, context="SFT train")
    require_nonempty_loader(dev_loader, context="SFT dev eval")
    require_nonempty_loader(test_loader, context="SFT test eval")
    write_run_status(
        RUN,
        stage="dataloaders_ready",
        train_batches=len(train_loader),
        dev_batches=len(dev_loader),
        test_batches=len(test_loader),
        micro_batch=int(sft_batch),
        pretokenized=True,
        grouped_scoring=True,
    )
    log_info(
        f"[SFT] dataloaders ready train/dev/test batches="
        f"{len(train_loader)}/{len(dev_loader)}/{len(test_loader)} "
        f"(micro_batch={sft_batch}, grad_accum={SFT_GRAD_ACCUM}, eval_batch={SFT_EVAL_BATCH}, "
        "pretokenized=True, grouped_scoring=True)"
    )

    wandb.init(
        project=WANDB_PROJECT,
        entity=WANDB_ENTITY,
        name=f"sft_{_safe_name_part(os.environ.get('EXPERIMENT_TAG', ''), default='run')}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}",
        mode=resolve_wandb_mode(),
        config={
            "task": provider.name,
            "stage": provider.name,
            "dataset": dataset,
            "model": BASE_MODEL,
            "epochs": sft_epochs,
            "lr": SFT_LR,
            "batch_size": sft_batch,
            "grad_accum": SFT_GRAD_ACCUM,
            "eval_batch": SFT_EVAL_BATCH,
            "wandb_log_every_micro_steps": SFT_WANDB_LOG_EVERY_STEPS,
            "wandb_log_every_updates": SFT_WANDB_LOG_EVERY_UPDATES,
            "max_len": MAX_LEN,
            "qlora": True,
            "lora": LORA_CFG.to_dict(),
            "max_symbolic_candidates": MAX_SYMBOLIC_CANDIDATES_TRAIN,
            "max_symbolic_candidates_train": MAX_SYMBOLIC_CANDIDATES_TRAIN,
            "max_symbolic_candidates_eval": MAX_SYMBOLIC_CANDIDATES_EVAL,
            "max_symbolic_candidates_infer": MAX_SYMBOLIC_CANDIDATES_INFER,
            "infer_score_chunk_size": INFER_SCORE_CHUNK_SIZE,
            "shared_cache_key": str(shared_cache.get("cache_key", "")),
            "shared_cache_train_sha256": str(shared_payload.get("train_sha256", "")),
            "shared_cache_dev_sha256": str(shared_payload.get("dev_sha256", "")),
            "shared_cache_test_sha256": str(shared_payload.get("test_sha256", "")),
            "train_examples": int((cache_meta.get("examples", {}) or {}).get("train", 0)),
            "dev_examples": len(dv_ex),
            "test_examples": len(te_ex),
            "dev_eval_points": len(dv_ds),
            "test_eval_points": len(te_ds),
            "dev_traj_eval_examples": int(
                min(len(dv_ex), DEV_TRAJ_EVAL_MAX_EXAMPLES) if DEV_TRAJ_EVAL_MAX_EXAMPLES > 0 else len(dv_ex)
            ),
            "test_traj_eval_examples": int(
                min(len(te_ex), TEST_TRAJ_EVAL_MAX_EXAMPLES) if TEST_TRAJ_EVAL_MAX_EXAMPLES > 0 else len(te_ex)
            ),
            **trajectory_eval_protocol_payload(),
            "pretokenized": True,
            "grouped_scoring": True,
            "length_aware_batching": bool(SFT_LENGTH_AWARE_BATCHING),
            "batch_bucket_mult": int(SFT_BUCKET_MULT),
            "qwen_fast_path_available": bool(fastpath.get("fast_path_available")),
        },
    )
    append_metric_history(
        RUN,
        "sft_run_config",
        dataset=dataset,
        model=BASE_MODEL,
        epochs=int(sft_epochs),
        batch_size=int(sft_batch),
        grad_accum=int(SFT_GRAD_ACCUM),
        eval_batch=int(SFT_EVAL_BATCH),
        train_examples=int((cache_meta.get("examples", {}) or {}).get("train", 0)),
        dev_examples=int(len(dv_ex)),
        test_examples=int(len(te_ex)),
        dev_eval_points=int(len(dv_ds)),
        test_eval_points=int(len(te_ds)),
        shared_cache_key=str(shared_cache.get("cache_key", "")),
    )

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=SFT_LR)

    updates_per_epoch = (len(train_loader) + SFT_GRAD_ACCUM - 1) // SFT_GRAD_ACCUM
    total_steps = updates_per_epoch * sft_epochs
    scheduler = get_linear_schedule_with_warmup(opt, 0, total_steps)
    write_run_status(
        RUN,
        stage="training",
        train_batches=len(train_loader),
        total_steps=total_steps,
        epochs=sft_epochs,
    )
    log_info(f"[SFT] start training total_steps={total_steps}")

    best_top1 = -1.0
    best_dir = None
    global_micro_step = 0
    global_update_step = 0
    train_points_total = 0
    train_actions_total = 0
    train_tokens_total = 0
    train_updates_total = 0
    final_test_metrics: Dict[str, float] = {}
    final_test_traj_metrics: Dict[str, float] = {}

    from tqdm.auto import tqdm

    for ep in range(1, sft_epochs + 1):
        write_run_status(RUN, stage="training_epoch", epoch=ep, epochs=sft_epochs)
        epoch_t0 = time.time()
        epoch_loss_raw_sum = 0.0
        epoch_loss_scaled_sum = 0.0
        epoch_points = 0
        epoch_actions = 0
        epoch_tokens = 0
        epoch_updates = 0

        update_loss_raw_accum = 0.0
        update_loss_scaled_accum = 0.0
        update_micro_count = 0
        update_points_accum = 0
        update_actions_accum = 0
        update_tokens_accum = 0
        update_t0 = time.time()

        model.train()
        opt.zero_grad(set_to_none=True)
        if train_batch_sampler is not None:
            train_batch_sampler.set_epoch(ep)
        pbar = tqdm(train_loader, desc=f"[SFT] epoch {ep}", dynamic_ncols=True, leave=False)

        for step, batch in enumerate(pbar, start=1):
            step_t0 = time.time()
            out = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
            grouped = compute_grouped_sft_loss(out["score"], batch["mask"], batch["gold_mask"])
            raw_loss = grouped["loss"]
            loss = raw_loss / SFT_GRAD_ACCUM
            loss.backward()
            global_micro_step += 1

            batch_points = int(batch["mask"].shape[0])
            batch_actions = int(batch["mask"].sum().item())
            batch_tokens = int(batch["attention_mask"].sum().item())
            batch_gold_positive_rate = float(batch["gold_mask"].float().sum().item()) / max(1.0, float(batch_actions))
            batch_gold_mass = float(grouped["gold_mass"].detach().mean().cpu().item())
            batch_top1_hit = float(grouped["pred_is_gold"].float().detach().mean().cpu().item())
            loss_raw_value = float(raw_loss.detach().cpu().item())
            loss_scaled_value = float(loss.detach().cpu().item())
            lr_now = float(opt.param_groups[0]["lr"])

            epoch_loss_raw_sum += loss_raw_value
            epoch_loss_scaled_sum += loss_scaled_value
            epoch_points += batch_points
            epoch_actions += batch_actions
            epoch_tokens += batch_tokens

            update_loss_raw_accum += loss_raw_value
            update_loss_scaled_accum += loss_scaled_value
            update_micro_count += 1
            update_points_accum += batch_points
            update_actions_accum += batch_actions
            update_tokens_accum += batch_tokens

            should_log_micro = (global_micro_step == 1) or (global_micro_step % SFT_WANDB_LOG_EVERY_STEPS == 0)
            if should_log_micro:
                micro_dt = max(1e-6, time.time() - step_t0)
                sft_micro_payload = {
                    "sft_train_micro/loss_raw": loss_raw_value,
                    "sft_train_micro/loss_scaled": loss_scaled_value,
                    "sft_train_micro/lr": lr_now,
                    "sft_train_micro/points": float(batch_points),
                    "sft_train_micro/actions": float(batch_actions),
                    "sft_train_micro/tokens": float(batch_tokens),
                    "sft_train_micro/gold_positive_rate": batch_gold_positive_rate,
                    "sft_train_micro/gold_mass_mean": batch_gold_mass,
                    "sft_train_micro/top1_hit_rate": batch_top1_hit,
                    "sft_train_micro/actions_per_point": float(batch_actions) / max(1.0, float(batch_points)),
                    "sft_train_micro/seq_len_mean": float(batch_tokens) / max(1.0, float(batch_actions)),
                    "sft_train_micro/points_per_sec": float(batch_points) / micro_dt,
                    "sft_train_micro/actions_per_sec": float(batch_actions) / micro_dt,
                    "sft_train_micro/tokens_per_sec": float(batch_tokens) / micro_dt,
                    "sft_train_micro/step_in_epoch": float(step),
                    "sft_train_micro/global_micro_step": float(global_micro_step),
                    "sft_train_micro/global_update_step": float(global_update_step),
                    "sft_train_micro/epoch": float(ep),
                }
                safe_wandb_log(sft_micro_payload)
                append_metric_history(
                    RUN,
                    "sft_train_micro",
                    epoch=int(ep),
                    step_in_epoch=int(step),
                    global_micro_step=int(global_micro_step),
                    global_update_step=int(global_update_step),
                    loss_raw=loss_raw_value,
                    loss_scaled=loss_scaled_value,
                    lr=lr_now,
                    points=int(batch_points),
                    actions=int(batch_actions),
                    tokens=int(batch_tokens),
                    gold_positive_rate=batch_gold_positive_rate,
                    gold_mass_mean=batch_gold_mass,
                    top1_hit_rate=batch_top1_hit,
                    actions_per_point=float(batch_actions) / max(1.0, float(batch_points)),
                    seq_len_mean=float(batch_tokens) / max(1.0, float(batch_actions)),
                    points_per_sec=float(batch_points) / micro_dt,
                    actions_per_sec=float(batch_actions) / micro_dt,
                    tokens_per_sec=float(batch_tokens) / micro_dt,
                )

            should_step = (step % SFT_GRAD_ACCUM == 0) or (step == len(train_loader))
            if should_step:
                grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
                opt.step()
                scheduler.step()
                opt.zero_grad(set_to_none=True)
                global_update_step += 1
                epoch_updates += 1

                update_dt = max(1e-6, time.time() - update_t0)
                update_lr = float(scheduler.get_last_lr()[0]) if scheduler.get_last_lr() else lr_now
                update_loss_raw_mean = update_loss_raw_accum / max(1.0, float(update_micro_count))
                update_loss_scaled_mean = update_loss_scaled_accum / max(1.0, float(update_micro_count))
                should_log_update = (
                    global_update_step == 1
                    or (global_update_step % SFT_WANDB_LOG_EVERY_UPDATES == 0)
                )
                if should_log_update:
                    sft_update_payload = {
                        "sft_train_update/loss_raw_mean": update_loss_raw_mean,
                        "sft_train_update/loss_scaled_mean": update_loss_scaled_mean,
                        "sft_train_update/lr": update_lr,
                        "sft_train_update/grad_norm_preclip": grad_norm,
                        "sft_train_update/micro_batches": float(update_micro_count),
                        "sft_train_update/points": float(update_points_accum),
                        "sft_train_update/actions": float(update_actions_accum),
                        "sft_train_update/tokens": float(update_tokens_accum),
                        "sft_train_update/points_per_sec": float(update_points_accum) / update_dt,
                        "sft_train_update/actions_per_sec": float(update_actions_accum) / update_dt,
                        "sft_train_update/tokens_per_sec": float(update_tokens_accum) / update_dt,
                        "sft_train_update/global_update_step": float(global_update_step),
                        "sft_train_update/global_micro_step": float(global_micro_step),
                        "sft_train_update/epoch": float(ep),
                        "sft_train_update/rss_gb": float(current_rss_gb()),
                        "sft_train_update/cuda_allocated_gb": float(current_cuda_allocated_gb()),
                        "sft_train_update/cuda_reserved_gb": float(current_cuda_reserved_gb()),
                    }
                    safe_wandb_log(sft_update_payload)
                    append_metric_history(
                        RUN,
                        "sft_train_update",
                        epoch=int(ep),
                        global_update_step=int(global_update_step),
                        global_micro_step=int(global_micro_step),
                        loss_raw_mean=update_loss_raw_mean,
                        loss_scaled_mean=update_loss_scaled_mean,
                        lr=update_lr,
                        grad_norm_preclip=grad_norm,
                        micro_batches=int(update_micro_count),
                        points=int(update_points_accum),
                        actions=int(update_actions_accum),
                        tokens=int(update_tokens_accum),
                        points_per_sec=float(update_points_accum) / update_dt,
                        actions_per_sec=float(update_actions_accum) / update_dt,
                        tokens_per_sec=float(update_tokens_accum) / update_dt,
                        rss_gb=float(current_rss_gb()),
                        cuda_allocated_gb=float(current_cuda_allocated_gb()),
                        cuda_reserved_gb=float(current_cuda_reserved_gb()),
                    )

                pbar.set_postfix(
                    {
                        "loss": f"{update_loss_raw_mean:.4f}",
                        "lr": f"{update_lr:.2e}",
                        "gn": f"{grad_norm:.2f}",
                        "u": global_update_step,
                    }
                )
                update_loss_raw_accum = 0.0
                update_loss_scaled_accum = 0.0
                update_micro_count = 0
                update_points_accum = 0
                update_actions_accum = 0
                update_tokens_accum = 0
                update_t0 = time.time()

        epoch_dt = max(1e-6, time.time() - epoch_t0)
        sft_epoch_payload = {
            "sft_train_epoch/loss_raw_mean": epoch_loss_raw_sum / max(1.0, float(len(train_loader))),
            "sft_train_epoch/loss_scaled_mean": epoch_loss_scaled_sum / max(1.0, float(len(train_loader))),
            "sft_train_epoch/points": float(epoch_points),
            "sft_train_epoch/actions": float(epoch_actions),
            "sft_train_epoch/tokens": float(epoch_tokens),
            "sft_train_epoch/updates": float(epoch_updates),
            "sft_train_epoch/points_per_sec": float(epoch_points) / epoch_dt,
            "sft_train_epoch/actions_per_sec": float(epoch_actions) / epoch_dt,
            "sft_train_epoch/tokens_per_sec": float(epoch_tokens) / epoch_dt,
            "sft_train_epoch/lr_last": float(opt.param_groups[0]["lr"]),
            "sft_train_epoch/global_micro_step": float(global_micro_step),
            "sft_train_epoch/global_update_step": float(global_update_step),
            "sft_train_epoch/rss_gb": float(current_rss_gb()),
            "sft_train_epoch/cuda_allocated_gb": float(current_cuda_allocated_gb()),
            "sft_train_epoch/cuda_reserved_gb": float(current_cuda_reserved_gb()),
            "epoch": float(ep),
        }
        safe_wandb_log(sft_epoch_payload)
        append_metric_history(
            RUN,
            "sft_train_epoch",
            epoch=int(ep),
            global_micro_step=int(global_micro_step),
            global_update_step=int(global_update_step),
            loss_raw_mean=epoch_loss_raw_sum / max(1.0, float(len(train_loader))),
            loss_scaled_mean=epoch_loss_scaled_sum / max(1.0, float(len(train_loader))),
            points=int(epoch_points),
            actions=int(epoch_actions),
            tokens=int(epoch_tokens),
            updates=int(epoch_updates),
            points_per_sec=float(epoch_points) / epoch_dt,
            actions_per_sec=float(epoch_actions) / epoch_dt,
            tokens_per_sec=float(epoch_tokens) / epoch_dt,
            lr_last=float(opt.param_groups[0]["lr"]),
            rss_gb=float(current_rss_gb()),
            cuda_allocated_gb=float(current_cuda_allocated_gb()),
            cuda_reserved_gb=float(current_cuda_reserved_gb()),
        )
        train_points_total += int(epoch_points)
        train_actions_total += int(epoch_actions)
        train_tokens_total += int(epoch_tokens)
        train_updates_total += int(epoch_updates)

        eval_device = get_model_device(model)
        write_run_status(RUN, stage="eval_dev_decision", epoch=ep, epochs=sft_epochs)
        dev_pred_rows: List[Dict[str, Any]] = []
        dev_metrics = eval_decision_accuracy(
            model,
            dev_loader,
            device=eval_device,
            progress_desc=f"[SFT] epoch {ep} DEV decision eval",
            prediction_rows_out=dev_pred_rows,
        )
        write_run_status(RUN, stage="eval_dev_trajectory", epoch=ep, epochs=sft_epochs)
        dev_traj_metrics = eval_trajectory_metrics(
            model,
            tokenizer,
            dv_ex,
            engine,
            device=eval_device,
            beam_size=TRAJ_BEAM_SIZE,
            max_examples=DEV_TRAJ_EVAL_MAX_EXAMPLES,
            progress_desc=f"[SFT] epoch {ep} DEV trajectory eval",
        )

        log_info(
            f"[SFT] epoch {ep} DEV top1={dev_metrics['top1_accuracy']:.4f} "
            f"macro_f1={dev_metrics['macro_f1']:.4f} macro_p={dev_metrics['macro_precision']:.4f} "
            f"macro_r={dev_metrics['macro_recall']:.4f} "
            f"rand={dev_metrics['random_top1_expected']:.4f} "
            f"first={dev_metrics['first_action_top1_accuracy']:.4f} "
            f"kind_top1={dev_metrics['kind_top1_accuracy']:.4f} "
            f"kind_f1={dev_metrics['kind_macro_f1']:.4f} "
            f"family_top1={dev_metrics['family_top1_accuracy']:.4f} "
            f"traj_acc={dev_traj_metrics['trajectory_accuracy']:.4f} "
            f"well={dev_traj_metrics['well_formedness_rate']:.4f}"
        )

        ep_dir = os.path.join(
            RUN,
            f"epoch_{ep}_top1-{dev_metrics['top1_accuracy']:.4f}_mf1-{dev_metrics['macro_f1']:.4f}",
        )
        os.makedirs(ep_dir, exist_ok=True)
        write_run_status(RUN, stage="saving_checkpoint", epoch=ep, checkpoint_dir=ep_dir)
        save_bar = make_progress_bar(total=3, desc=f"[SFT] epoch {ep} save checkpoint", leave=False)
        try:
            tokenizer.save_pretrained(ep_dir)
            if save_bar is not None:
                save_bar.update(1)

            model.save_pretrained(os.path.join(ep_dir, "adapters"))
            if save_bar is not None:
                save_bar.update(1)

            full_dev_metrics = dict(dev_metrics)
            full_dev_metrics.update({f"traj_{k}": v for k, v in dev_traj_metrics.items()})
            _write_json_file(os.path.join(ep_dir, "metrics.json"), full_dev_metrics)
            write_jsonl_rows(
                os.path.join(ep_dir, "dev_decision_predictions.jsonl"),
                dev_pred_rows,
            )
            if save_bar is not None:
                save_bar.update(1)
        finally:
            if save_bar is not None:
                save_bar.close()
        sft_dev_eval_payload = {
            **{f"sft_eval/dev/{k}": v for k, v in dev_metrics.items()},
            **{f"sft_eval/dev_traj/{k}": v for k, v in dev_traj_metrics.items()},
            **{f"sft_dev_{k}": v for k, v in dev_metrics.items()},
            **{f"sft_dev_traj_{k}": v for k, v in dev_traj_metrics.items()},
            "sft_train/best_top1_so_far": float(max(best_top1, dev_metrics["top1_accuracy"])),
            "sft_train/global_micro_step": float(global_micro_step),
            "sft_train/global_update_step": float(global_update_step),
            "epoch": float(ep),
        }
        safe_wandb_log(sft_dev_eval_payload)
        append_metric_history(
            RUN,
            "sft_dev_eval",
            epoch=int(ep),
            global_micro_step=int(global_micro_step),
            global_update_step=int(global_update_step),
            best_top1_so_far=float(max(best_top1, dev_metrics["top1_accuracy"])),
            **dict(dev_metrics),
            **{f"traj_{k}": v for k, v in dev_traj_metrics.items()},
        )

        if dev_metrics["top1_accuracy"] > best_top1:
            best_top1 = dev_metrics["top1_accuracy"]
            best_dir = ep_dir
            write_run_status(
                RUN,
                stage="training_epoch",
                epoch=ep,
                best_dir=best_dir,
                best_top1=float(best_top1),
            )
            safe_wandb_log(
                {
                    "sft_train/best_top1_so_far": float(best_top1),
                    "sft_train/best_epoch": float(ep),
                    "epoch": float(ep),
                }
            )

        if device.type == "cuda":
            torch.cuda.empty_cache()

    try:
        del opt
        del scheduler
    except Exception:
        pass
    try:
        model.zero_grad(set_to_none=True)
    except Exception:
        pass
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # test with best
    if not best_dir:
        raise RuntimeError("[SFT] no best checkpoint was produced; refusing to write a completed run summary.")
    if best_dir:
        write_run_status(RUN, stage="testing", best_dir=best_dir, best_top1=float(best_top1))
        log_info(f"[SFT] best checkpoint: {best_dir}")
        best_adapter_dir = os.path.join(best_dir, "adapters")
        if not adapter_checkpoint_complete(best_adapter_dir):
            raise RuntimeError(f"[SFT] Missing complete adapter checkpoint in {best_adapter_dir}")
        model.load_adapter(best_adapter_dir, adapter_name="best_eval")
        model.eval()
        model.set_adapter("best_eval")
        eval_device = get_model_device(model)

        write_run_status(RUN, stage="eval_test_decision", best_dir=best_dir, best_top1=float(best_top1))
        test_metrics = eval_decision_accuracy(
            model,
            test_loader,
            device=eval_device,
            progress_desc="[SFT] TEST decision eval",
            prediction_rows_out=(test_pred_rows := []),
        )
        write_run_status(RUN, stage="eval_test_trajectory", best_dir=best_dir, best_top1=float(best_top1))
        test_traj_metrics = eval_trajectory_metrics(
            model,
            tokenizer,
            te_ex,
            engine,
            device=eval_device,
            beam_size=TRAJ_BEAM_SIZE,
            max_examples=TEST_TRAJ_EVAL_MAX_EXAMPLES,
            progress_desc="[SFT] TEST trajectory eval",
        )
        log_info(
            f"[SFT] TEST top1={test_metrics['top1_accuracy']:.4f} "
            f"macro_f1={test_metrics['macro_f1']:.4f} macro_p={test_metrics['macro_precision']:.4f} "
            f"macro_r={test_metrics['macro_recall']:.4f} "
            f"rand={test_metrics['random_top1_expected']:.4f} "
            f"first={test_metrics['first_action_top1_accuracy']:.4f} "
            f"kind_top1={test_metrics['kind_top1_accuracy']:.4f} "
            f"kind_f1={test_metrics['kind_macro_f1']:.4f} "
            f"family_top1={test_metrics['family_top1_accuracy']:.4f} "
            f"traj_acc={test_traj_metrics['trajectory_accuracy']:.4f} "
            f"decode_complete={test_traj_metrics['decode_complete_rate']:.4f} "
            f"well={test_traj_metrics['well_formedness_rate']:.4f}"
        )
        sft_test_eval_payload = {
            **{f"sft_eval/test/{k}": v for k, v in test_metrics.items()},
            **{f"sft_eval/test_traj/{k}": v for k, v in test_traj_metrics.items()},
            **{f"sft_test_{k}": v for k, v in test_metrics.items()},
            **{f"sft_test_traj_{k}": v for k, v in test_traj_metrics.items()},
            "sft_train/final_best_top1": float(best_top1),
        }
        safe_wandb_log(sft_test_eval_payload)
        append_metric_history(
            RUN,
            "sft_test_eval",
            best_top1=float(best_top1),
            **dict(test_metrics),
            **{f"traj_{k}": v for k, v in test_traj_metrics.items()},
        )
        write_jsonl_rows(os.path.join(best_dir, "test_decision_predictions.jsonl"), test_pred_rows)
        write_jsonl_rows(os.path.join(RUN, "test_decision_predictions.jsonl"), test_pred_rows)
        final_test_metrics = dict(test_metrics)
        final_test_traj_metrics = dict(test_traj_metrics)

        best_link = os.path.join(RUN, "best")
        os.makedirs(best_link, exist_ok=True)
        _write_json_file(os.path.join(best_link, "best.json"), {"best_dir": best_dir})

    duration_sec = float(max(0.0, time.time() - run_started_at))
    compute_summary = write_compute_summary(
        RUN,
        stage="sft",
        dataset=str(dataset),
        base_model=str(BASE_MODEL),
        duration_sec=duration_sec,
        experiment_tag=str(os.environ.get("EXPERIMENT_TAG", "")),
        shared_cache_key=str(shared_cache.get("cache_key", "")),
        sft_cache_key=str(cache_key),
        epochs=int(sft_epochs),
        lr=float(SFT_LR),
        batch_size=int(sft_batch),
        grad_accum=int(SFT_GRAD_ACCUM),
        eval_batch=int(SFT_EVAL_BATCH),
        max_len=int(MAX_LEN),
        candidate_order_randomized=bool(CANDIDATE_ORDER_RANDOMIZE),
        max_symbolic_candidates_train=int(MAX_SYMBOLIC_CANDIDATES_TRAIN),
        max_symbolic_candidates_eval=int(MAX_SYMBOLIC_CANDIDATES_EVAL),
        max_symbolic_candidates_infer=int(MAX_SYMBOLIC_CANDIDATES_INFER),
        **trajectory_eval_protocol_payload(),
        global_micro_steps=int(global_micro_step),
        global_update_steps=int(global_update_step),
        train_points_total=int(train_points_total),
        train_actions_total=int(train_actions_total),
        train_tokens_total=int(train_tokens_total),
        train_updates_total=int(train_updates_total),
        best_top1=float(best_top1 if best_top1 >= 0.0 else 0.0),
        best_dir=str(best_dir or ""),
        test_top1_accuracy=float(final_test_metrics.get("top1_accuracy", 0.0)),
        test_macro_f1=float(final_test_metrics.get("macro_f1", 0.0)),
        test_kind_top1_accuracy=float(final_test_metrics.get("kind_top1_accuracy", 0.0)),
        test_trajectory_accuracy=float(final_test_traj_metrics.get("trajectory_accuracy", 0.0)),
        test_semantic_equivalence_accuracy=float(final_test_traj_metrics.get("semantic_equivalence_accuracy", 0.0)),
        test_semantic_signature_f1=float(final_test_traj_metrics.get("semantic_signature_f1", 0.0)),
        test_semantic_signature_precision=float(final_test_traj_metrics.get("semantic_signature_precision", 0.0)),
        test_semantic_signature_recall=float(final_test_traj_metrics.get("semantic_signature_recall", 0.0)),
        test_well_formedness_rate=float(final_test_traj_metrics.get("well_formedness_rate", 0.0)),
        test_gold_replay_success_rate=float(final_test_traj_metrics.get("gold_replay_success_rate", 0.0)),
        test_gold_replay_failures=float(final_test_traj_metrics.get("gold_replay_failures", 0.0)),
        test_decode_complete_rate=float(final_test_traj_metrics.get("decode_complete_rate", 0.0)),
        test_decode_emergency_cap_rate=float(final_test_traj_metrics.get("decode_emergency_cap_rate", 0.0)),
        test_avg_pruned_revisits=float(final_test_traj_metrics.get("avg_pruned_revisits", 0.0)),
    )
    write_run_manifest(
        RUN,
        "sft",
        finished_at=datetime.now().isoformat(),
        duration_sec=duration_sec,
        best_dir=str(best_dir or ""),
        best_top1=float(best_top1 if best_top1 >= 0.0 else 0.0),
        compute_summary=compute_summary,
    )
    write_run_status(RUN, stage="done", best_dir=best_dir, best_top1=float(best_top1))
    try:
        write_multi_seed_summary(
            run_dir=RUN,
            stage_root=SFT_CKPT_ROOT,
            stage="sft",
            primary_metric_key="test_top1_accuracy",
        )
    except Exception as exc:
        log_info(f"[warn] failed to write multi_seed_summary for SFT: {type(exc).__name__}: {exc}")

    wandb.finish()
    return {"run_dir": RUN, "best_dir": best_dir}


# ================================================================
# GRPO (generic: sample 1 action per state)
# ================================================================
def train_grpo(
    ref_dir: str,
    dataset: str = DATASET_PMB,
    update_mode: str = RLCFG.update_mode,
    max_examples: int = 0,
    epochs: int = 0,
    group_size: int = 0,
    shared_cache_key: str = "",
    dev_bytes: bytes = b"",
    test_bytes: bytes = b"",
):
    require_training_deps()
    set_seed(SEED)
    run_started_at = time.time()
    os.makedirs(GRPO_CKPT_ROOT, exist_ok=True)
    RUN = make_run_dir(GRPO_CKPT_ROOT, "grpo_run")
    os.makedirs(RUN, exist_ok=True)
    write_run_manifest(
        RUN,
        "grpo",
        dataset=str(dataset),
        update_mode=str(update_mode),
        max_examples=int(max_examples),
        group_size=int(group_size),
        ref_dir=str(ref_dir or ""),
        requested_shared_cache_key=str(shared_cache_key or "").strip(),
        **trajectory_eval_protocol_payload(),
    )
    write_run_status(
        RUN,
        stage="initializing",
        dataset=dataset,
        update_mode=update_mode,
        max_examples=int(max_examples),
        shared_cache_key=str(shared_cache_key or "").strip(),
    )
    log_info(
        f"[GRPO] init dataset={dataset} mode={update_mode} max_examples={max_examples} "
        f"shared_cache_key={str(shared_cache_key or '').strip() or 'auto'} run_dir={RUN}"
    )

    provider = build_provider_for_dataset(dataset)
    encoder = PromptEncoder()
    engine = RolloutEngine(provider, encoder)

    write_run_status(RUN, stage="parsing_examples")
    log_info("[GRPO] loading optional raw dev/test examples for trajectory eval...")
    dv_ex, te_ex = maybe_load_eval_examples_from_paths(
        provider=provider,
        dataset=dataset,
        max_examples=max_examples,
        dev_bytes=dev_bytes,
        test_bytes=test_bytes,
    )
    grpo_epochs = epochs if epochs > 0 else RLCFG.epochs
    grpo_group_size = group_size if group_size > 0 else RLCFG.group_size
    log_info(
        f"[GRPO] parsed examples train=(from_cache) dev/test={len(dv_ex)}/{len(te_ex)} "
        f"epochs={grpo_epochs} group_size={grpo_group_size}"
    )
    hf_tok = (os.environ.get("HF_TOKEN") or HF_TOKEN or "").strip()
    write_run_status(
        RUN,
        stage="hf_preflight",
        base_model=BASE_MODEL,
        hf_token_present=bool(hf_tok),
    )
    log_info(f"[GRPO] hf preflight model={BASE_MODEL} token_present={bool(hf_tok)}")
    preflight = hf_model_preflight(BASE_MODEL)
    log_info(
        f"[GRPO] hf preflight ok={preflight.get('ok')} "
        f"private={preflight.get('private')} sha={preflight.get('sha', '')} "
        f"err={preflight.get('error', '')}"
    )
    write_run_status(RUN, stage="hf_preflight_done", hf_preflight=preflight)
    write_run_manifest(RUN, "grpo", hf_preflight=preflight)

    fastpath = qwen_fast_path_preflight()
    log_info(
        "[GRPO] qwen fast-path preflight "
        f"cuda={fastpath.get('torch_cuda')} fla={fastpath.get('fla_available')} "
        f"causal_conv1d={fastpath.get('causal_conv1d_available')} "
        f"ready={fastpath.get('fast_path_available')} "
        f"full_ready={fastpath.get('full_fast_path_available')} "
        f"transformers={fastpath.get('transformers_version', '')} "
        f"versions={fastpath.get('package_versions')} "
        f"imports={fastpath.get('import_probes')} "
        f"rec={fastpath.get('recommendation', '')} "
        f"err={fastpath.get('error', '')}"
    )
    write_run_status(RUN, stage="qwen_fastpath_preflight_done", qwen_fastpath=fastpath)
    write_run_manifest(RUN, "grpo", qwen_fastpath=fastpath)
    if env_flag("STRICT_QWEN_FAST_PATH", default=False) and not bool(fastpath.get("fast_path_available")):
        raise RuntimeError(
            "Qwen fast path is unavailable. Install/enable `fla` "
            "or unset STRICT_QWEN_FAST_PATH."
        )

    sft_cache_disabled = env_flag("DISABLE_SFT_DATASET_CACHE", default=False)
    if sft_cache_disabled:
        raise RuntimeError(
            "[GRPO] DISABLE_SFT_DATASET_CACHE=1 is not supported in training mode now. "
            "Build cache first, then train from cache."
        )

    build_cache_cmd = (
        f"python -m src.lambda_DRT --cmd build_cache --dataset {dataset}"
        + (f" --sft-max-examples {max_examples}" if max_examples > 0 else "")
    )

    shared_cache = resolve_shared_point_cache_record_for_training(
        dataset=dataset,
        max_examples=max_examples,
        shared_cache_key=shared_cache_key,
    )
    ensure_local_data_matches_shared_cache(
        dataset=dataset,
        max_examples=max_examples,
        shared_cache=shared_cache,
        context="GRPO",
    )
    if env_flag("CHECK_CACHE_REQUIRE_NO_ZERO_GOLD", default=True):
        ensure_no_zero_gold_rows(dict(shared_cache.get("paths", {}) or {}), context="GRPO")
    log_info(f"[GRPO] shared cache resolved: {format_shared_cache_summary(shared_cache)}")
    shared_payload = dict(shared_cache.get("payload", {}) or {})
    if require_grpo_ref_cache_match():
        ref_cache_key = _checkpoint_shared_cache_key(str(ref_dir or ""))
        expected_ref_cache_key = str(shared_cache.get("cache_key", ""))
        if ref_cache_key and ref_cache_key != expected_ref_cache_key:
            raise RuntimeError(
                "[GRPO] SFT reference checkpoint was trained on a different shared cache: "
                f"ref_shared_cache_key={ref_cache_key} expected={expected_ref_cache_key}. "
                "Pass a matching --ref-best-dir or set GRPO_REF_REQUIRE_CACHE_MATCH=0 only for diagnostic runs."
            )
        if not ref_cache_key:
            raise RuntimeError(
                "[GRPO] cannot verify the SFT reference checkpoint shared cache key from "
                f"ref_dir={ref_dir!r}. Set GRPO_REF_REQUIRE_CACHE_MATCH=0 only for diagnostic runs."
            )
    write_run_manifest(
        RUN,
        "grpo",
        shared_cache_key=str(shared_cache.get("cache_key", "")),
        shared_payload=shared_payload,
    )

    sft_cache_key, sft_cache_payload = build_sft_dataset_cache_key_from_shared_payload(shared_payload)
    sft_cache_dir = sft_dataset_cache_dir(sft_cache_key)
    sft_cache_meta_path = os.path.join(sft_cache_dir, "meta.json")
    sft_cache_train_path = sft_dataset_cache_split_path(sft_cache_dir, "train")
    sft_cache_dev_path = sft_dataset_cache_split_path(sft_cache_dir, "dev")
    sft_cache_test_path = sft_dataset_cache_split_path(sft_cache_dir, "test")
    log_info(
        f"[GRPO] eval-dataset cache key={sft_cache_key} shared_cache_key={shared_cache.get('cache_key', '')} "
        f"disabled={sft_cache_disabled} cache_dir={sft_cache_dir}"
    )
    if not (
        os.path.exists(sft_cache_meta_path)
        and os.path.exists(sft_cache_train_path)
        and os.path.exists(sft_cache_dev_path)
        and os.path.exists(sft_cache_test_path)
    ):
        raise FileNotFoundError(
            "[GRPO] Required SFT eval cache is missing.\n"
            f"Missing one of: {[sft_cache_meta_path, sft_cache_train_path, sft_cache_dev_path, sft_cache_test_path]}\n"
            "Please build cache first:\n"
            f"{build_cache_cmd}"
        )
    validate_sft_dataset_cache_hit(
        meta_path=sft_cache_meta_path,
        cache_key=sft_cache_key,
        cache_payload=sft_cache_payload,
        shared_cache_key=str(shared_cache.get("cache_key", "")),
        train_path=sft_cache_train_path,
        dev_path=sft_cache_dev_path,
        test_path=sft_cache_test_path,
        context="[GRPO] SFT eval cache",
    )

    grpo_cache_key, grpo_cache_payload = build_grpo_dataset_cache_key_from_shared_payload(shared_payload)
    grpo_cache_dir = grpo_dataset_cache_dir(grpo_cache_key)
    grpo_cache_meta_path = os.path.join(grpo_cache_dir, "meta.json")
    grpo_cache_points_path = grpo_dataset_cache_points_path(grpo_cache_dir)
    log_info(
        f"[GRPO] train-point cache key={grpo_cache_key} cache_dir={grpo_cache_dir}"
    )
    if not (os.path.exists(grpo_cache_meta_path) and os.path.exists(grpo_cache_points_path)):
        raise FileNotFoundError(
            "[GRPO] Required GRPO train-point cache is missing.\n"
            f"Missing one of: {[grpo_cache_meta_path, grpo_cache_points_path]}\n"
            "Please build cache first:\n"
            f"{build_cache_cmd}"
        )
    validate_grpo_dataset_cache_hit(
        meta_path=grpo_cache_meta_path,
        cache_key=grpo_cache_key,
        cache_payload=grpo_cache_payload,
        shared_cache_key=str(shared_cache.get("cache_key", "")),
        points_path=grpo_cache_points_path,
        context="[GRPO] train-point cache",
    )

    mode = str(update_mode or RLCFG.update_mode).strip().lower()
    if mode not in {"sample", "expectation"}:
        raise ValueError(f"update_mode must be 'sample' or 'expectation', got {update_mode!r}")
    effective_kl_coef = RLCFG.kl_coef if mode == "sample" else 0.0
    if mode == "expectation" and RLCFG.kl_coef > 0.0:
        print(f"[GRPO] update_mode=expectation -> force kl_coef=0.0 (configured={RLCFG.kl_coef})")

    write_run_status(
        RUN,
        stage="loading_cached_grpo_points",
        grpo_cache_key=grpo_cache_key,
        grpo_cache_dir=grpo_cache_dir,
    )
    log_info("[GRPO] loading prebuilt GRPO train-point cache...")
    try:
        train_points_ds = Dataset.from_json(grpo_cache_points_path)
    except Exception as exc:
        raise RuntimeError(
            f"[GRPO] Failed to load GRPO train-point cache (key={grpo_cache_key}) from {grpo_cache_dir}: "
            f"{type(exc).__name__}: {exc}\n"
            "Rebuild cache first with:\n"
            f"{build_cache_cmd}"
        ) from exc
    if len(train_points_ds) == 0:
        raise RuntimeError(
            f"[GRPO] GRPO train-point cache is empty (key={grpo_cache_key}). "
            f"Rebuild cache first with:\n{build_cache_cmd}"
        )
    grpo_cache_meta = _read_json_file(grpo_cache_meta_path)
    log_info(f"[GRPO] train-point cache rows={len(train_points_ds)}")
    log_info(
        f"[GRPO] train truncation_rate(sampled actions)="
        f"{estimate_grouped_truncation_rate(train_points_ds):.2%} max_len={MAX_LEN}"
    )

    # Tokenizer
    write_run_status(RUN, stage="loading_tokenizer")
    log_info(f"[GRPO] loading tokenizer: {BASE_MODEL}")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True, **hf_auth_kwargs())
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    added_action_tokens = add_action_tokens_to_tokenizer(tokenizer)

    # --- Build a "state-batch" loader (each item contains one state and its K actions) ---
    pad_id = int(tokenizer.pad_token_id or 0)

    def rl_collate(items: List[Dict[str, Any]]):
        """
        items: list of pre-tokenized rows
        returns:
          enc: {"input_ids": (B*Kmax, T), "attention_mask": (B*Kmax, T)}
          mask: (B, Kmax) valid-action mask
          gold_mask: (B, Kmax)
          semantic_pref: (B, Kmax) semantic preference scores
          backtrack_cost: (B, Kmax) expected rollback cost for this action
          aids: action ids for logging/debug
        """
        B = len(items)
        Kmax = max(len(x["input_ids"]) for x in items)
        Tmax = max(max(len(seq) for seq in x["input_ids"]) for x in items)

        input_ids = torch.full((B * Kmax, Tmax), fill_value=pad_id, dtype=torch.long)
        attention_mask = torch.zeros((B * Kmax, Tmax), dtype=torch.long)
        mask = torch.zeros((B, Kmax), dtype=torch.bool)
        gold_mask = torch.zeros((B, Kmax), dtype=torch.bool)
        semantic_pref = torch.zeros((B, Kmax), dtype=torch.float32)
        backtrack_cost = torch.zeros((B, Kmax), dtype=torch.float32)
        aids: List[List[str]] = []

        flat_idx = 0
        for i, row in enumerate(items):
            k = len(row["input_ids"])
            row_aids: List[str] = []
            for j in range(Kmax):
                if j < k:
                    seq = row["input_ids"][j]
                    att = row["attention_mask"][j]
                    L = len(seq)
                    input_ids[flat_idx, :L] = torch.tensor(seq, dtype=torch.long)
                    attention_mask[flat_idx, :L] = torch.tensor(att, dtype=torch.long)
                    mask[i, j] = True
                    gold_mask[i, j] = bool(row["gold_mask"][j])
                    semantic_pref[i, j] = float(row["semantic_pref"][j])
                    backtrack_cost[i, j] = float(row["backtrack_cost"][j])
                    row_aids.append(str(row["aids"][j]))
                else:
                    row_aids.append("PAD")
                flat_idx += 1
            aids.append(row_aids)

        enc = {"input_ids": input_ids, "attention_mask": attention_mask}
        return enc, mask, gold_mask, semantic_pref, backtrack_cost, aids

    rl_batch_sampler: Optional[GroupedPointBatchSampler] = None
    grpo_dev_batch_sampler: Optional[GroupedPointBatchSampler] = None
    grpo_test_batch_sampler: Optional[GroupedPointBatchSampler] = None
    if GRPO_LENGTH_AWARE_BATCHING:
        rl_batch_sampler = GroupedPointBatchSampler(
            train_points_ds,
            grpo_group_size,
            shuffle=True,
            bucket_mult=GRPO_BUCKET_MULT,
            seed=SEED,
            drop_last=True,
        )
        rl_desc = rl_batch_sampler.describe()
        log_info(
            f"[GRPO] length-aware batching enabled bucket_mult={GRPO_BUCKET_MULT} "
            f"train_points={int(rl_desc['points'])} "
            f"actions/point~{rl_desc['actions_mean']:.2f} "
            f"max_seq_len/point~{rl_desc['max_seq_len_mean']:.1f} "
            f"tokens/point~{rl_desc['tokens_mean']:.1f}"
        )

    if rl_batch_sampler is not None:
        rl_loader = DataLoader(
            train_points_ds,
            batch_sampler=rl_batch_sampler,
            collate_fn=rl_collate,
        )
    else:
        rl_loader = DataLoader(
            train_points_ds,
            batch_size=grpo_group_size,
            shuffle=True,
            collate_fn=rl_collate,
            drop_last=True,
        )
    require_nonempty_loader(rl_loader, context="GRPO train")
    log_info(f"[GRPO] pretokenized states={len(train_points_ds)} train_batches={len(rl_loader)}")

    # Dev/test loaders: strict cache-only (never rebuild on GPU).
    dv_ds: Dataset
    te_ds: Dataset
    write_run_status(
        RUN,
        stage="loading_cached_eval_splits",
        sft_cache_key=sft_cache_key,
        sft_cache_dir=sft_cache_dir,
    )
    log_info("[GRPO] loading cached eval splits from SFT dataset cache...")
    try:
        dv_ds = Dataset.from_json(sft_cache_dev_path)
        te_ds = Dataset.from_json(sft_cache_test_path)
    except Exception as exc:
        raise RuntimeError(
            f"[GRPO] Failed to load SFT eval cache (key={sft_cache_key}) from {sft_cache_dir}: "
            f"{type(exc).__name__}: {exc}\n"
            "Rebuild cache first with:\n"
            f"{build_cache_cmd}"
        ) from exc
    log_info(f"[GRPO] eval cache points dev/test={len(dv_ds)}/{len(te_ds)}")
    log_info(
        f"[GRPO] eval truncation_rate(sampled actions) dev/test="
        f"{estimate_grouped_truncation_rate(dv_ds):.2%}/"
        f"{estimate_grouped_truncation_rate(te_ds):.2%} max_len={MAX_LEN}"
    )

    dv_ds = maybe_sample_eval_point_dataset(
        dv_ds,
        DEV_DECISION_EVAL_MAX_POINTS,
        EVAL_SUBSET_SEED + 23,
        "GRPO DEV decision-eval",
    )
    te_ds = maybe_sample_eval_point_dataset(
        te_ds,
        TEST_DECISION_EVAL_MAX_POINTS,
        EVAL_SUBSET_SEED + 29,
        "GRPO TEST decision-eval",
    )
    write_data_manifest(
        RUN,
        dataset=str(dataset),
        stage="grpo",
        shared_cache_key=str(shared_cache.get("cache_key", "")),
        shared_payload=shared_payload,
        sft_cache_key=str(sft_cache_key),
        grpo_cache_key=str(grpo_cache_key),
        cache_paths={
            "grpo_train_points": str(grpo_cache_points_path),
            "sft_dev_points": str(sft_cache_dev_path),
            "sft_test_points": str(sft_cache_test_path),
        },
        cache_rows={
            "grpo_train_points": int(len(train_points_ds)),
            "dev_points": int(len(dv_ds)),
            "test_points": int(len(te_ds)),
        },
        cache_meta={
            "grpo": grpo_cache_meta,
            "sft": _read_json_file(sft_cache_meta_path),
        },
        eval_examples={
            "dev": int(len(dv_ex)),
            "test": int(len(te_ex)),
        },
        eval_limits={
            "dev_decision_eval_max_points": int(DEV_DECISION_EVAL_MAX_POINTS),
            "test_decision_eval_max_points": int(TEST_DECISION_EVAL_MAX_POINTS),
            "dev_traj_eval_max_examples": int(DEV_TRAJ_EVAL_MAX_EXAMPLES),
            "test_traj_eval_max_examples": int(TEST_TRAJ_EVAL_MAX_EXAMPLES),
            "eval_subset_seed": int(EVAL_SUBSET_SEED),
        },
    )

    if GRPO_LENGTH_AWARE_BATCHING:
        grpo_dev_batch_sampler = GroupedPointBatchSampler(
            dv_ds,
            SFT_EVAL_BATCH,
            shuffle=False,
            bucket_mult=GRPO_BUCKET_MULT,
            seed=SEED,
        )
        grpo_test_batch_sampler = GroupedPointBatchSampler(
            te_ds,
            SFT_EVAL_BATCH,
            shuffle=False,
            bucket_mult=GRPO_BUCKET_MULT,
            seed=SEED,
        )

    if grpo_dev_batch_sampler is not None:
        dev_loader = DataLoader(
            dv_ds,
            batch_sampler=grpo_dev_batch_sampler,
            collate_fn=collate_grouped_scorer_points(tokenizer),
        )
        test_loader = DataLoader(
            te_ds,
            batch_sampler=grpo_test_batch_sampler,
            collate_fn=collate_grouped_scorer_points(tokenizer),
        )
    else:
        dev_loader = DataLoader(
            dv_ds,
            batch_size=SFT_EVAL_BATCH,
            shuffle=False,
            collate_fn=collate_grouped_scorer_points(tokenizer),
        )
        test_loader = DataLoader(
            te_ds,
            batch_size=SFT_EVAL_BATCH,
            shuffle=False,
            collate_fn=collate_grouped_scorer_points(tokenizer),
        )
    require_nonempty_loader(dev_loader, context="GRPO dev eval")
    require_nonempty_loader(test_loader, context="GRPO test eval")

    wandb.init(
        project=WANDB_PROJECT,
        entity=WANDB_ENTITY,
        name=f"grpo_{_safe_name_part(os.environ.get('EXPERIMENT_TAG', ''), default='run')}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}",
        mode=resolve_wandb_mode(),
        config={
            "task": provider.name,
            "stage": provider.name,
            "dataset": dataset,
            "update_mode": mode,
            "model": BASE_MODEL,
            "epochs": grpo_epochs,
            "group_size": grpo_group_size,
            "eval_batch": SFT_EVAL_BATCH,
            "wandb_log_every_steps": GRPO_WANDB_LOG_EVERY_STEPS,
            "lr": RLCFG.lr,
            "kl_coef": effective_kl_coef,
            "conf_coef": RLCFG.conf_coef,
            "semantic_coef": RLCFG.semantic_coef,
            "sft_anchor_coef": RLCFG.sft_anchor_coef,
            "entropy_coef": RLCFG.entropy_coef,
            "backtrack_coef": RLCFG.backtrack_coef,
            "backtrack_forward_cost": RLCFG.backtrack_forward_cost,
            "backtrack_lambda_cost": RLCFG.backtrack_lambda_cost,
            "decode_backtracking_enabled": bool(BacktrackCFG.enabled),
            "decode_backtrack_allow_forward": bool(BacktrackCFG.allow_forward),
            "decode_backtrack_allow_lambda": bool(BacktrackCFG.allow_lambda),
            "decode_backtrack_branch_width": int(BacktrackCFG.branch_width),
            "decode_backtrack_max_total": int(BacktrackCFG.max_backtracks_total),
            **trajectory_eval_protocol_payload(),
            "qlora": True,
            "max_symbolic_candidates": MAX_SYMBOLIC_CANDIDATES_TRAIN,
            "max_symbolic_candidates_train": MAX_SYMBOLIC_CANDIDATES_TRAIN,
            "max_symbolic_candidates_eval": MAX_SYMBOLIC_CANDIDATES_EVAL,
            "max_symbolic_candidates_infer": MAX_SYMBOLIC_CANDIDATES_INFER,
            "infer_score_chunk_size": INFER_SCORE_CHUNK_SIZE,
            "shared_cache_key": str(shared_cache.get("cache_key", "")),
            "shared_cache_train_sha256": str(shared_payload.get("train_sha256", "")),
            "shared_cache_dev_sha256": str(shared_payload.get("dev_sha256", "")),
            "shared_cache_test_sha256": str(shared_payload.get("test_sha256", "")),
            "train_examples": int((grpo_cache_meta.get("examples", {}) or {}).get("train", 0)),
            "train_points": len(train_points_ds),
            "dev_examples": len(dv_ex),
            "test_examples": len(te_ex),
            "dev_eval_points": len(dv_ds),
            "test_eval_points": len(te_ds),
            "dev_traj_eval_examples": int(
                min(len(dv_ex), DEV_TRAJ_EVAL_MAX_EXAMPLES) if DEV_TRAJ_EVAL_MAX_EXAMPLES > 0 else len(dv_ex)
            ),
            "test_traj_eval_examples": int(
                min(len(te_ex), TEST_TRAJ_EVAL_MAX_EXAMPLES) if TEST_TRAJ_EVAL_MAX_EXAMPLES > 0 else len(te_ex)
            ),
            "length_aware_batching": bool(GRPO_LENGTH_AWARE_BATCHING),
            "batch_bucket_mult": int(GRPO_BUCKET_MULT),
        },
    )
    append_metric_history(
        RUN,
        "grpo_run_config",
        dataset=dataset,
        model=BASE_MODEL,
        epochs=int(grpo_epochs),
        group_size=int(grpo_group_size),
        eval_batch=int(SFT_EVAL_BATCH),
        train_examples=int((grpo_cache_meta.get("examples", {}) or {}).get("train", 0)),
        train_points=int(len(train_points_ds)),
        dev_examples=int(len(dv_ex)),
        test_examples=int(len(te_ex)),
        dev_eval_points=int(len(dv_ds)),
        test_eval_points=int(len(te_ds)),
        update_mode=str(mode),
        shared_cache_key=str(shared_cache.get("cache_key", "")),
    )

    device = require_cuda_device("GRPO")

    # Build shared backbone for GRPO
    write_run_status(RUN, stage="loading_model", base_model=BASE_MODEL)
    log_info(f"[GRPO] loading model: {BASE_MODEL}")
    backbone = load_text_backbone_for_scoring()
    backbone.config.use_cache = False
    use_gc = env_flag("ENABLE_GRADIENT_CHECKPOINTING", default=True)
    try:
        if use_gc:
            backbone.gradient_checkpointing_enable()
        else:
            backbone.gradient_checkpointing_disable()
    except Exception:
        pass
    try:
        backbone = prepare_model_for_kbit_training(backbone, use_gradient_checkpointing=use_gc)
    except Exception:
        pass
    maybe_resize_token_embeddings(backbone, tokenizer, added_action_tokens)

    class SharedScorer(nn.Module):
        def __init__(self, base):
            super().__init__()
            self.base = base
            hidden = resolve_model_hidden_size(base)
            self.scorer = nn.Linear(hidden * 2, 1)
            base_param = next(self.base.parameters())
            self.scorer = self.scorer.to(device=base_param.device, dtype=torch.float32)
            self.config = base.config

        def forward(self, input_ids=None, attention_mask=None, **kwargs):
            device = next(self.parameters()).device
            if device.type == "cuda":
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    out = self.base(input_ids=input_ids, attention_mask=attention_mask, **kwargs)
                    h = out.last_hidden_state
                    cls = h[:, 0, :]
                    mask = attention_mask.unsqueeze(-1)
                    masked = h * mask
                    lengths = mask.sum(dim=1).clamp(min=1)
                    mean = masked.sum(dim=1) / lengths
            else:
                out = self.base(input_ids=input_ids, attention_mask=attention_mask, **kwargs)
                h = out.last_hidden_state
                cls = h[:, 0, :]
                mask = attention_mask.unsqueeze(-1)
                masked = h * mask
                lengths = mask.sum(dim=1).clamp(min=1)
                mean = masked.sum(dim=1) / lengths
            pooled = torch.cat([cls, mean], dim=-1)
            pooled = pooled.to(dtype=self.scorer.weight.dtype)
            score = self.scorer(pooled).squeeze(-1)
            if score.dtype != self.scorer.weight.dtype:
                score = score.to(dtype=self.scorer.weight.dtype)
            return {"score": score}

    shared = SharedScorer(backbone)
    model = get_peft_model(shared, LORA_CFG)
    if get_model_device(model).type != "cuda":
        model = model.to(device)

    # Load SFT adapter as "ref"
    if not ref_dir or ref_dir == "BASE":
        raise RuntimeError("[GRPO] You must provide a valid SFT checkpoint directory as ref_dir.")
    adapter_root = os.path.join(ref_dir, "adapters")
    adapter_dir = resolve_adapter_checkpoint_dir(
        adapter_root,
        preferred_adapter="policy",
        prefer_named_subdir=True,
    )

    log_info(f"[GRPO] loading ref adapter from {adapter_dir}")
    load_adapter_compat(model, adapter_dir, adapter_name="ref", is_trainable=False)

    log_info(f"[GRPO] loading policy adapter from {adapter_dir}")
    load_adapter_compat(model, adapter_dir, adapter_name="policy", is_trainable=True)
    copied = copy_adapter_weights(model, "ref", "policy")
    log_info(
        "[GRPO] initialized policy from ref "
        f"(lora_layers={copied['lora_layers']} modules_to_save={copied['modules_to_save']})"
    )
    if int(copied.get("lora_layers", 0)) <= 0:
        raise RuntimeError(
            "[GRPO] failed to copy any LoRA layers from ref to policy. "
            "Check the SFT adapter checkpoint and PEFT adapter names."
        )
    if int(copied.get("modules_to_save", 0)) <= 0:
        raise RuntimeError(
            "[GRPO] failed to copy modules_to_save from ref to policy. "
            "The scalar scorer head would not be initialized from SFT."
        )

    # Freeze everything first; then explicitly unfreeze the policy adapter.
    for p in model.parameters():
        p.requires_grad = False

    # Freeze ref, train policy
    for module in model.modules():
        if isinstance(module, LoraLayer):
            if "default" in module.lora_A:
                module.lora_A["default"].weight.requires_grad = False
                module.lora_B["default"].weight.requires_grad = False
            if "ref" in module.lora_A:
                module.lora_A["ref"].weight.requires_grad = False
                module.lora_B["ref"].weight.requires_grad = False
            if "policy" in module.lora_A:
                module.lora_A["policy"].weight.requires_grad = True
                module.lora_B["policy"].weight.requires_grad = True

    # modules_to_save entries are adapter-scoped; only keep the policy copy trainable.
    for name, p in model.named_parameters():
        if "modules_to_save.policy" in name:
            p.requires_grad = True

    model.set_adapter("policy")
    optim = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=RLCFG.lr)

    write_run_status(RUN, stage="training", epochs=grpo_epochs, train_batches=len(rl_loader))
    log_info(f"[GRPO] start training epochs={grpo_epochs}")

    from tqdm.auto import tqdm

    best_dev_top1 = -1.0
    best_dir = None
    global_grpo_step = 0
    train_states_total = 0
    train_valid_actions_total = 0
    train_batches_total = 0
    final_test_metrics: Dict[str, float] = {}
    final_test_traj_metrics: Dict[str, float] = {}

    for ep in range(1, grpo_epochs + 1):
        write_run_status(RUN, stage="training_epoch", epoch=ep, epochs=grpo_epochs)
        epoch_t0 = time.time()
        epoch_batches = 0
        epoch_states = 0
        epoch_valid_actions = 0
        epoch_loss_sum = 0.0
        epoch_base_loss_sum = 0.0
        epoch_entropy_sum = 0.0
        epoch_acc_sum = 0.0
        epoch_sem_adv_sum = 0.0
        epoch_bt_sum = 0.0
        epoch_reward_sum = 0.0
        epoch_conf_sum = 0.0
        epoch_kl_sum = 0.0
        epoch_kl_loss_sum = 0.0

        model.train()
        if rl_batch_sampler is not None:
            rl_batch_sampler.set_epoch(ep)
        pbar = tqdm(rl_loader, desc=f"[GRPO] epoch {ep}", dynamic_ncols=True, leave=False)

        for enc, mask, gold_mask, semantic_pref, backtrack_cost, aids in pbar:
            step_t0 = time.time()
            # enc corresponds to (B*Kmax) flattened
            input_ids = enc["input_ids"].to(device, non_blocking=True)
            attention_mask = enc["attention_mask"].to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            gold_mask = gold_mask.to(device, non_blocking=True)
            semantic_pref = semantic_pref.to(device, non_blocking=True)
            backtrack_cost = backtrack_cost.to(device, non_blocking=True)

            B, Kmax = mask.shape

            # ---- forward policy scores ----
            model.set_adapter("policy")
            out = model(input_ids=input_ids, attention_mask=attention_mask)
            scores_flat = out["score"]                       # (B*Kmax,)
            scores = scores_flat.view(B, Kmax)               # (B, Kmax)

            # mask padding actions
            neg_inf = torch.tensor(-1e9, device=device, dtype=scores.dtype)
            scores_masked = torch.where(mask, scores, neg_inf)

            # policy distribution over actions per state
            logp = torch.log_softmax(scores_masked, dim=-1)  # (B, Kmax)
            probs = torch.softmax(scores_masked, dim=-1)      # (B, Kmax)

            legal_counts = mask.float().sum(dim=-1).clamp(min=1.0)
            semantic_baseline = (semantic_pref * mask.float()).sum(dim=-1) / legal_counts
            confidence = (probs * gold_mask.float()).sum(dim=-1).clamp(0.0, 1.0)
            wrong_mask = ((~gold_mask) & mask).float()
            sft_anchor_loss = compute_grouped_sft_loss(scores_flat, mask, gold_mask)["loss"]
            kl = torch.zeros((B,), device=device, dtype=probs.dtype)
            kl_loss = torch.zeros((), device=device, dtype=probs.dtype)

            if mode == "expectation":
                expected_sem = (probs * semantic_pref).sum(dim=-1)
                semantic_advantage = expected_sem - semantic_baseline
                expected_backtrack = (probs * wrong_mask * backtrack_cost).sum(dim=-1)
                reward_state = (
                    confidence
                    + RLCFG.conf_coef * (confidence - 0.5)
                    + RLCFG.semantic_coef * semantic_advantage
                    - RLCFG.backtrack_coef * expected_backtrack
                )
                dist = torch.distributions.Categorical(probs=probs)
                entropy = dist.entropy().mean()
                base_loss = -reward_state.mean() - RLCFG.entropy_coef * entropy
                anchor_loss = RLCFG.sft_anchor_coef * sft_anchor_loss
                correct = confidence
                loss = base_loss + anchor_loss
            else:
                # sample one action per state (stochastic PG)
                dist = torch.distributions.Categorical(probs=probs)
                chosen = dist.sample()                            # (B,)
                chosen_logp = dist.log_prob(chosen)               # (B,)
                batch_ids = torch.arange(B, device=device)
                correct = gold_mask[batch_ids, chosen].float()
                action_correct = gold_mask.float()
                action_semantic_advantage = semantic_pref - semantic_baseline.unsqueeze(-1)
                action_backtrack = backtrack_cost * (1.0 - action_correct)
                action_reward = (
                    action_correct
                    + RLCFG.semantic_coef * action_semantic_advantage
                    - RLCFG.backtrack_coef * action_backtrack
                )
                semantic_advantage = action_semantic_advantage[batch_ids, chosen]
                chosen_backtrack = action_backtrack[batch_ids, chosen]
                chosen_reward = action_reward[batch_ids, chosen]
                expected_action_reward = (probs.detach() * action_reward).sum(dim=-1)
                adv = chosen_reward - expected_action_reward
                if B > 1:
                    adv_std = adv.std(unbiased=False)
                    if float(adv_std.detach().cpu().item()) > 1e-6:
                        adv = adv / (adv_std + 1e-6)
                adv = adv.clamp(-2.0, 2.0)
                pg_loss = -(adv.detach() * chosen_logp).mean()
                entropy = dist.entropy().mean()
                conf_loss = -RLCFG.conf_coef * (confidence - 0.5).mean()
                base_loss = pg_loss + conf_loss - RLCFG.entropy_coef * entropy
                anchor_loss = RLCFG.sft_anchor_coef * sft_anchor_loss
                reward = chosen_reward + RLCFG.conf_coef * (confidence - 0.5)

                # ---- KL(policy || ref); only in sample mode ----
                if effective_kl_coef > 0.0:
                    with torch.no_grad():
                        model.set_adapter("ref")
                        ref_out = model(input_ids=input_ids, attention_mask=attention_mask)
                        ref_scores = ref_out["score"].view(B, Kmax)
                        ref_scores_masked = torch.where(mask, ref_scores, neg_inf)
                        ref_logp = torch.log_softmax(ref_scores_masked, dim=-1)

                    model.set_adapter("policy")
                    # KL per state: sum p * (logp - ref_logp)
                    kl = torch.sum(torch.exp(logp) * (logp - ref_logp), dim=-1)  # (B,)
                    kl_loss = kl.mean() * effective_kl_coef
                    loss = base_loss + anchor_loss + kl_loss
                else:
                    loss = base_loss + anchor_loss

            optim.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
            optim.step()
            global_grpo_step += 1

            loss_value = float(loss.detach().cpu().item())
            base_loss_value = float(base_loss.detach().cpu().item())
            entropy_value = float(entropy.detach().cpu().item())
            sft_anchor_value = float(sft_anchor_loss.detach().cpu().item())
            anchor_loss_value = float(anchor_loss.detach().cpu().item())
            acc_value = float(correct.mean().detach().cpu().item())
            sem_adv_value = float(semantic_advantage.mean().detach().cpu().item())
            conf_value = float(confidence.mean().detach().cpu().item())
            legal_mean = float(legal_counts.mean().detach().cpu().item())
            max_prob_mean = float(probs.max(dim=-1).values.mean().detach().cpu().item())
            valid_actions = int(mask.sum().detach().cpu().item())
            score_values = scores_masked.masked_select(mask)
            score_mean = float(score_values.mean().detach().cpu().item()) if score_values.numel() > 0 else 0.0
            score_std = (
                float(score_values.std(unbiased=False).detach().cpu().item())
                if score_values.numel() > 1
                else 0.0
            )
            kl_mean = float(kl.mean().detach().cpu().item()) if kl.numel() > 0 else 0.0
            kl_loss_value = float(kl_loss.detach().cpu().item())
            if mode == "expectation":
                bt_cost_value = float(expected_backtrack.mean().detach().cpu().item())
                reward_value = float(reward_state.mean().detach().cpu().item())
            else:
                bt_cost_value = float(chosen_backtrack.mean().detach().cpu().item())
                reward_value = float(reward.mean().detach().cpu().item())

            epoch_batches += 1
            epoch_states += int(B)
            epoch_valid_actions += int(valid_actions)
            epoch_loss_sum += loss_value
            epoch_base_loss_sum += base_loss_value
            epoch_entropy_sum += entropy_value
            epoch_acc_sum += acc_value
            epoch_sem_adv_sum += sem_adv_value
            epoch_bt_sum += bt_cost_value
            epoch_reward_sum += reward_value
            epoch_conf_sum += conf_value
            epoch_kl_sum += kl_mean
            epoch_kl_loss_sum += kl_loss_value

            should_log_step = (global_grpo_step == 1) or (global_grpo_step % GRPO_WANDB_LOG_EVERY_STEPS == 0)
            if should_log_step:
                step_dt = max(1e-6, time.time() - step_t0)
                grpo_step_payload = {
                    "grpo_train_step/loss": loss_value,
                    "grpo_train_step/base_loss": base_loss_value,
                    "grpo_train_step/sft_anchor_loss": sft_anchor_value,
                    "grpo_train_step/anchor_loss": anchor_loss_value,
                    "grpo_train_step/entropy": entropy_value,
                    "grpo_train_step/accuracy_like": acc_value,
                    "grpo_train_step/confidence_mean": conf_value,
                    "grpo_train_step/semantic_advantage_mean": sem_adv_value,
                    "grpo_train_step/backtrack_cost_mean": bt_cost_value,
                    "grpo_train_step/reward_mean": reward_value,
                    "grpo_train_step/kl_mean": kl_mean,
                    "grpo_train_step/kl_loss": kl_loss_value,
                    "grpo_train_step/grad_norm_preclip": grad_norm,
                    "grpo_train_step/lr": float(optim.param_groups[0]["lr"]),
                    "grpo_train_step/legal_actions_mean": legal_mean,
                    "grpo_train_step/max_prob_mean": max_prob_mean,
                    "grpo_train_step/score_mean": score_mean,
                    "grpo_train_step/score_std": score_std,
                    "grpo_train_step/states": float(B),
                    "grpo_train_step/valid_actions": float(valid_actions),
                    "grpo_train_step/states_per_sec": float(B) / step_dt,
                    "grpo_train_step/actions_per_sec": float(valid_actions) / step_dt,
                    "grpo_train_step/global_step": float(global_grpo_step),
                    "grpo_train_step/epoch": float(ep),
                    "grpo_train_step/rss_gb": float(current_rss_gb()),
                    "grpo_train_step/cuda_allocated_gb": float(current_cuda_allocated_gb()),
                    "grpo_train_step/cuda_reserved_gb": float(current_cuda_reserved_gb()),
                }
                safe_wandb_log(grpo_step_payload)
                append_metric_history(
                    RUN,
                    "grpo_train_step",
                    epoch=int(ep),
                    global_step=int(global_grpo_step),
                    loss=loss_value,
                    base_loss=base_loss_value,
                    sft_anchor_loss=sft_anchor_value,
                    anchor_loss=anchor_loss_value,
                    entropy=entropy_value,
                    accuracy_like=acc_value,
                    confidence_mean=conf_value,
                    semantic_advantage_mean=sem_adv_value,
                    backtrack_cost_mean=bt_cost_value,
                    reward_mean=reward_value,
                    kl_mean=kl_mean,
                    kl_loss=kl_loss_value,
                    grad_norm_preclip=grad_norm,
                    lr=float(optim.param_groups[0]["lr"]),
                    legal_actions_mean=legal_mean,
                    max_prob_mean=max_prob_mean,
                    score_mean=score_mean,
                    score_std=score_std,
                    states=int(B),
                    valid_actions=int(valid_actions),
                    states_per_sec=float(B) / step_dt,
                    actions_per_sec=float(valid_actions) / step_dt,
                    rss_gb=float(current_rss_gb()),
                    cuda_allocated_gb=float(current_cuda_allocated_gb()),
                    cuda_reserved_gb=float(current_cuda_reserved_gb()),
                )

            pbar.set_postfix(
                {
                    "mode": mode,
                    "loss": loss_value,
                    "acc_batch": acc_value,
                    "sem_adv": sem_adv_value,
                    "bt_cost": bt_cost_value,
                }
            )

        epoch_dt = max(1e-6, time.time() - epoch_t0)
        grpo_epoch_payload = {
            "grpo_train_epoch/loss_mean": epoch_loss_sum / max(1.0, float(epoch_batches)),
            "grpo_train_epoch/base_loss_mean": epoch_base_loss_sum / max(1.0, float(epoch_batches)),
            "grpo_train_epoch/entropy_mean": epoch_entropy_sum / max(1.0, float(epoch_batches)),
            "grpo_train_epoch/accuracy_like_mean": epoch_acc_sum / max(1.0, float(epoch_batches)),
            "grpo_train_epoch/confidence_mean": epoch_conf_sum / max(1.0, float(epoch_batches)),
            "grpo_train_epoch/semantic_advantage_mean": epoch_sem_adv_sum / max(1.0, float(epoch_batches)),
            "grpo_train_epoch/backtrack_cost_mean": epoch_bt_sum / max(1.0, float(epoch_batches)),
            "grpo_train_epoch/reward_mean": epoch_reward_sum / max(1.0, float(epoch_batches)),
            "grpo_train_epoch/kl_mean": epoch_kl_sum / max(1.0, float(epoch_batches)),
            "grpo_train_epoch/kl_loss_mean": epoch_kl_loss_sum / max(1.0, float(epoch_batches)),
            "grpo_train_epoch/states": float(epoch_states),
            "grpo_train_epoch/valid_actions": float(epoch_valid_actions),
            "grpo_train_epoch/states_per_sec": float(epoch_states) / epoch_dt,
            "grpo_train_epoch/actions_per_sec": float(epoch_valid_actions) / epoch_dt,
            "grpo_train_epoch/global_step": float(global_grpo_step),
            "grpo_train_epoch/rss_gb": float(current_rss_gb()),
            "grpo_train_epoch/cuda_allocated_gb": float(current_cuda_allocated_gb()),
            "grpo_train_epoch/cuda_reserved_gb": float(current_cuda_reserved_gb()),
            "epoch": float(ep),
        }
        safe_wandb_log(grpo_epoch_payload)
        append_metric_history(
            RUN,
            "grpo_train_epoch",
            epoch=int(ep),
            global_step=int(global_grpo_step),
            loss_mean=epoch_loss_sum / max(1.0, float(epoch_batches)),
            base_loss_mean=epoch_base_loss_sum / max(1.0, float(epoch_batches)),
            entropy_mean=epoch_entropy_sum / max(1.0, float(epoch_batches)),
            accuracy_like_mean=epoch_acc_sum / max(1.0, float(epoch_batches)),
            confidence_mean=epoch_conf_sum / max(1.0, float(epoch_batches)),
            semantic_advantage_mean=epoch_sem_adv_sum / max(1.0, float(epoch_batches)),
            backtrack_cost_mean=epoch_bt_sum / max(1.0, float(epoch_batches)),
            reward_mean=epoch_reward_sum / max(1.0, float(epoch_batches)),
            kl_mean=epoch_kl_sum / max(1.0, float(epoch_batches)),
            kl_loss_mean=epoch_kl_loss_sum / max(1.0, float(epoch_batches)),
            states=int(epoch_states),
            valid_actions=int(epoch_valid_actions),
            states_per_sec=float(epoch_states) / epoch_dt,
            actions_per_sec=float(epoch_valid_actions) / epoch_dt,
            rss_gb=float(current_rss_gb()),
            cuda_allocated_gb=float(current_cuda_allocated_gb()),
            cuda_reserved_gb=float(current_cuda_reserved_gb()),
        )
        train_states_total += int(epoch_states)
        train_valid_actions_total += int(epoch_valid_actions)
        train_batches_total += int(epoch_batches)

        # ---- decision-level dev eval ----
        model.eval()
        model.set_adapter("policy")
        write_run_status(RUN, stage="eval_dev_decision", epoch=ep, epochs=grpo_epochs)
        dev_pred_rows: List[Dict[str, Any]] = []
        dev_metrics = eval_decision_accuracy(
            model,
            dev_loader,
            device=device,
            progress_desc=f"[GRPO] epoch {ep} DEV decision eval",
            prediction_rows_out=dev_pred_rows,
        )
        write_run_status(RUN, stage="eval_dev_trajectory", epoch=ep, epochs=grpo_epochs)
        dev_traj_metrics = eval_trajectory_metrics(
            model,
            tokenizer,
            dv_ex,
            engine,
            device=device,
            beam_size=TRAJ_BEAM_SIZE,
            max_examples=DEV_TRAJ_EVAL_MAX_EXAMPLES,
            progress_desc=f"[GRPO] epoch {ep} DEV trajectory eval",
        )

        log_info(
            f"[GRPO] epoch {ep} DEV top1={dev_metrics['top1_accuracy']:.4f} "
            f"macro_f1={dev_metrics['macro_f1']:.4f} macro_p={dev_metrics['macro_precision']:.4f} "
            f"macro_r={dev_metrics['macro_recall']:.4f} "
            f"rand={dev_metrics['random_top1_expected']:.4f} "
            f"first={dev_metrics['first_action_top1_accuracy']:.4f} "
            f"kind_top1={dev_metrics['kind_top1_accuracy']:.4f} "
            f"kind_f1={dev_metrics['kind_macro_f1']:.4f} "
            f"family_top1={dev_metrics['family_top1_accuracy']:.4f} "
            f"traj_acc={dev_traj_metrics['trajectory_accuracy']:.4f} "
            f"well={dev_traj_metrics['well_formedness_rate']:.4f}"
        )

        ep_dir = os.path.join(
            RUN,
            f"epoch_{ep}_top1-{dev_metrics['top1_accuracy']:.4f}_mf1-{dev_metrics['macro_f1']:.4f}",
        )
        os.makedirs(ep_dir, exist_ok=True)
        write_run_status(RUN, stage="saving_checkpoint", epoch=ep, checkpoint_dir=ep_dir)
        save_bar = make_progress_bar(total=3, desc=f"[GRPO] epoch {ep} save checkpoint", leave=False)
        try:
            tokenizer.save_pretrained(ep_dir)
            if save_bar is not None:
                save_bar.update(1)

            model.set_adapter("policy")
            saved_policy_adapter_dir = save_selected_adapter(model, os.path.join(ep_dir, "adapters"), "policy")
            log_info(f"[GRPO] saved policy adapter to {saved_policy_adapter_dir}")
            if save_bar is not None:
                save_bar.update(1)

            full_dev_metrics = dict(dev_metrics)
            full_dev_metrics.update({f"traj_{k}": v for k, v in dev_traj_metrics.items()})
            _write_json_file(os.path.join(ep_dir, "metrics.json"), full_dev_metrics)
            write_jsonl_rows(
                os.path.join(ep_dir, "dev_decision_predictions.jsonl"),
                dev_pred_rows,
            )
            if save_bar is not None:
                save_bar.update(1)
        finally:
            if save_bar is not None:
                save_bar.close()

        grpo_dev_eval_payload = {
            **{f"grpo_eval/dev/{k}": v for k, v in dev_metrics.items()},
            **{f"grpo_eval/dev_traj/{k}": v for k, v in dev_traj_metrics.items()},
            **{f"grpo_dev_{k}": v for k, v in dev_metrics.items()},
            **{f"grpo_dev_traj_{k}": v for k, v in dev_traj_metrics.items()},
            "grpo_train/best_top1_so_far": float(max(best_dev_top1, dev_metrics["top1_accuracy"])),
            "grpo_train/global_step": float(global_grpo_step),
            "epoch": float(ep),
        }
        safe_wandb_log(grpo_dev_eval_payload)
        append_metric_history(
            RUN,
            "grpo_dev_eval",
            epoch=int(ep),
            global_step=int(global_grpo_step),
            best_top1_so_far=float(max(best_dev_top1, dev_metrics["top1_accuracy"])),
            **dict(dev_metrics),
            **{f"traj_{k}": v for k, v in dev_traj_metrics.items()},
        )

        if dev_metrics["top1_accuracy"] > best_dev_top1:
            best_dev_top1 = dev_metrics["top1_accuracy"]
            best_dir = ep_dir
            write_run_status(
                RUN,
                stage="training_epoch",
                epoch=ep,
                best_dir=best_dir,
                best_top1=float(best_dev_top1),
            )
            safe_wandb_log(
                {
                    "grpo_train/best_top1_so_far": float(best_dev_top1),
                    "grpo_train/best_epoch": float(ep),
                    "epoch": float(ep),
                }
            )

        if device.type == "cuda":
            torch.cuda.empty_cache()

    # ---- final test ----
    if not best_dir:
        raise RuntimeError("[GRPO] no best checkpoint was produced; refusing to write a completed run summary.")
    if best_dir:
        write_run_status(RUN, stage="testing", best_dir=best_dir, best_top1=float(best_dev_top1))
        log_info(f"[GRPO] best checkpoint: {best_dir}")
        best_policy_adapter_dir = resolve_adapter_checkpoint_dir(
            os.path.join(best_dir, "adapters"),
            preferred_adapter="policy",
            prefer_named_subdir=True,
        )
        model.load_adapter(best_policy_adapter_dir, adapter_name="best_policy")
        model.eval()
        model.set_adapter("best_policy")
        write_run_status(RUN, stage="eval_test_decision", best_dir=best_dir, best_top1=float(best_dev_top1))
        test_metrics = eval_decision_accuracy(
            model,
            test_loader,
            device=device,
            progress_desc="[GRPO] TEST decision eval",
            prediction_rows_out=(test_pred_rows := []),
        )
        write_run_status(RUN, stage="eval_test_trajectory", best_dir=best_dir, best_top1=float(best_dev_top1))
        test_traj_metrics = eval_trajectory_metrics(
            model,
            tokenizer,
            te_ex,
            engine,
            device=device,
            beam_size=TRAJ_BEAM_SIZE,
            max_examples=TEST_TRAJ_EVAL_MAX_EXAMPLES,
            progress_desc="[GRPO] TEST trajectory eval",
        )

        log_info(
            f"[GRPO] TEST top1={test_metrics['top1_accuracy']:.4f} "
            f"macro_f1={test_metrics['macro_f1']:.4f} macro_p={test_metrics['macro_precision']:.4f} "
            f"macro_r={test_metrics['macro_recall']:.4f} "
            f"rand={test_metrics['random_top1_expected']:.4f} "
            f"first={test_metrics['first_action_top1_accuracy']:.4f} "
            f"kind_top1={test_metrics['kind_top1_accuracy']:.4f} "
            f"kind_f1={test_metrics['kind_macro_f1']:.4f} "
            f"family_top1={test_metrics['family_top1_accuracy']:.4f} "
            f"traj_acc={test_traj_metrics['trajectory_accuracy']:.4f} "
            f"decode_complete={test_traj_metrics['decode_complete_rate']:.4f} "
            f"well={test_traj_metrics['well_formedness_rate']:.4f}"
        )
        grpo_test_eval_payload = {
            **{f"grpo_eval/test/{k}": v for k, v in test_metrics.items()},
            **{f"grpo_eval/test_traj/{k}": v for k, v in test_traj_metrics.items()},
            **{f"grpo_test_{k}": v for k, v in test_metrics.items()},
            **{f"grpo_test_traj_{k}": v for k, v in test_traj_metrics.items()},
            "grpo_train/final_best_top1": float(best_dev_top1),
        }
        safe_wandb_log(grpo_test_eval_payload)
        append_metric_history(
            RUN,
            "grpo_test_eval",
            best_top1=float(best_dev_top1),
            **dict(test_metrics),
            **{f"traj_{k}": v for k, v in test_traj_metrics.items()},
        )
        write_jsonl_rows(os.path.join(best_dir, "test_decision_predictions.jsonl"), test_pred_rows)
        write_jsonl_rows(os.path.join(RUN, "test_decision_predictions.jsonl"), test_pred_rows)
        final_test_metrics = dict(test_metrics)
        final_test_traj_metrics = dict(test_traj_metrics)

        best_link = os.path.join(RUN, "best")
        os.makedirs(best_link, exist_ok=True)
        _write_json_file(os.path.join(best_link, "best.json"), {"best_dir": best_dir})

    duration_sec = float(max(0.0, time.time() - run_started_at))
    compute_summary = write_compute_summary(
        RUN,
        stage="grpo",
        dataset=str(dataset),
        base_model=str(BASE_MODEL),
        duration_sec=duration_sec,
        experiment_tag=str(os.environ.get("EXPERIMENT_TAG", "")),
        shared_cache_key=str(shared_cache.get("cache_key", "")),
        sft_cache_key=str(sft_cache_key),
        grpo_cache_key=str(grpo_cache_key),
        epochs=int(grpo_epochs),
        group_size=int(grpo_group_size),
        lr=float(RLCFG.lr),
        effective_kl_coef=float(effective_kl_coef),
        configured_kl_coef=float(RLCFG.kl_coef),
        conf_coef=float(RLCFG.conf_coef),
        entropy_coef=float(RLCFG.entropy_coef),
        backtrack_forward_cost=float(RLCFG.backtrack_forward_cost),
        backtrack_lambda_cost=float(RLCFG.backtrack_lambda_cost),
        max_len=int(MAX_LEN),
        global_steps=int(global_grpo_step),
        train_states_total=int(train_states_total),
        train_valid_actions_total=int(train_valid_actions_total),
        train_batches_total=int(train_batches_total),
        update_mode=str(mode),
        semantic_coef=float(RLCFG.semantic_coef),
        backtrack_coef=float(RLCFG.backtrack_coef),
        sft_anchor_coef=float(RLCFG.sft_anchor_coef),
        candidate_order_randomized=bool(CANDIDATE_ORDER_RANDOMIZE),
        max_symbolic_candidates_train=int(MAX_SYMBOLIC_CANDIDATES_TRAIN),
        max_symbolic_candidates_eval=int(MAX_SYMBOLIC_CANDIDATES_EVAL),
        max_symbolic_candidates_infer=int(MAX_SYMBOLIC_CANDIDATES_INFER),
        **trajectory_eval_protocol_payload(),
        best_top1=float(best_dev_top1 if best_dev_top1 >= 0.0 else 0.0),
        best_dir=str(best_dir or ""),
        test_top1_accuracy=float(final_test_metrics.get("top1_accuracy", 0.0)),
        test_macro_f1=float(final_test_metrics.get("macro_f1", 0.0)),
        test_kind_top1_accuracy=float(final_test_metrics.get("kind_top1_accuracy", 0.0)),
        test_trajectory_accuracy=float(final_test_traj_metrics.get("trajectory_accuracy", 0.0)),
        test_semantic_equivalence_accuracy=float(final_test_traj_metrics.get("semantic_equivalence_accuracy", 0.0)),
        test_semantic_signature_f1=float(final_test_traj_metrics.get("semantic_signature_f1", 0.0)),
        test_semantic_signature_precision=float(final_test_traj_metrics.get("semantic_signature_precision", 0.0)),
        test_semantic_signature_recall=float(final_test_traj_metrics.get("semantic_signature_recall", 0.0)),
        test_well_formedness_rate=float(final_test_traj_metrics.get("well_formedness_rate", 0.0)),
        test_gold_replay_success_rate=float(final_test_traj_metrics.get("gold_replay_success_rate", 0.0)),
        test_gold_replay_failures=float(final_test_traj_metrics.get("gold_replay_failures", 0.0)),
        test_decode_complete_rate=float(final_test_traj_metrics.get("decode_complete_rate", 0.0)),
        test_decode_emergency_cap_rate=float(final_test_traj_metrics.get("decode_emergency_cap_rate", 0.0)),
        test_avg_pruned_revisits=float(final_test_traj_metrics.get("avg_pruned_revisits", 0.0)),
    )
    write_run_manifest(
        RUN,
        "grpo",
        finished_at=datetime.now().isoformat(),
        duration_sec=duration_sec,
        best_dir=str(best_dir or ""),
        best_top1=float(best_dev_top1 if best_dev_top1 >= 0.0 else 0.0),
        compute_summary=compute_summary,
    )
    write_run_status(RUN, stage="done", best_dir=best_dir, best_top1=float(best_dev_top1))
    try:
        write_multi_seed_summary(
            run_dir=RUN,
            stage_root=GRPO_CKPT_ROOT,
            stage="grpo",
            primary_metric_key="test_top1_accuracy",
        )
    except Exception as exc:
        log_info(f"[warn] failed to write multi_seed_summary for GRPO: {type(exc).__name__}: {exc}")

    wandb.finish()
    return {"run_dir": RUN, "best_dir": best_dir}


# ================================================================
# Entry point
# ================================================================
def main(
    cmd: str = "sft",
    dataset: str = DATASET_PMB,
    ref_best_dir: Optional[str] = None,
    debug_limit: int = 5,
    smoke: bool = False,
    smoke_limit: int = 256,
    sft_max_examples: int = 0,
    sft_epochs: int = 0,
    sft_batch_size: int = 0,
    grpo_group_size: int = 0,
    grpo_update_mode: str = RLCFG.update_mode,
    shared_cache_key: str = "",
):
    """
    cmd:
      - "build_shared": read local dataset and build ONLY shared-point cache
      - "build_sft_cache_from_shared": build ONLY SFT cache from local shared cache
      - "build_grpo_cache_from_shared": build ONLY GRPO cache from local shared cache
      - "build_cache_from_shared": build SFT+GRPO caches from local shared cache
      - "check_cache": verify prebuilt shared/SFT/GRPO caches without building
      - "audit_cache": write paper-readiness statistics from a prebuilt shared cache
      - "baseline_cache": write non-neural grouped-decision baselines
      - "provenance_manifest": write raw split provenance and leakage manifest
      - "build_cache": read local dataset and build SFT+GRPO caches
      - "sft", "grpo", "debug_pipeline"
    dataset: "pmb"
    grpo_update_mode: "expectation" or "sample"
    shared_cache_key:
      optional key under <cache_root>/lambda_DRT/grouped_dataset_cache/shared_points/<key>.
      For *_from_shared / sft / grpo commands, empty means auto-use latest
      matching shared cache key.
    ref_best_dir:
      - for sft: optional warm-start checkpoint dir containing /adapters
      - for grpo: required reference checkpoint dir (SFT best), else auto-detect latest
    Checkpoints are stored under:
      <cache_root>/lambda_DRT/sft/
      <cache_root>/lambda_DRT/grpo/
    """
    cmd_key = str(cmd or "").strip().lower()

    max_examples_arg = sft_max_examples if sft_max_examples > 0 else (smoke_limit if smoke else 0)

    def _effective_shared_cache_key(raw_key: str, *, allow_auto: bool = True) -> str:
        key = str(raw_key or "").strip()
        if key:
            return key
        if not allow_auto:
            return ""
        if not env_flag("AUTO_RESOLVE_SHARED_CACHE_KEY_FROM_LOCAL_DATA", default=True):
            return ""
        auto_key = maybe_resolve_shared_cache_key_from_local_data(
            dataset=dataset,
            max_examples=max_examples_arg,
            require_existing=True,
        )
        if auto_key:
            log_info(
                f"[main] auto-resolved shared cache key from local dataset files: {auto_key}"
            )
            return auto_key
        log_info("[main] auto-resolve shared cache key unavailable; falling back to latest local match.")
        return ""

    # ---- Cache stages that reuse an existing local shared-point cache ----
    if cmd_key == "build_sft_cache_from_shared":
        key = _effective_shared_cache_key(shared_cache_key, allow_auto=True)
        if key:
            log_info(f"[main] build SFT cache from shared key={key}")
        else:
            log_info("[main] build SFT cache from latest shared key")
        res = prepare_sft_dataset_cache_from_shared(key, dataset)
        log_info(f"✅ SFT cache-from-shared done: {res}")
        return

    if cmd_key == "build_grpo_cache_from_shared":
        key = _effective_shared_cache_key(shared_cache_key, allow_auto=True)
        if key:
            log_info(f"[main] build GRPO cache from shared key={key}")
        else:
            log_info("[main] build GRPO cache from latest shared key")
        res = prepare_grpo_dataset_cache_from_shared(key, dataset)
        log_info(f"✅ GRPO cache-from-shared done: {res}")
        return

    if cmd_key == "build_cache_from_shared":
        key = _effective_shared_cache_key(shared_cache_key, allow_auto=True)
        if key:
            log_info(f"[main] build SFT+GRPO caches from shared key={key}")
        else:
            log_info("[main] build SFT+GRPO caches from latest shared key")
        sft_res = prepare_sft_dataset_cache_from_shared(key, dataset)
        log_info(f"[main] SFT cache-from-shared done: {sft_res}")
        grpo_res = prepare_grpo_dataset_cache_from_shared(key, dataset)
        log_info(f"[main] GRPO cache-from-shared done: {grpo_res}")
        log_info("✅ Cache-from-shared completed.")
        return

    if cmd_key == "check_cache":
        key = _effective_shared_cache_key(shared_cache_key, allow_auto=True)
        if key:
            log_info(f"[main] checking prebuilt caches for shared key={key}")
        else:
            log_info("[main] checking prebuilt caches from latest matching shared key")
        res = verify_prebuilt_dataset_caches(
            dataset=dataset,
            max_examples=max_examples_arg,
            shared_cache_key=key,
            require_sft=env_flag("CHECK_CACHE_REQUIRE_SFT", default=True),
            require_grpo=env_flag("CHECK_CACHE_REQUIRE_GRPO", default=True),
            check_local_data_match=env_flag("CHECK_CACHE_LOCAL_DATA_MATCH", default=True),
            require_no_zero_gold=env_flag("CHECK_CACHE_REQUIRE_NO_ZERO_GOLD", default=True),
        )
        log_info(f"✅ Cache check completed: {res}")
        return

    if cmd_key == "audit_cache":
        key = _effective_shared_cache_key(shared_cache_key, allow_auto=True)
        if key:
            log_info(f"[main] auditing prebuilt cache for shared key={key}")
        else:
            log_info("[main] auditing latest matching shared cache")
        res = audit_prebuilt_dataset_caches(
            dataset=dataset,
            max_examples=max_examples_arg,
            shared_cache_key=key,
            out_path=str(os.environ.get("AUDIT_OUT", "")),
        )
        log_info(f"✅ Cache audit completed: flags={res.get('paper_readiness_flags', {})}")
        return

    if cmd_key == "baseline_cache":
        key = _effective_shared_cache_key(shared_cache_key, allow_auto=True)
        if key:
            log_info(f"[main] computing cache baselines for shared key={key}")
        else:
            log_info("[main] computing cache baselines from latest matching shared cache")
        res = baseline_prebuilt_dataset_caches(
            dataset=dataset,
            max_examples=max_examples_arg,
            shared_cache_key=key,
            out_path=str(os.environ.get("BASELINE_OUT", "")),
        )
        log_info(f"✅ Cache baselines completed: splits={list((res.get('splits') or {}).keys())}")
        return

    if cmd_key == "provenance_manifest":
        res = write_provenance_manifest(
            dataset=dataset,
            max_examples=max_examples_arg,
            out_path=str(os.environ.get("PROVENANCE_OUT", "")),
        )
        log_info(f"✅ Provenance manifest completed: flags={res.get('paper_readiness_flags', {})}")
        return

    # ---- Commands below may use local dataset bytes depending on mode ----
    log_info(f"DATASET: {dataset}")

    tr_bytes = b""
    dv_bytes = b""
    te_bytes = b""
    if cmd_key in {"build_shared", "build_cache", "debug_pipeline"}:
        TRAIN, DEV, TEST = resolve_data_paths(dataset)
        log_info(f"TRAIN: {TRAIN}")
        log_info(f"DEV  : {DEV}")
        log_info(f"TEST : {TEST}")
        with open(TRAIN, "rb") as ftr, open(DEV, "rb") as fdv, open(TEST, "rb") as fte:
            tr_bytes = ftr.read()
            dv_bytes = fdv.read()
            te_bytes = fte.read()

    if cmd_key == "build_shared":
        expected_shared_key, _ = build_shared_point_dataset_cache_key(
            dataset,
            build_provider_for_dataset(dataset).name,
            tr_bytes,
            dv_bytes,
            te_bytes,
            max_examples_arg,
        )
        assert_requested_shared_cache_key_matches(
            shared_cache_key,
            expected_shared_key,
            context="build_shared/preflight",
        )
        log_info("[main] building shared-point dataset cache on CPU...")
        shared_prep = prepare_shared_point_dataset_cache(
            tr_bytes,
            dv_bytes,
            te_bytes,
            dataset,
            max_examples_arg,
        )
        log_info(f"[main] shared-point dataset cache ready: {shared_prep}")
        assert_requested_shared_cache_key_matches(
            shared_cache_key,
            str(shared_prep.get("cache_key", "")),
            context="build_shared",
        )
        log_info("✅ Shared cache build completed.")

    elif cmd_key == "build_cache":
        expected_shared_key, _ = build_shared_point_dataset_cache_key(
            dataset,
            build_provider_for_dataset(dataset).name,
            tr_bytes,
            dv_bytes,
            te_bytes,
            max_examples_arg,
        )
        assert_requested_shared_cache_key_matches(
            shared_cache_key,
            expected_shared_key,
            context="build_cache/preflight",
        )
        log_info("[main] building SFT dataset cache on CPU...")
        sft_prep = prepare_sft_dataset_cache(
            tr_bytes,
            dv_bytes,
            te_bytes,
            dataset,
            max_examples_arg,
        )
        log_info(f"[main] SFT dataset cache ready: {sft_prep}")
        assert_requested_shared_cache_key_matches(
            shared_cache_key,
            str(sft_prep.get("shared_cache_key", "")),
            context="build_cache/SFT",
        )

        log_info("[main] building GRPO dataset cache on CPU...")
        grpo_prep = prepare_grpo_dataset_cache(
            tr_bytes,
            dv_bytes,
            te_bytes,
            dataset,
            max_examples_arg,
        )
        log_info(f"[main] GRPO dataset cache ready: {grpo_prep}")
        assert_requested_shared_cache_key_matches(
            shared_cache_key,
            str(grpo_prep.get("shared_cache_key", "")),
            context="build_cache/GRPO",
        )
        log_info("✅ Cache build completed.")

    elif cmd_key == "sft":
        # Startup stability: avoid an extra checkpoint resolver pass for SFT.
        # Warm-start is still available by passing --ref-best-dir explicitly.
        ref_dir = ref_best_dir
        if ref_dir:
            log_info(f"[main] SFT warm-start from: {ref_dir}")
        else:
            log_info("[main] SFT from BASE (auto-resume disabled for faster startup).")
        eval_dev_bytes, eval_test_bytes = maybe_read_eval_split_bytes(dataset)
        epochs_arg = sft_epochs if sft_epochs > 0 else (SMOKE_SFT_EPOCHS if smoke else 0)
        batch_arg = sft_batch_size if sft_batch_size > 0 else (SMOKE_SFT_BATCH if smoke else 0)
        key = _effective_shared_cache_key(shared_cache_key, allow_auto=True)
        if key:
            log_info(f"[main] SFT forcing shared cache key={key}")
        else:
            log_info("[main] SFT shared cache key left empty; training will pick latest matching built cache.")
        res = train_sft(
            ref_dir,
            dataset,
            max_examples_arg,
            epochs_arg,
            batch_arg,
            key,
            eval_dev_bytes,
            eval_test_bytes,
        )
        log_info(f"✅ SFT finished: {res}")

    elif cmd_key == "grpo":
        key = _effective_shared_cache_key(shared_cache_key, allow_auto=True)
        ref_dir = ref_best_dir or resolve_latest_sft_checkpoint(shared_cache_key=key)
        if not ref_dir:
            log_info("❌ No checkpoint found. Run SFT first or pass --ref-best-dir.")
            return
        log_info(f"[main] GRPO ref checkpoint: {ref_dir}")
        eval_dev_bytes, eval_test_bytes = maybe_read_eval_split_bytes(dataset)
        if key:
            log_info(f"[main] GRPO forcing shared cache key={key}")
        else:
            log_info("[main] GRPO shared cache key left empty; training will pick latest matching built cache.")
        res = train_grpo(
            ref_dir,
            dataset,
            grpo_update_mode,
            max_examples_arg,
            1 if smoke else 0,
            grpo_group_size if grpo_group_size > 0 else (RLCFG.group_size if smoke else 0),
            key,
            eval_dev_bytes,
            eval_test_bytes,
        )
        log_info(f"✅ GRPO finished: {res}")

    elif cmd_key == "debug_pipeline":
        debug_pipeline_examples(tr_bytes, limit=debug_limit, dataset=dataset)

    else:
        raise ValueError(
            "cmd must be one of: "
            "'build_shared', 'build_sft_cache_from_shared', 'build_grpo_cache_from_shared', "
            "'build_cache_from_shared', 'check_cache', 'audit_cache', 'baseline_cache', "
            "'provenance_manifest', 'build_cache', 'sft', 'grpo', 'debug_pipeline'"
        )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Local lambda-DRT training/cache runner.")
    parser.add_argument("--cmd", default="sft")
    parser.add_argument("--dataset", default=DATASET_PMB)
    parser.add_argument("--ref-best-dir", dest="ref_best_dir", default=None)
    parser.add_argument("--debug-limit", dest="debug_limit", type=int, default=5)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--smoke-limit", dest="smoke_limit", type=int, default=256)
    parser.add_argument("--sft-max-examples", dest="sft_max_examples", type=int, default=0)
    parser.add_argument("--sft-epochs", dest="sft_epochs", type=int, default=0)
    parser.add_argument("--sft-batch-size", dest="sft_batch_size", type=int, default=0)
    parser.add_argument("--grpo-group-size", dest="grpo_group_size", type=int, default=0)
    parser.add_argument("--grpo-update-mode", dest="grpo_update_mode", default=RLCFG.update_mode)
    parser.add_argument("--shared-cache-key", dest="shared_cache_key", default="")
    return parser


if __name__ == "__main__":
    args = build_arg_parser().parse_args()
    main(**vars(args))
