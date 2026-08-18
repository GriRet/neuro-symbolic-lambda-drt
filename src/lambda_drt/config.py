from __future__ import annotations

import os
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUNTIME_ROOT = PROJECT_ROOT / "artifacts" / "lambda_drt_runtime"
os.environ.setdefault("HF_HOME", str(DEFAULT_RUNTIME_ROOT / "hf"))
os.environ.setdefault("TORCH_HOME", str(DEFAULT_RUNTIME_ROOT / "torch"))
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def env_flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return str(raw).strip().lower() in {"1", "true", "yes", "y", "on"}


def parse_bool_like(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


WANDB_PROJECT = os.environ.get("WANDB_PROJECT", "compositional-pref-lambda-drt")
_WANDB_ENTITY_RAW = os.environ.get("WANDB_ENTITY", "")
WANDB_ENTITY = _WANDB_ENTITY_RAW.strip() or None

HF_TOKEN = os.environ.get("HF_TOKEN", "")
BASE_MODEL = os.environ.get("BASE_MODEL", "Qwen/Qwen3.5-0.8B-Base")

MAX_LEN = max(64, int(os.environ.get("MAX_LEN", "8192")))
CKPT_ROOT = os.environ.get("LAMBDA_DRT_CKPT_ROOT", str(DEFAULT_RUNTIME_ROOT / "cache"))
RUN_NAMESPACE = os.environ.get("LAMBDA_DRT_RUN_NAMESPACE", "lambda_DRT")
SEQ_CKPT_ROOT = os.path.join(CKPT_ROOT, RUN_NAMESPACE)
SFT_CKPT_ROOT = os.path.join(SEQ_CKPT_ROOT, "sft")
GRPO_CKPT_ROOT = os.path.join(SEQ_CKPT_ROOT, "grpo")
LEGACY_SEQ_CKPT_ROOT = os.path.join(CKPT_ROOT, "sequential_lambda_DRT")
GROUPED_DATASET_CACHE_ROOT = os.path.join(SEQ_CKPT_ROOT, "grouped_dataset_cache")
DATASET_CACHE_ROOT = GROUPED_DATASET_CACHE_ROOT

SFT_DATASET_CACHE_SCHEMA = "sft_dataset_cache_v12_tokenized_gold_aids_guard"
GRPO_DATASET_CACHE_SCHEMA = "grpo_dataset_cache_v10_tokenized_gold_aids_guard"
SHARED_POINT_DATASET_CACHE_SCHEMA = "shared_point_dataset_cache_v8_strict_structure_gold"

MAX_SYMBOLIC_CANDIDATES_TRAIN = max(
    2,
    int(os.environ.get("MAX_SYMBOLIC_CANDIDATES_TRAIN", os.environ.get("MAX_SYMBOLIC_CANDIDATES", "8"))),
)
MAX_SYMBOLIC_CANDIDATES_EVAL = max(
    2,
    int(os.environ.get("MAX_SYMBOLIC_CANDIDATES_EVAL", str(MAX_SYMBOLIC_CANDIDATES_TRAIN))),
)
MAX_SYMBOLIC_CANDIDATES_INFER = max(0, int(os.environ.get("MAX_SYMBOLIC_CANDIDATES_INFER", "0")))
INFER_SCORE_CHUNK_SIZE = max(1, int(os.environ.get("INFER_SCORE_CHUNK_SIZE", str(MAX_SYMBOLIC_CANDIDATES_TRAIN))))
MAX_SYMBOLIC_CANDIDATES = MAX_SYMBOLIC_CANDIDATES_TRAIN

DATASET_BUILD_PROGRESS_EVERY = max(1, int(os.environ.get("DATASET_BUILD_PROGRESS_EVERY", "2000")))
DATASET_BUILD_PROGRESS_MIN_SECONDS = max(
    0.0,
    float(os.environ.get("DATASET_BUILD_PROGRESS_MIN_SECONDS", "60")),
)
MAX_DECISION_STEPS_PER_EX = max(32, int(os.environ.get("MAX_DECISION_STEPS_PER_EX", "512")))
DECISION_STEPS_GUARD_MODE = str(os.environ.get("DECISION_STEPS_GUARD_MODE", "none")).strip().lower()
DECISION_STEPS_GUARD_SCALE = max(0.0, float(os.environ.get("DECISION_STEPS_GUARD_SCALE", "1.2")))
DECISION_STEPS_GUARD_BIAS = max(0, int(os.environ.get("DECISION_STEPS_GUARD_BIAS", "64")))
DECISION_STEPS_GUARD_CAP = max(0, int(os.environ.get("DECISION_STEPS_GUARD_CAP", "0")))
DECISION_NO_PROGRESS_GUARD_ENABLED = env_flag("DECISION_NO_PROGRESS_GUARD_ENABLED", default=True)
DECISION_NO_PROGRESS_MAX_REPEAT_VISITS = max(
    1,
    int(os.environ.get("DECISION_NO_PROGRESS_MAX_REPEAT_VISITS", "1")),
)
DECISION_NO_PROGRESS_MAX_STALL_STEPS = max(
    1,
    int(os.environ.get("DECISION_NO_PROGRESS_MAX_STALL_STEPS", "1")),
)

TRAJ_EVAL_MAX_EXAMPLES = 256
TRAJ_BEAM_SIZE = 8
TRAJ_DECODE_MAX_STEPS = int(os.environ.get("TRAJ_DECODE_MAX_STEPS", "0"))
TRAJ_DECODE_EMERGENCY_MAX_STEPS = max(
    4096,
    int(os.environ.get("TRAJ_DECODE_EMERGENCY_MAX_STEPS", "100000")),
)
TRAJ_DECODE_ORACLE_MARGIN = max(8, int(os.environ.get("TRAJ_DECODE_ORACLE_MARGIN", "48")))
DECODE_PROGRESS_BONUS_SCALE = float(os.environ.get("DECODE_PROGRESS_BONUS_SCALE", "0.20"))
DECODE_CLOSE_ACTION_BONUS = float(os.environ.get("DECODE_CLOSE_ACTION_BONUS", "0.10"))
DECODE_FINISH_ACTION_BONUS = float(os.environ.get("DECODE_FINISH_ACTION_BONUS", "0.35"))
DECODE_WELL_FORMED_BONUS = float(os.environ.get("DECODE_WELL_FORMED_BONUS", "0.75"))

DATASET_PMB = "pmb"
SUPPORTED_DATASETS = {DATASET_PMB}
STAGE_TAG_FULL_DRT = "sequential_lambda_drt_full_drt_boxed"

ACTION_TOKEN_BY_KIND = {
    "INTRODUCE_EVENT": "<A_INTRO_EVENT>",
    "INTRODUCE_ENTITY": "<A_INTRO_ENTITY>",
    "ATTACH_MODIFIER_TO_EVENT": "<A_ATTACH_V>",
    "ATTACH_MODIFIER_TO_ENTITY": "<A_ATTACH_N1>",
    "ADD_SEMANTIC_EDGE": "<A_ADD_EDGE>",
    "ADD_ARGUMENT_EDGE": "<A_ADD_ARG>",
    "ADD_MODIFIER_EDGE": "<A_ADD_MOD>",
    "ADD_TEMPORAL_EDGE": "<A_ADD_TMP>",
    "BIND_ANAPHORA": "<A_BIND_ANA>",
    "RESOLVE_SCOPE": "<A_SCOPE>",
    "ADD_DISCOURSE_EDGE": "<A_DISC>",
    "OPEN_SCOPE_BOX": "<A_OPEN_BOX>",
    "CLOSE_SCOPE_BOX": "<A_CLOSE_BOX>",
    "LINK_BOX": "<A_LINK_BOX>",
    "INTRODUCE_DISCOURSE_SEGMENT": "<A_DISC_SEG>",
    "BIND_ROLE_TARGET": "<A_BIND_ROLE>",
    "BIND_SCOPE_TARGET": "<A_BIND_SCOPE>",
    "BIND_ANAPHORA_TARGET": "<A_BIND_ANA_TARGET>",
    "BIND_LAMBDA": "<A_BIND_VAR>",
    "FINISH": "<A_FINISH>",
}
ACTION_TOKEN_DEFAULT = "<A_OTHER>"
ACTION_EXTRA_TOKENS = []
ACTION_SPECIAL_TOKENS = sorted(
    set(list(ACTION_TOKEN_BY_KIND.values()) + [ACTION_TOKEN_DEFAULT] + ACTION_EXTRA_TOKENS)
)

SEED = int(os.environ.get("SEED", "42"))
CANDIDATE_ORDER_RANDOMIZE = env_flag("CANDIDATE_ORDER_RANDOMIZE", default=True)
CANDIDATE_ORDER_SEED = int(os.environ.get("CANDIDATE_ORDER_SEED", str(SEED)))
DEV_DECISION_EVAL_MAX_POINTS = max(0, int(os.environ.get("DEV_DECISION_EVAL_MAX_POINTS", "0")))
TEST_DECISION_EVAL_MAX_POINTS = max(0, int(os.environ.get("TEST_DECISION_EVAL_MAX_POINTS", "0")))
DEV_TRAJ_EVAL_MAX_EXAMPLES = max(0, int(os.environ.get("DEV_TRAJ_EVAL_MAX_EXAMPLES", str(TRAJ_EVAL_MAX_EXAMPLES))))
TEST_TRAJ_EVAL_MAX_EXAMPLES = max(0, int(os.environ.get("TEST_TRAJ_EVAL_MAX_EXAMPLES", str(TRAJ_EVAL_MAX_EXAMPLES))))
EVAL_SUBSET_SEED = int(os.environ.get("EVAL_SUBSET_SEED", str(SEED)))
TRAJ_REQUIRE_GOLD_REPLAY = env_flag("TRAJ_REQUIRE_GOLD_REPLAY", default=True)

SFT_EPOCHS = max(1, int(os.environ.get("SFT_EPOCHS", "5")))
SFT_LR = float(os.environ.get("SFT_LR", "1e-5"))
SFT_BATCH = max(1, int(os.environ.get("SFT_BATCH", "2")))
SFT_GRAD_ACCUM = max(1, int(os.environ.get("SFT_GRAD_ACCUM", "8")))
SFT_EVAL_BATCH = max(1, int(os.environ.get("SFT_EVAL_BATCH", "16")))
SMOKE_SFT_BATCH = max(1, int(os.environ.get("SMOKE_SFT_BATCH", "2")))
SMOKE_SFT_EPOCHS = max(1, int(os.environ.get("SMOKE_SFT_EPOCHS", "1")))
SFT_WANDB_LOG_EVERY_STEPS = max(1, int(os.environ.get("SFT_WANDB_LOG_EVERY_STEPS", "20")))
SFT_WANDB_LOG_EVERY_UPDATES = max(1, int(os.environ.get("SFT_WANDB_LOG_EVERY_UPDATES", "1")))
SFT_LENGTH_AWARE_BATCHING = env_flag("SFT_LENGTH_AWARE_BATCHING", default=True)
SFT_BUCKET_MULT = max(1, int(os.environ.get("SFT_BUCKET_MULT", "64")))


class RLCFG:
    group_size = max(1, int(os.environ.get("GRPO_GROUP_SIZE", "4")))
    epochs = max(1, int(os.environ.get("GRPO_EPOCHS", "5")))
    lr = float(os.environ.get("GRPO_LR", "5e-6"))
    kl_coef = float(os.environ.get("GRPO_KL_COEF", "0.0"))
    conf_coef = float(os.environ.get("GRPO_CONF_COEF", "0.1"))
    entropy_coef = float(os.environ.get("GRPO_ENTROPY_COEF", "0.005"))
    semantic_coef = float(os.environ.get("GRPO_SEMANTIC_COEF", "0.35"))
    sft_anchor_coef = float(os.environ.get("GRPO_SFT_ANCHOR_COEF", "0.05"))
    update_mode = os.environ.get("GRPO_UPDATE_MODE", "expectation")
    backtrack_coef = float(os.environ.get("GRPO_BACKTRACK_COEF", "0.25"))
    backtrack_forward_cost = float(os.environ.get("GRPO_BACKTRACK_FORWARD_COST", "1.0"))
    backtrack_lambda_cost = float(os.environ.get("GRPO_BACKTRACK_LAMBDA_COST", "0.6"))


class BacktrackCFG:
    enabled = True
    allow_forward = True
    allow_lambda = True
    branch_width = 4
    max_backtracks_total = 16
    max_retries_per_state = 3
    forward_penalty = 0.08
    lambda_penalty = 0.04


GRPO_WANDB_LOG_EVERY_STEPS = max(1, int(os.environ.get("GRPO_WANDB_LOG_EVERY_STEPS", "10")))
GRPO_LENGTH_AWARE_BATCHING = env_flag("GRPO_LENGTH_AWARE_BATCHING", default=True)
GRPO_BUCKET_MULT = max(1, int(os.environ.get("GRPO_BUCKET_MULT", "64")))

LOCAL_RUNTIME_ROOT = str(DEFAULT_RUNTIME_ROOT)

