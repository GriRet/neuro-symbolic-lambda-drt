# Current Pipeline

This file is the current documentation source for the code under `src/`.
The runtime training path is implemented in `src/lambda_DRT.py`; the
`src/semantic/*` package is still useful, but it is now an auxiliary
ACE/PyDelphin prototype rather than the main training loop.

## Scope

- Main entrypoint: `src/lambda_DRT.py`
- Local launcher: `src/startcode`
- Current dataset: `pmb`
- Current provider: `FullDRTSemanticProvider`
- Current task tag: `sequential_lambda_drt_full_drt_boxed`
- Heavy model training and inference now run on the designated CUDA
  workstation, currently the RTX 5080 host.

## System Overview

The main pipeline is a symbolic-first training and decoding stack. Raw PMB SBN
data is parsed into a structured state machine, decision points are extracted
from that state machine, grouped caches are built from those decision points,
and the neural stages train on the cached grouped decisions instead of
recomputing the symbolic search every time.

```mermaid
flowchart LR
  A[PMB train/dev/test JSONL] --> B[FullDRTSemanticProvider]
  B --> C[SequentialState / PartialDRS]
  C --> D[RolloutEngine decision points]
  D --> E[shared-point cache]
  E --> F[SFT grouped cache]
  E --> G[GRPO grouped cache]
  F --> H[SFT training]
  G --> I[GRPO training]
  H --> J[trajectory decoding / evaluation]
  I --> J
```

At a code level the system is split into four layers:

1. **Provider layer**
   - `FullDRTSemanticProvider` converts PMB SBN into concepts, edges,
     semantic units, oracle traces, and legal symbolic actions.
2. **Search layer**
   - `RolloutEngine` enumerates, ranks, applies, and backtracks over those
     actions.
3. **Cache and training layer**
   - shared-point, SFT, and GRPO cache builders serialize grouped decision
     states for reuse by training.
4. **Evaluation layer**
   - decoding and metric code measure decision accuracy, trajectory quality,
     and semantic replay behavior.

The important design choice is that the model does not train directly from raw
parser traces. Instead, it trains from canonical grouped decision states that
come out of the symbolic search and oracle alignment logic.

## Runtime And CUDA Requirements

The preferred migration/runtime package for the RTX 5080 machine is the Docker
image `compositional-semantics:5080-cu128`. The image contains PyTorch
`2.10.0+cu128`, CUDA `12.8`, and the project Python dependencies in
`/opt/venv`; it deliberately does not contain generated datasets, checkpoints,
or cache artifacts.

The launcher can also run from a repository `.venv`. In either mode,
`src/startcode` checks `torch.cuda.is_available()` before stages that actually
train (`sft`, `grpo`, `all`, and their combined variants). Read-only
`check_cache` and CPU cache stages can run before the Docker GPU runtime is
working. By default, checkpoints, dataset caches, Hugging Face cache, and Torch
cache stay under `artifacts/lambda_drt_runtime/`.

`src/startcode` now resolves PMB data in this order:

1. Use caller-provided `PMB_TRAIN_PATH`, `PMB_DEV_PATH`, and `PMB_TEST_PATH`
   when all three are already set.
2. Otherwise source `PMB_SUBSET_ENV` when provided.
3. Otherwise source the default fast subset config:
   `artifacts/train_subsets/pmb_subset_g5000_s700_c300_b150_hardall/configs/subset.env`.

Because cache keys include the train/dev/test file hashes, the subset JSONL
files and config must migrate together with `artifacts/lambda_drt_runtime/cache`.
The previous migrated shared cache is stale after the current reward/cache
schema fixes. Rebuild the current-schema cache once, then migrate that rebuilt
cache together with the exact subset JSONL files and config. `src/startcode`
creates the fixed dev sample `dev.fixed_n256_s42.jsonl` by default, so manual
cache checks must use the same fixed dev sample as `PMB_DEV_PATH`.

## Backtracking And Jump Targets

`RolloutEngine.decode_with_backtracking()` is the current semantic decoder.
It keeps an explicit stack for search-state resumption: each frame stores the
pre-branch state, ranked candidates, the next candidate index, and remaining
forward/lambda alternatives.

The decoder does not restart from scratch. It ranks the current state's legal
transitions, takes the best viable one, pushes alternatives, and resumes from
the nearest usable frame when the active branch fails or terminates.

The jump map is stage-based:

| Behavior | Stage | Resume target |
| --- | --- | --- |
| `INTRODUCE_EVENT`, `INTRODUCE_ENTITY` | `forward` | nearest frame with remaining forward alternatives |
| `ADD_SEMANTIC_EDGE`, `ADD_ARGUMENT_EDGE`, `ADD_MODIFIER_EDGE`, `ADD_TEMPORAL_EDGE`, `ADD_DISCOURSE_EDGE`, `RESOLVE_SCOPE`, `BIND_ANAPHORA` | `forward` | nearest frame with remaining forward alternatives |
| `OPEN_SCOPE_BOX`, `CLOSE_SCOPE_BOX`, `LINK_BOX`, `INTRODUCE_DISCOURSE_SEGMENT` | `lambda` | nearest frame with remaining lambda alternatives |
| `BIND_ROLE_TARGET`, `BIND_SCOPE_TARGET`, `BIND_ANAPHORA_TARGET`, `BIND_LAMBDA` | `lambda` | nearest frame with remaining lambda alternatives |
| `FINISH` | `terminal` | no jump; stop search |

The decoder also keeps a conservative state blacklist:

- `blacklisted_state_sigs` stores canonical signatures for hard dead ends.
- Only `dead_end` states are blacklisted.
- Before a candidate is accepted, `next_state` is checked against the
  blacklist and dropped immediately if it is already known dead.
- `no_viable` still triggers a local backtrack, but it does not enter the
  blacklist.

Two details matter for failed branches:

1. Failed candidates are not deleted globally; they are skipped inside the
   current frame via `next_idx` and `seen_failures`.
2. `best_seen_score` still prunes revisits by state signature, so dominated
   states are ignored even if they remain locally legal.

So the short answer to the operational question is: yes, it is stack-based;
no, it does not re-search the whole problem from the beginning; and yes, it
prunes dead or dominated branches through local retries, state-signature
deduplication, and a blacklist for hard dead states.
   into concept nodes and semantic edges. The current search-space source is
   explicitly marked as `gold_sbn_graph`, so these runs evaluate the transition
   policy over gold-derived graph candidates rather than open-ended raw-text
   parsing.
4. `RolloutEngine.decision_points_from_example()` repeatedly enumerates legal
   symbolic transitions, validates them with `verify_and_apply()`, auto-applies
   deterministic steps, and records only states with more than one nontrivial
   legal action.
5. `build_shared_point_dataset()` writes the shared state-level cache. One row
   is one decision state with all candidate actions grouped together.
6. The SFT cache is derived from the shared cache by tokenizing grouped
   candidate prompts.
7. The GRPO cache is also derived from the shared cache, keeping
   `gold_mask`, `semantic_pref`, and `backtrack_cost` for reward shaping.
8. `train_sft()` trains a grouped action scorer from the SFT cache.
9. `train_grpo()` warm-starts from the best SFT adapter, creates frozen `ref`
   and trainable `policy` adapters, verifies that LoRA layers and the saved
   scorer head were copied from `ref` to `policy`, and optimizes the policy
   adapter from the GRPO cache.
10. Evaluation runs both decision-level grouped accuracy and full trajectory
    decoding metrics.

### Lambda Binding Oracle

The code has an explicit gold-order program for lambda binding, but it is split
across the provider rather than isolated in a separate script:

- `build_oracle_trace()` derives the gold transition order from the PMB SBN
  graph. Edge-introduction steps create lambda slots; later trace entries bind
  those slots to the gold target referent.
- `verify_and_apply()` materializes each edge as a `lambda_slot` containing the
  relation family, anchor referent, gold target referent, and optional
  structure node.
- `_current_lambda_slot()` decides which unresolved slot is currently exposed.
  Structured scope/discourse slots are resolved before plain slots.
- `_binding_kind_for_family()` now separates ordinary lambda binding from role
  binding: `argument_structure` uses `BIND_ROLE_TARGET`, anaphora uses
  `BIND_ANAPHORA_TARGET`, structured scope/discourse uses `BIND_SCOPE_TARGET`,
  and other plain relation slots use `BIND_LAMBDA`.
- `gold_action_ids()` then selects the gold candidate action by matching
  binding kind, slot id, and target referent. Scope/discourse structure
  actions are also strict: when the oracle trace names a structure id, the
  candidate must match that exact `structure_uid`.

## Runtime Commands

The normal local CLI in `src/lambda_DRT.py` accepts these commands:

- `build_shared`: read local train/dev/test files and build only the
  shared-point cache.
- `build_sft_cache_from_shared`: build only the SFT cache from an existing
  local shared cache.
- `build_grpo_cache_from_shared`: build only the GRPO cache from an existing
  local shared cache.
- `build_cache_from_shared`: build both SFT and GRPO caches from an existing
  shared cache.
- `check_cache`: read-only validation that the current PMB files and selected
  shared cache have the required SFT/GRPO artifacts and no zero-gold decision
  rows; it never builds cache.
- `audit_cache`: write a paper-readiness JSON report from a prebuilt shared
  cache, including split overlap, action-family coverage, candidate/gold-set
  sizes, semantic reward distributions, and `BIND_LAMBDA` coverage. It runs
  the same strict shared-cache JSONL row scanner before reporting.
- `baseline_cache`: write non-neural grouped-decision baselines from a rebuilt
  shared cache, including random legal-action, first-action, semantic-pref
  argmax, and minimum-backtrack heuristics. It also fails on malformed shared
  cache rows instead of skipping them.
- `provenance_manifest`: write raw split provenance, file hashes, runtime
  package versions, cache-key expectations, split-overlap flags, and
  missing/duplicate key counts before training. Its expected shared-cache key
  uses the same `--sft-max-examples` value as the run.
- `build_cache`: read local data, build shared cache, then build SFT and GRPO
  caches.
- `sft`: train from an existing SFT cache.
- `grpo`: train from an existing GRPO cache and an SFT reference checkpoint.
- `debug_pipeline`: print a small symbolic transition trace.

The current `src/startcode` script resolves a prepared subset config, creates a
fixed dev JSONL sample, enables candidate-order randomization and the
no-progress guard, and then runs a stage selected by
`STARTCODE_STAGE`. It preserves caller-provided `SEED`, `BASE_MODEL`,
candidate-order, eval-subset, and batching environment variables; unset values
fall back to the local defaults. This matters for generated multi-seed paper
runs.

- `all`: build/reuse cache, check cache, then run SFT.
- `cache`: build/reuse cache only.
- `check_cache`: validate existing cache only.
- `sft`: validate existing cache, then run SFT without building cache.
- `grpo`: validate existing cache, then run GRPO without building cache.
- `sft_grpo` / `all_grpo`: run the combined variants.

For the migrated 5080 workflow, rebuild cache once after the current
`BIND_LAMBDA`/reward fixes, then prefer `STARTCODE_STAGE=sft` with the rebuilt
`STARTCODE_SHARED_CACHE_KEY`. This makes cache reuse explicit and prevents an
accidental 20-hour rebuild. GRPO is left as an optional follow-up command after
an SFT checkpoint exists.
When `build_shared` or `build_cache` receives `--shared-cache-key`, the runner
first recomputes the expected shared key from the current PMB files and config
and fails before building if the supplied key does not match. This catches
mistyped migration/matrix keys before an expensive cache build starts.

## Data And Cache Model

Training is cache-first. GPU jobs do not rebuild datasets on the fly.
`check_cache` is the guardrail for this contract: it validates the selected
shared cache, the derived SFT cache, and when requested the derived GRPO cache
before training starts.
Direct `sft`/`grpo` CLI runs also try to auto-resolve the shared cache from the
current local `PMB_*` file hashes before falling back to the latest compatible
cache; that auto-resolved key is used only when its shared-cache artifacts are
already present and pass the strict cache-hit checks.
Training/evaluation runs require raw dev/test examples by default
(`REQUIRE_RAW_EVAL_EXAMPLES=1`) so trajectory metrics cannot silently collapse
to zero because of a missing PMB path.
Trajectory semantic-equivalence evaluation also requires successful gold final
DRS replay by default (`TRAJ_REQUIRE_GOLD_REPLAY=1`). This prevents oracle
replay failures from being misreported as model semantic errors; diagnostic
runs may disable it, but reported runs should keep it enabled. Gold replay is
strict even for single-candidate states: every replayed transition must match
the oracle `gold_action_ids()`.
SFT/GRPO training also require the current local `PMB_*` file hashes to match
the selected shared cache by default (`CHECK_CACHE_LOCAL_DATA_MATCH=1`), so
decision-level cache evaluation and raw trajectory evaluation cannot silently
use different splits.
Training refuses to write a completed run summary if no best checkpoint is
produced. Per-run multi-seed summaries only include runs with final
`status.json` stage `done`, an existing `best_dir`, and a readable primary
metric.
Shared and derived SFT/GRPO cache hits are only accepted when `meta.json`
matches the expected schema/payload, non-empty row counts, and the actual JSONL
row counts. The strict scan also parses every JSONL row and checks candidate
field alignment, non-empty candidate sets, non-empty gold masks, and token/
attention length consistency for tokenized caches. Shared/SFT rows must also
carry stable `group_id` and `gold_aids` fields that agree with `gold_mask`, so
decision-level evaluation cannot merge unrelated states under an empty group
key. Tokenized SFT/GRPO caches also fail by default if any gold candidate was
truncated (`CACHE_FAIL_ON_GOLD_TRUNCATION=1`). Derived cache hits also verify
the selected shared cache key.
`STRICT_CACHE_HIT_ROW_COUNTS=0` can skip the JSONL line-count comparison for
emergency diagnosis, but paper runs should keep the default strict mode.

- Shared-point cache schema:
  `shared_point_dataset_cache_v8_strict_structure_gold`
- SFT cache schema:
  `sft_dataset_cache_v12_tokenized_gold_aids_guard`
- GRPO cache schema:
  `grpo_dataset_cache_v10_tokenized_gold_aids_guard`
- Default local cache root:
  `artifacts/lambda_drt_runtime/cache/lambda_DRT/grouped_dataset_cache`

Cache keys include:

- dataset name and provider name
- train/dev/test SHA256 hashes
- `max_examples`
- `MAX_SYMBOLIC_CANDIDATES_TRAIN` and `MAX_SYMBOLIC_CANDIDATES_EVAL`
- `BASE_MODEL` and `MAX_LEN` for tokenized SFT/GRPO caches
- decision-step guard settings
- candidate-order randomization settings

This means a cache built with one guard mode, candidate-order seed, or
train/eval symbolic-candidate cap will not be silently reused by a run with
different settings.
The schema was bumped after the `BIND_LAMBDA`/semantic reward fix, the strict
scope/discourse structure-gold fix, exact token-truncation tracking, and the
tokenized `gold_aids` guard because `gold_mask`, `semantic_pref`, and tokenized
candidate metadata are precomputed into the caches. Tokenized SFT/GRPO cache
builders also fail immediately if candidate/token alignment would remove all
gold candidates from a row, and they write `gold_aids` from the exact clipped
`gold_mask`/`aids` row that reaches disk; old caches must be rebuilt rather
than reused.
Supplying a stale or mistyped `--shared-cache-key` to `build_shared` or
`build_cache` is treated as an error before cache construction begins.

## Framework Objects

The framework is deliberately symbolic before it becomes neural.

- `SemType`, `AtomicType`, and `FuncType` represent simple semantic types such
  as `e`, `ev`, and `t`.
- `Var`, `Const`, `App`, and `Lambda` provide a small lambda-term vocabulary.
- `PartialDRS` stores refs, conditions, attachments, boxes, discourse segments,
  and structural links.
- `SequentialState` stores the current task, mutable `data`, step count,
  `PartialDRS`, pending semantic units, available targets, constructed refs and
  events, action history, and oracle trace metadata.
- `SequentialAction` stores a stable action id, kind, payload, typed signature,
  input/output type hints, and optional target ids.
- `Provider` is the task adapter interface: parse examples, initialize state,
  enumerate actions, verify/apply transitions, build oracle traces, provide
  gold action ids, and score graded semantic preferences.

## SBN Graph Parsing

`FullDRTSemanticProvider._parse_sbn_graph()` is the bridge from PMB SBN text to
the transition system.

- Concepts match tokens like `lemma.n.01`, `lemma.v.01`, `lemma.a.01`,
  `lemma.r.01`, or `lemma.s.01`.
- Each concept receives a stable `node_i` uid and a normalized lemma.
- Relation tokens followed by offsets such as `+1`, `-2`, `<1`, or `>1` become
  edges when the target concept is in range and the relation is semantic.
- Non-semantic comparison relations such as `EQU`, `NEQ`, `MOR`, `LES`, and
  `APX` are ignored by the semantic edge parser.
- Relation families are normalized into:
  `scope_disambiguation`, `discourse_relation`, `anaphora_resolution`,
  `temporal_attachment`, `modifier_attachment`, `argument_structure`,
  `prepositional_attachment`, or generic `semantic_relation`.

## Transition System

The current transition system constructs full lambda-DRT style structure, not
only PP attachment.

1. `init_state()` creates unresolved node units and edge units from the SBN
   graph, initializes an empty `PartialDRS`, and stores the oracle trace.
2. If unresolved nodes remain, `enumerate_actions()` exposes only the next
   canonical node. Node introduction is auto-applied and no longer becomes a
   learned scheduling decision. Verbal concepts use `INTRODUCE_EVENT`; all
   other concepts use `INTRODUCE_ENTITY`.
3. `verify_and_apply()` introduces refs named `e1`, `e2`, ... for events and
   `x1`, `x2`, ... for entities, adds the lexical predicate condition, records
   `concept_idx -> rid`, and marks the node resolved.
4. Once nodes are introduced, `enumerate_actions()` exposes only the next
   canonical legal edge. Edge introduction is also auto-applied; the semantic
   decision is deferred to target binding. Edge action kinds are
   `ADD_ARGUMENT_EDGE`, `ADD_MODIFIER_EDGE`, `ADD_TEMPORAL_EDGE`,
   `BIND_ANAPHORA`, `RESOLVE_SCOPE`, `ADD_DISCOURSE_EDGE`, or
   `ADD_SEMANTIC_EDGE`.
5. Applying an edge action does not immediately bind the target. It marks the
   edge resolved and creates a lambda slot containing relation family,
   anchor rid, gold target rid, optional structure kind, and binding state.
6. Lambda slots use mixed scheduling: scope/discourse structure slots are
   resolved stack-first, while plain relation slots are resolved FIFO.
   Argument-structure slots propose `BIND_ROLE_TARGET`; other plain relation
   slots propose `BIND_LAMBDA`; anaphora slots propose `BIND_ANAPHORA_TARGET`;
   scope slots propose `OPEN_SCOPE_BOX`, `LINK_BOX`, `BIND_SCOPE_TARGET`, and
   `CLOSE_SCOPE_BOX`; discourse slots propose `INTRODUCE_DISCOURSE_SEGMENT`,
   `LINK_BOX`, and `BIND_SCOPE_TARGET`.
7. Binding adds a condition such as `<relation>_rel(anchor, target)`. Scope and
   discourse binding also adds structure links from anchor to box/segment and
   from box/segment to target.
8. `FINISH` is legal only when all semantic units and lambda slots are
   resolved.
9. `is_well_formed()` requires `done=True`, no unresolved units, no unresolved
   lambda slots, at least one constructed ref/event, all scope boxes closed,
   and valid structural links.

The action ids include the state step, so they are stable inside a decision
state but not intended as global semantic labels across unrelated states.

## Oracle And Supervision

`build_oracle_trace()` deterministically constructs the teacher trajectory:

- introduce all nodes in parsed concept order
- introduce all edges in parsed edge order
- resolve scope/discourse slots stack-first and plain relation slots FIFO
- open/link/bind/close boxed scope where needed
- introduce/link/bind discourse segments where needed
- bind normal role targets otherwise
- finish

`gold_action_ids()` maps the current legal action set onto the current oracle
step. It first tries exact matches on action kind, slot uid, target rid, or
structure uid, then falls back to looser slot-only or kind-only matches, and
finally uses a deterministic fallback action id if no oracle-equivalent legal
action can be found.

`semantic_preference_score()` is graded supervision in `[0, 1]`.

- Exact oracle-equivalent action: `1.0`
- Wrong action kind: `0.0`
- Binding actions get partial credit for correct slot and compatible target
  type.
- Scope/discourse structural actions get partial credit for correct slot and
  structure uid.
- Node and edge actions get partial credit for matching POS, predicate,
  relation, or relation family.

## Decision Points

`RolloutEngine.decision_points_from_example()` is the main data-construction
loop.

- It uses teacher forcing: after recording an ambiguous decision point, the
  engine applies one gold action and continues.
- States with exactly one legal transition are auto-applied and are not
  training points.
- States where all legal actions are gold are skipped as non-informative.
- A fixed or dynamic decision-step guard can stop very long examples.
- A no-progress guard can stop repeated canonical states or transitions that do
  not change the canonical signature.
- Candidate order can be randomized with a stable hash of state signature and
  action id to reduce first-action leakage.
- Symbolic candidate caps are split by use case. Training and decision-level
  eval use `MAX_SYMBOLIC_CANDIDATES_TRAIN` and
  `MAX_SYMBOLIC_CANDIDATES_EVAL`; by default both resolve to the same value
  through `MAX_SYMBOLIC_CANDIDATES` and currently default to `8`. Trajectory
  decode/generation uses `MAX_SYMBOLIC_CANDIDATES_INFER`, whose default `0`
  means full symbolic recall rather than truncation.

## Shared, SFT, And GRPO Rows

The shared cache is the canonical expanded training representation:

- `texts`: encoded `(state, action)` prompts for every candidate
- `gold_mask`: boolean multi-positive labels
- `aids`: action ids
- `kinds`: action kinds
- `semantic_pref`: graded semantic preference per action
- `backtrack_cost`: expected rollback cost per action
- `families`: relation/action family per action
- `group_id`: sentence id plus step
- `gold_aids`: JSON string of gold action ids

The SFT cache tokenizes the grouped `texts` into `input_ids` and
`attention_mask` while keeping `gold_mask`, `aids`, `kinds`, `group_id`, and
`gold_aids`. It also stores sampled `input_lens` and `truncated` flags so
prompt truncation can be monitored.

The GRPO cache tokenizes only train shared points and keeps `gold_mask`,
`semantic_pref`, `backtrack_cost`, `families`, and `aids`.

## Prompt And Model

`PromptEncoder` renders each state-action pair as a candidate-scoring prompt.
The state text includes sentence, step, decision focus, partial semantic
skeleton, unresolved semantic items, pending lambda bindings, available
attachment sites, and previous decisions. The action text includes an atomic
action token, action kind, decision family, structure node, typed signature,
lambda-DRT fragment field, schema id field, and evidence support field.

The model is an action scorer:

```text
score(s, a) = scalar_model(prompt(s, a))
pi(a | s) = softmax(score(s, a_1), ..., score(s, a_K))
```

`QwenActionScorer` loads a text backbone, pools the first token and masked mean
hidden state, concatenates them, and applies a scalar linear scorer. The model
output is a raw scalar logit-like score; softmax is computed outside the model
only when a grouped loss, policy distribution, or decision-level metric needs
to compare candidates from the same state. Training uses LoRA/QLoRA via PEFT.
Action tokens such as `<A_INTRO_EVENT>`,
`<A_ADD_ARG>`, `<A_SCOPE>`, `<A_BIND_ROLE>`, `<A_BIND_ANA_TARGET>`, and
`<A_FINISH>` are added to the tokenizer when missing. The default `MAX_LEN` is
now `8192`; it remains overrideable through the `MAX_LEN` environment variable.
The prompt renders the candidate action before the long state description so
candidate-discriminative fields are less likely to be truncated.

## SFT Objective

SFT is grouped, not independent binary classification at evaluation time.

`compute_grouped_sft_loss()` reshapes flat scores into `(B, Kmax)`, masks
padding actions, and uses a multi-positive softmax loss:

```text
loss = -(logsumexp(scores over gold actions) - logsumexp(scores over legal actions))
```

This directly optimizes probability mass over the gold action set. It also
logs gold probability mass and whether top-1 is gold.

## GRPO Reward And Loss

GRPO uses the same grouped action scorer. `RLCFG.group_size` is the number of
decision states per batch, not the number of actions.

Binding reward is unified across `BIND_ROLE_TARGET`, `BIND_SCOPE_TARGET`,
`BIND_ANAPHORA_TARGET`, and `BIND_LAMBDA`: exact slot+target receives `1.0`;
same-slot but wrong-target candidates receive only a small graded preference
from target class/type compatibility. This keeps wrong bindings from looking
near-gold while preserving a weak semantic shaping signal.

Gold masks are strict: if the exact gold action is absent from the legal
candidate set, no fallback action is marked gold. `check_cache` and
`audit_cache` surface those zero-gold rows so candidate-cap/provider bugs are
fixed before training rather than converted into false positives.

Default coefficients in code:

- `kl_coef = 0.0`
- `conf_coef = 0.1`
- `entropy_coef = 0.005`
- `semantic_coef = 0.35`
- `backtrack_coef = 0.25`
- `sft_anchor_coef = 0.05`
- forward wrong-action cost: `1.0`
- lambda wrong-action cost: `0.6`

Common tensors:

- `probs`: policy distribution over legal actions
- `gold_mask`: oracle-equivalent actions
- `confidence = sum(probs * gold_mask)`
- `semantic_baseline`: mean semantic preference over legal actions
- `wrong_mask`: legal non-gold actions
- `backtrack_cost`: per-action rollback-cost prior

In `expectation` mode, no sampling is used and KL is forced to zero:

```text
expected_sem = sum(probs * semantic_pref)
semantic_advantage = expected_sem - semantic_baseline
expected_backtrack = sum(probs * wrong_mask * backtrack_cost)
reward_state =
    confidence
    + conf_coef * (confidence - 0.5)
    + semantic_coef * semantic_advantage
    - backtrack_coef * expected_backtrack
loss =
    -mean(reward_state)
    - entropy_coef * entropy
    + sft_anchor_coef * grouped_sft_loss
```

In `sample` mode, one action is sampled per state:

```text
action_correct = gold_mask
action_semantic_advantage = semantic_pref - semantic_baseline
action_backtrack = backtrack_cost * (1 - action_correct)
action_reward =
    action_correct
    + semantic_coef * action_semantic_advantage
    - backtrack_coef * action_backtrack
advantage = chosen_reward - sum(detached_probs * action_reward)
loss =
    -mean(clipped_normalized_advantage * logprob(chosen))
    - conf_coef * mean(confidence - 0.5)
    - entropy_coef * entropy
    + sft_anchor_coef * grouped_sft_loss
    + optional KL(policy || ref)
```

The policy adapter is initialized from the SFT adapter. The reference adapter is
loaded from the same SFT checkpoint and frozen. Only the `policy` LoRA weights
and `modules_to_save.policy` parameters remain trainable. In the current
direction-testing setup, `kl_coef` remains `0.0`; the SFT anchor is not KL and
only preserves a light grouped-SFT pull toward the supervised ranking.

## Decoding And Backtracking

Trajectory evaluation uses semantic-action decoding, not token decoding.

`decode_with_backtracking()` keeps a stack of alternative semantic transitions.
Scores are shaped by local model score plus progress bonuses:

- reducing unresolved work gets `DECODE_PROGRESS_BONUS_SCALE`
- closing/linking/binding actions get `DECODE_CLOSE_ACTION_BONUS`
- `FINISH` gets `DECODE_FINISH_ACTION_BONUS`
- complete well-formed states get `DECODE_WELL_FORMED_BONUS`

Backtracking is bounded by:

- `BacktrackCFG.branch_width`
- `BacktrackCFG.max_backtracks_total`
- `BacktrackCFG.max_retries_per_state`
- separate enable flags for forward and lambda stages

Retrying a stored alternative subtracts a small stage-specific penalty. Beam
decoding also exists, but backtracking is the default trajectory evaluator.

For generation-style trajectory decode, the symbolic candidate set is not
limited by the training cap by default. `_score_actions_for_state()` scores
candidate actions in chunks of `INFER_SCORE_CHUNK_SIZE` candidates, defaulting
to the training cap, and then compares the raw scores globally. Chunk-local
softmax probabilities are not used for cross-chunk ranking.

## Evaluation Metrics

Decision-level evaluation reports:

- top-1 accuracy over grouped candidate sets
- macro precision, recall, and F1 over action ids
- random top-1 expected baseline
- first-action baseline
- candidate count and gold-set size means
- action-kind top-1 and kind-level macro metrics
- relation-family top-1, family-level macro metrics, and per-family top-1
  diagnostics

Trajectory evaluation reports:

- exact trajectory accuracy under oracle-step replay
- semantic-equivalence accuracy using an alpha-normalized canonical DRS
  signature over refs, conditions, attachments, boxes, discourse segments, and
  structure links
- semantic-signature precision, recall, and F1 over canonical DRS atoms
- gold replay success rate for the reference DRS used by semantic-equivalence
  metrics
- decode completion rate, emergency step-cap rate, and average pruned revisit
  count, so search failures are separated from semantic scoring failures
- well-formedness rate
- legality pass rate
- average trajectory length
- average total/forward/lambda backtracks

## Guard And Hard-Case Tools

`src/guard_hit_dataset_builder.py` scans PMB splits for examples likely to hit
the decision-point guard. It computes static graph features from the SBN graph,
uses `node_count + 2 * edge_count + 1` as a fast overflow predictor, and can
optionally replay examples with the real transition engine for validation. It
writes per-split guard-hit JSONL files, id lists, `summary.json`,
`analysis.md`, and an archive.

`src/hard_case_trainset_exporter.py` uses guard-hit ids to export:

- `hard_only/`: hard rows split into train/dev/test
- `mixed/`: normal plus hard train set, with original dev/test copied through

`src/stratified_subset_exporter.py` builds a fast PMB subset containing all hard
rows plus sampled gold/silver/copper/bronze rows, stratified by
`language x semantic_relation`.

`src/fixed_jsonl_sampler.py` creates a deterministic fixed-size JSONL sample,
currently used by `src/startcode` for dev evaluation.

`src/disjoint_paper_split_exporter.py` creates leakage-reduced paper splits by
protecting test first, then dev, then train. By default it removes train/dev
rows whose `sid` or normalized text overlaps a protected held-out split:

```bash
python src/disjoint_paper_split_exporter.py \
  --train artifacts/train_subsets/pmb_subset_g5000_s700_c300_b150_hardall/subset/train.jsonl \
  --dev artifacts/train_subsets/pmb_subset_g5000_s700_c300_b150_hardall/subset/dev.fixed_n256_s42.jsonl \
  --test artifacts/train_subsets/pmb_subset_g5000_s700_c300_b150_hardall/subset/test.jsonl \
  --out-dir artifacts/train_subsets/pmb_subset_g5000_s700_c300_b150_hardall/paper_disjoint
```

The exporter also writes `configs/subset.env` under the output directory, so
paper runs can set `PMB_SUBSET_ENV=<out-dir>/configs/subset.env` and avoid
accidentally training on the older fast subset. Its `manifest.json` includes
post-export overlap, duplicate, and missing-key readiness flags for the
selected disjointness keys.

Before any paper run, write a provenance manifest and inspect the leakage
flags:

```bash
python -m src.lambda_DRT --cmd provenance_manifest --dataset pmb
```

After rebuilding the current-schema cache, write cache baselines:

```bash
python -m src.lambda_DRT --cmd baseline_cache --dataset pmb --shared-cache-key <shared_cache_key>
```

If `provenance_manifest` reports `has_sid_overlap` or
`has_normalized_text_overlap`, treat that as a protocol blocker for headline
test results unless the overlap is intentionally documented and excluded from
final evaluation.

`src/research_experiment_matrix.py` writes the multi-seed and ablation command
matrix for the rebuilt paper cache:

```bash
python src/research_experiment_matrix.py \
  --shared-cache-key <shared_cache_key> \
  --candidate-order-cache-key <candidate_order_ablation_cache_key> \
  --candidate-cap-cache-key <candidate_cap_ablation_cache_key> \
  --out artifacts/lambda_drt_runtime/research_experiment_matrix.json \
  --write-shell artifacts/lambda_drt_runtime/research_experiment_matrix.sh
```

The default matrix runs SFT and GRPO for seeds `13`, `42`, and `101`, plus
single-seed GRPO ablations for semantic reward, backtrack reward, and SFT
anchor. Ablation commands explicitly set the non-ablated reward coefficients
to the main-run defaults so ambient shell variables cannot change the control.
The result reporter/readiness gate also checks the complete expected GRPO
configuration for each ablation, not only the single ablated field, so manual
runs with stray reward, update-mode, entropy/confidence, or candidate settings
are rejected.
The matrix explicitly sets core train-loop knobs (`SFT_EPOCHS`,
`SFT_BATCH_SIZE`, `GRPO_EPOCHS`, and `GRPO_GROUP_SIZE`) for the same reason.
`src/startcode` supplies the paper default `SFT_EVAL_BATCH=8`, and the
reporter/readiness gate checks SFT learning rate, gradient accumulation, and
eval batch size against the paper defaults.
Matrix commands set `GRPO_REF_SEED`, and `src/startcode` defaults
`GRPO_REF_SEED` to the current `SEED`, so GRPO auto-resolves an SFT checkpoint
from the same seed unless `GRPO_REF_BEST_DIR` is explicitly supplied. GRPO
checkpoint resolution also filters by the target shared-cache key, and matrix
separate-cache ablations set `GRPO_REF_EXPERIMENT_TAG` after training a matching
SFT reference on that ablation cache. The data/cache seeds
(`CANDIDATE_ORDER_SEED`, `PMB_DEV_FIXED_SAMPLE_SEED`, and `EVAL_SUBSET_SEED`)
stay fixed across model seeds so all main runs reuse the same cache and
evaluation subsets. Matrix commands also set `EXPERIMENT_TAG`; run directories
and W&B run names include the tag, seed, and microsecond timestamp to avoid
accidental overwrite and make report aggregation stable.
Docker matrix commands pass through `HF_TOKEN`, `WANDB_API_KEY`,
`WANDB_PROJECT`, `WANDB_ENTITY`, `PMB_SUBSET_ENV`, and explicit
`PMB_TRAIN_PATH`/`PMB_DEV_PATH`/`PMB_TEST_PATH` from the host environment, so
paper-disjoint split selection is preserved inside the container.
`SFT_CHECKPOINT_SEED_STRICT=1` is the default, so a GRPO run with
`GRPO_REF_SEED` and a selected shared cache fails instead of silently falling
back to a different seed's or different cache's SFT checkpoint.
Even when `--ref-best-dir` is supplied manually, GRPO verifies by default that
the referenced SFT run reports the same `shared_cache_key`
(`GRPO_REF_REQUIRE_CACHE_MATCH=1`).
Automatic latest-checkpoint resolution also requires a completed run by default
(`REQUIRE_COMPLETE_CHECKPOINT_RUNS=1`), meaning a run must have
both `compute_summary.json` and final `status.json` stage `done`. Pass
`--ref-best-dir` explicitly for manual debugging from an unfinished adapter.
Per-tag protocol fingerprints include cache/model/training settings plus
trajectory-evaluation limits, subset seeds, and decode/backtracking knobs, so
report aggregation rejects runs evaluated under different trajectory protocols.
Checkpoint resolution and explicit adapter loading require both
`adapter_config.json` and an adapter weight file, preventing half-written
adapter directories from being selected.
Checkpoint helpers also remap recorded Docker absolute paths below
`lambda_DRT` onto the current local cache root before using `best.json`, so
running host-side tooling after a container run does not fall back from the
true best epoch to the latest epoch.
For SFT, a supplied `--ref-best-dir` must contain adapters; use
`--ref-best-dir BASE` to mark an intentional from-scratch run.
SFT and GRPO now fail before training if any train/eval DataLoader has zero
batches. In particular, GRPO's `drop_last=True` train loader will not silently
produce a zero-step run when `GRPO_GROUP_SIZE` exceeds available train points.

Candidate-order and train/eval candidate-cap mismatch ablations are listed in
the generated matrix metadata as separate-cache ablations because both settings
are part of the shared cache key. If `--candidate-order-cache-key` or
`--candidate-cap-cache-key` is provided, the generated shell script includes the
corresponding cache-build command, a matching SFT reference run, and then the
GRPO ablation command with the correct `EXPERIMENT_TAG` and reference filters.
Those arguments must be the actual computed shared-cache hash keys for the
corresponding ablation config, not human-readable labels; leave them empty
until the ablation config's expected key has been computed.
Generated Docker cache-build commands do not request `--gpus all`; SFT/GRPO
training commands do.

After the matrix has run, aggregate paper tables and error-analysis buckets:

```bash
python src/research_result_reporter.py \
  --root artifacts/lambda_drt_runtime/cache/lambda_DRT \
  --out artifacts/lambda_drt_runtime/research_report.json \
  --md artifacts/lambda_drt_runtime/research_report.md
```

The reporter only counts completed runs whose `status.json` stage is `done`,
whose `best_dir` still exists, and whose headline metrics are present;
initializing or crashed run directories are ignored. If a run recorded an
absolute Docker path such as `/workspace/artifacts/...`, the reporter remaps
the suffix below `lambda_DRT` onto the `--root` checkout before deciding that
the checkpoint is missing. It summarizes each
experiment tag by seed, mean/std for headline metrics, semantic-signature F1,
trajectory accuracy, and decision-level error buckets by candidate-set size,
gold action kind, and relation family. Error analysis is also grouped by
experiment tag, so SFT, GRPO, and ablations are not mixed into one diagnostic
distribution. Default error-analysis discovery prefers prediction files under
the selected `best_dir` before falling back to run-root prediction files. If a
tag/seed has been run more than once, paper summaries use
the latest run for that seed and preserve older reruns in the JSON report for
traceability. It also carries each run's `shared_cache_key` into tag summaries,
so the readiness gate can catch mixed-cache paper tables.
Default error-analysis inputs exclude separate-cache SFT reference runs
(`sft_ref_*`) because those runs exist only to initialize the corresponding
GRPO ablation, not as standalone reported systems.
For GRPO tags, the reporter also records tag/config mismatches, such as a
`grpo_ablate_semantic_reward` run whose `semantic_coef` is not zero. The
expected GRPO control config also pins update mode, epochs, group size,
learning rate, KL settings, confidence/entropy shaping, backtrack costs, and
candidate settings, so a whole experiment group cannot silently drift away
from the paper recipe. SFT and separate-cache SFT reference runs also have an
expected training config for epochs, micro-batch size, learning rate, gradient
accumulation, and eval batch size. Main-cache SFT runs use the main candidate
settings; separate-cache SFT references inherit the corresponding
candidate-order or candidate-cap ablation settings. For every tag, it records a
protocol fingerprint and the readiness gate fails if selected seed runs under
the same tag disagree on cache keys, model, candidate caps, reward
coefficients, epochs, batch sizes, or learning rates.
Headline SFT/GRPO readiness also requires `test_gold_replay_success_rate` and
`test_decode_complete_rate` to be complete across all reported seeds.

Per-run `multi_seed_summary.json` follows the same grouping principle: it only
summarizes completed runs from the same experiment group, deduplicates
repeated runs by seed, reports sample standard deviation, and carries the
selected runs' shared-cache keys plus protocol fingerprints so local summaries
also expose mixed-protocol runs. Final prediction JSONL, cache metadata, audit
JSON, reporter outputs, and readiness-gate outputs are written atomically
through temporary files.

Before freezing a submission, run the readiness gate:

```bash
python src/research_readiness_gate.py \
  --root artifacts/lambda_drt_runtime/cache/lambda_DRT \
  --report artifacts/lambda_drt_runtime/research_report.json \
  --out artifacts/lambda_drt_runtime/research_readiness_gate.json \
  --strict
```

It fails if provenance/audit/baseline artifacts are missing, held-out leakage
or within-split missing/duplicate keys are still present, `BIND_LAMBDA` coverage is absent,
cache audit or baseline artifacts do not cover non-empty train/dev/test splits,
main-run cache keys disagree across provenance/audit/baseline/report,
three-seed SFT/GRPO runs are missing, or required GRPO ablations, including
the separate-cache candidate-order and candidate-cap comparisons plus their
matching SFT reference runs, have not been executed with complete headline
metrics. Reward-only GRPO ablations must reuse the main shared cache, while
candidate-order and candidate-cap ablations must use a distinct shared cache
and a same-seed SFT reference on that cache, so reward effects,
candidate-generation effects, and warm-start effects stay separable. The gate
also rejects unexpected experiment tags in the submission report, keeping
diagnostic runs out of paper tables unless they are explicitly added to the
protocol. When multiple audit artifacts exist, the gate prefers the latest
provenance/audit/baseline file whose shared-cache key matches the reported main
SFT/GRPO cache key before falling back to newest-file selection.

## Migration Artifacts

The 5080 migration path is documented in `MIGRATION_5080_COMMANDS.txt` and
mirrored in `migration.txt` for quick copying. The current route moves these
assets separately:

- Docker image: `compositional-semantics:5080-cu128`
- Runtime cache: `artifacts/lambda_drt_runtime/cache`
- Default startcode subset:
  `artifacts/train_subsets/pmb_subset_g5000_s700_c300_b150_hardall`

The Docker image should be loaded with `docker load`, while the migrated
repository should be bind-mounted into the container with
`-v "$PWD:/workspace" -w /workspace`. This keeps the container's `/opt/venv`
environment but runs the latest rsynced project code; otherwise every code
change would require rebuilding and re-exporting the image. After the current
schema/reward fixes, rebuild cache once and migrate that rebuilt cache rather
than the older pre-fix cache. On the 5080 host, verify GPU runtime wiring with:

```bash
docker run --rm --gpus all compositional-semantics:5080-cu128 \
  python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

If Docker reports that it cannot select a GPU device driver, the missing piece
is the host NVIDIA Container Toolkit / Docker GPU runtime rather than the
project image itself.

## Secondary Review Notes

The most recent pass focused outside the already-reviewed `lambda_DRT.py`
reward/cache core.

- `src/startcode` was the main migration risk: it depended on a hard-coded
  subset config under `artifacts/train_subsets/`. It now accepts pre-set PMB
  paths and fails early with a clear message when the default subset config is
  missing.
- `src/stratified_subset_exporter.py` now falls back from missing
  `split_variant` to the PMB `source_file` path, matching
  `src/hard_case_trainset_exporter.py`. Without this, converted rows that only
  carried `source_file` could be silently excluded from gold/silver/copper/
  bronze sampling buckets.
- The `src/semantic` package remains an auxiliary ACE/PyDelphin prototype. It
  is not the active full-DRT training path and its ACE/ERG assets are not part
  of the Docker image.
- `data_preprocessing/*` contains legacy political-tweet data scripts. They
  are outside the PMB lambda-DRT training path and should not be treated as
  migration-critical runtime code. In particular,
  `data_preprocessing/creating_ai_tweets.py` and
  `data_preprocessing/adversarial_ai_tweets.py` compute `ROOT` as one parent
  above this repository, so they should remain out of the current execution
  path unless they are separately redesigned.

## Relation To `src/semantic`

`src/semantic` implements a smaller package-local semantic pipeline:

```text
ACE/PyDelphin or fallback analyses
-> local semantic facts
-> canonical decision candidates
-> flat preference rows
```

That code still imports cleanly and `lambda_DRT.py` still imports several names
from it for compatibility, especially `PreferenceDatasetBuilder`. But the
current full-DRT runtime does not call `SemanticDecisionPipeline` to construct
training transitions. The current source of truth is
`FullDRTSemanticProvider` plus `RolloutEngine` in `src/lambda_DRT.py`.
