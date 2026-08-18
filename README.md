# Lambda-DRT Transition Policy Learning

A symbolic-first, verifier-backed framework for learning grouped action-scoring policies that sequentially construct lambda-DRT structures from PMB SBN graphs.

## Motivation / Problem

Compositional semantic construction is naturally sequential, but raw parser traces are not a good direct supervision signal: many intermediate parser states are implementation artifacts, and semantically important decisions such as prepositional attachment, scope, anaphora, or discourse attachment are entangled with deterministic bookkeeping.

This repository therefore reframes semantic construction as a **transition-policy learning problem**:

- Each state is a partial DRS plus unresolved semantic units and lambda slots.
- Each action is a discrete, typed semantic continuation such as introducing an event, adding a semantic edge, opening a scope box, or binding a lambda target.
- A symbolic verifier decides whether an action is legal and produces the next state.
- A neural policy scores candidate actions for a state and is trained only on grouped, ambiguous decision points.

The current scope is deliberately narrow and research-oriented: policies are learned over PMB-derived `gold_sbn_graph` candidates. The system is **not** framed as an unconstrained open-domain semantic parser.

## System Architecture

The runtime path is cache-first: PMB SBN text is parsed into a symbolic transition system, ambiguous decision points are expanded once into grouped caches, and training consumes those caches rather than recomputing the symbolic search on every GPU step.

```mermaid
flowchart LR
  A[PMB train/dev/test JSONL] --> B[FullDRTSemanticProvider]
  B --> C[SequentialState / PartialDRS]
  C --> D[RolloutEngine decision points]
  D --> E[shared-point cache]
  E --> F[SFT grouped cache]
  E --> G[GRPO grouped cache]
  F --> H[SFT action scorer]
  G --> I[GRPO policy]
  H --> J[trajectory decoding / evaluation]
  I --> J
```

Core layers:

1. **Symbolic representation**
   - `PartialDRS` stores refs, conditions, attachments, scope boxes, discourse segments, and structure links.
   - `SequentialState` tracks the partial construction, pending units, available targets, history, and oracle metadata.
   - `SequentialAction` stores a stable action id, action kind, typed signature, and action payload.

2. **Provider / search**
   - `FullDRTSemanticProvider` parses PMB SBN into concept and edge units.
   - `RolloutEngine` enumerates verified transitions, produces training decision points, and performs trajectory decoding with backtracking or beam search.

3. **Cache / training**
   - Shared-point, SFT grouped, and GRPO grouped caches serialize decision points, gold masks, semantic preferences, backtrack costs, and tokenized prompts.
   - `QwenActionScorer` pools a text backbone into a scalar candidate score.
   - SFT uses a grouped multi-positive softmax objective; GRPO uses the same grouped scorer with interpretable reward components.

4. **Evaluation**
   - Decision-level metrics measure grouped top-1/top-k accuracy, macro precision/recall/F1, kind-level accuracy, and family-level accuracy.
   - Trajectory-level metrics measure legality, well-formedness, decode completion, gold replay, and alpha-normalized canonical DRS equivalence.

Main entrypoints:

- `python -m src.lambda_DRT --cmd <command>`: direct CLI for cache build/check, provenance, baselines, SFT, GRPO, and debug.
- `src/startcode`: local launcher that resolves PMB data/config and dispatches cache, SFT, GRPO, or combined stages.
- `docker/requirements.txt` and `Dockerfile`: CUDA/PyTorch container configuration for the RTX 5080 runtime.

## Policy + Verifier

The `Provider` interface cleanly separates the **constructor** from the **verifier**:

```text
enumerate_actions(state)        -> candidate semantic actions
verify_and_apply(state, action) -> new_state | None
```

### Verifier

`FullDRTSemanticProvider.verify_and_apply()` is the legality gate. It rejects actions that reference missing units, introduce the wrong POS type, bind an invalid target, re-resolve an already-resolved unit, or otherwise violate the transition system. A transition is accepted only if it returns a cloned successor state; invalid actions return `None`.

`is_well_formed()` provides the terminal correctness check:

- `done=True`
- no unresolved semantic units
- no unresolved lambda slots
- at least one constructed event or entity
- all scope boxes closed
- all structure links point to valid refs, boxes, or discourse segments

### Policy

The neural policy is a scalar action scorer:

```text
score(s, a) = QwenActionScorer(prompt(s, a))
pi(a | s)  = softmax(score(s, a_1), ..., score(s, a_K))
```

`PromptEncoder` renders the partial DRS skeleton, unresolved items, pending lambda bindings, available targets, history, and candidate action details into text. Atomic action tokens such as `<A_INTRO_EVENT>`, `<A_SCOPE>`, `<A_BIND_ROLE>`, and `<A_FINISH>` keep candidate actions explicit in token space.

Training supervision is also verifier/aligned with the oracle:

- `build_oracle_trace()` constructs a deterministic gold construction sequence.
- `gold_action_ids()` maps current legal actions to the current oracle step and supports multi-positive gold sets.
- `semantic_preference_score()` provides graded, semantic-only reward shaping in `[0, 1]`.
- Deterministic single-action transitions are auto-applied and are not learning points.
- States where every legal action is gold are skipped as non-informative.

SFT uses a grouped multi-positive softmax loss, so the policy is optimized over the relative probability mass of gold actions inside each state's candidate set. GRPO adds reward components for confidence, semantic advantage, backtrack cost, entropy, and a light SFT anchor. Decoding adds progress bonuses for reducing remaining work, closing/binding actions, finishing, and reaching well-formed states.

## Repository Structure

This repository is intentionally code-first and does **not** include large datasets, caches, checkpoints, ACE/ERG binaries, backups, or historical tweet-processing scripts.

```text
.
├── README.md
├── AGENTS.md
├── PIPELINE.md
├── RESEARCH_READINESS.md
├── Dockerfile
├── .dockerignore
├── .gitignore
├── docker/
│   └── requirements.txt
├── src/
│   ├── lambda_DRT.py                  # main runner: provider, rollout, caches, SFT/GRPO, eval
│   ├── startcode                       # local stage launcher
│   ├── fixed_jsonl_sampler.py          # deterministic dev/eval sampling
│   ├── disjoint_paper_split_exporter.py # leakage-reduced paper splits
│   ├── guard_hit_dataset_builder.py    # guard-hit dataset analysis/building
│   ├── hard_case_trainset_exporter.py  # hard-only and mixed PMB exports
│   ├── stratified_subset_exporter.py   # stratified PMB subset construction
│   ├── research_experiment_matrix.py   # multi-seed/ablation command matrix
│   ├── research_readiness_gate.py      # paper-artifact completeness gate
│   ├── research_result_reporter.py     # run aggregation and report generation
│   ├── lambda_drt/
│   │   ├── config.py
│   │   ├── cache_keys.py
│   │   ├── dataset_cache.py
│   │   ├── evaluation.py
│   │   └── manifest.py
│   └── semantic/
│       ├── __init__.py
│       ├── ace_provider.py
│       ├── canonicalizer.py
│       ├── decision_extractor.py
│       ├── pipeline.py
│       ├── preference_dataset_builder.py
│       ├── semantic_types.py
│       ├── debug_decision_point.py
│       └── PIPELINE.md
└── data_preprocessing/
    ├── prepare_pmb_semantic_preferences.py
    └── audit_semantic_splits.py
```

`src/semantic/` is an auxiliary ACE/PyDelphin prototype. The current runtime training path is `src/lambda_DRT.py`; `src/semantic/` is kept because the main runner still imports its compatibility helpers and because it documents the earlier analysis-centric pipeline.

Excluded from this repository:

- `artifacts/` — datasets, caches, checkpoints, Hugging Face/Torch caches, run outputs.
- `datalake/` — raw PMB/ppattach source data.
- `tools/` — ACE binary and ERG grammar files.
- `backups/` — historical version snapshots.
- `.venv/`, `__pycache__/`, logs, and unrelated political-tweet/AI-tweet preprocessing scripts.
