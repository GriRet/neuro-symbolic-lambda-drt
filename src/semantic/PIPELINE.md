# `src/semantic` Pipeline

This document describes only the package-local pipeline under `src/semantic`.
It is not the main full-DRT training path. The current runtime path lives in
`src/lambda_DRT.py` and is documented in the repository-root `PIPELINE.md`.

## Current Role

`src/semantic` is an ACE/PyDelphin-centered semantic analysis prototype and a
compatibility layer. It can still build canonical semantic decision points, but
the full training pipeline now uses `FullDRTSemanticProvider` and
`RolloutEngine` from `src/lambda_DRT.py`.

The one piece still used directly by `lambda_DRT.py` is
`PreferenceDatasetBuilder`, which converts grouped decision points into
row-style supervised examples in older helper paths.

The RTX 5080 Docker image does not package ACE binaries, ERG grammar files, or
the historical `tools/` tree. That is intentional: the current runtime path is
cache-first full DRT training from PMB JSONL/cache artifacts, not ACE-backed
online semantic parsing.

## Data Types

`semantic_types.py` defines the package-local objects:

- `LexicalContext`: sentence id plus a simple four-token lexical context:
  verb, noun, preposition, and preposition object.
- `SemanticAnalysis`: one parser or fallback analysis with derivation, MRS,
  and metadata.
- `LocalSemanticFact`: extracted local decision fact with decision type,
  attachment head, signature, and evidence.
- `DecisionCandidate`: canonical candidate with typed signature,
  lambda-DRT-style semantic form, supporting analyses, and evidence summary.
- `PipelineDiagnostics`: source, ACE/fallback flags, counts, and notes.
- `SemanticDecisionPoint`: context, analyses, facts, candidates, and
  diagnostics.

## Package Pipeline

`SemanticDecisionPipeline.build_decision_point(ctx)` runs:

```text
SemanticSearchSpaceGenerator.enumerate_analyses(ctx)
-> DecisionExtractor.extract_decision_facts(analyses, ctx)
-> Canonicalizer.canonicalize(facts, ctx)
-> SemanticDecisionPoint
```

The default max candidate count is `16`.

## Search Space Generation

`SemanticSearchSpaceGenerator` lives in `ace_provider.py`.

Preferred mode:

- Discover ACE from `ACE_BIN` or local `tools/ace/...`.
- Discover ERG from `ERG_DAT` or local `tools/erg/...`.
- Import PyDelphin lazily.
- Probe `ace -V` before enabling ACE.
- Reuse a long-lived `ACEParser`.
- Call `parser.interact(sentence)` with a configurable timeout.
- Convert each parser result into a generic `SemanticAnalysis` with
  derivation, MRS, tree, DMRS, score, and raw metadata.

Fallback mode:

- Used when ACE, ERG, or PyDelphin is unavailable or ACE parsing fails.
- Emits exactly two deterministic PP-attachment analyses:
  event attachment with `attach_head="V"` and entity attachment with
  `attach_head="N1"`.
- The fallback shared MRS contains simple verb, noun, preposition, and object
  predications.

Diagnostics expose whether ACE was enabled, whether fallback was used, analysis
counts, and any runtime/import errors.

## Decision Extraction

`DecisionExtractor` does not replay every parser-internal derivation step. It
extracts linguistically meaningful local facts from complete analyses.

Current handlers:

- `pp_attachment`
- `scope_disambiguation`
- `temporal_attachment`
- `modifier_attachment`
- `anaphora_resolution`
- `discourse_relation`
- `argument_structure`
- `prepositional_attachment`

Attachment head inference prefers `analysis.metadata["attach_head"]` when it is
`V` or `N1`. Otherwise it uses derivation/tree/raw text heuristics: event, VP,
or verb signals map to `V`; entity, NP, or noun signals map to `N1`; the
conservative default is `N1`.

## Canonicalization

`Canonicalizer` merges facts by signature and emits deterministic candidate
ordering.

For each unique fact signature it creates:

- `decision_type`
- `attach_head`
- `signature`
- `typed_signature`
- `semantic_form`
- supporting analysis ids
- evidence with support count, preposition lexeme, and source counts

Typed signatures are coarse semantic types, for example:

- PP to event: `<ev,t> -> <ev,t>`
- PP to entity: `<e,t> -> <e,t>`
- argument/modifier/anaphora/prepositional relation: `<e,e> -> t`
- temporal attachment: `<ev,t> -> <ev,t>`
- scope/discourse: `<t,t> -> <t,t>`

For stage-1 PP settings, canonicalization ensures at least two admissible
candidates by adding missing `N1` or `V` PP candidates with zero support.

## Preference Rows

`PreferenceDatasetBuilder.build_rows()` converts decision points into flat SFT
rows:

- `text`: encoder output for `(state, action)`
- `label`: `1.0` if action id is gold, otherwise `0.0`
- `group_id`: sentence id plus state step
- `aid`: action id
- `gold_aids`: JSON string
- `metadata`: decision type and stage

This builder is simple and flat. The current full-DRT SFT path in
`lambda_DRT.py` now prefers grouped point caches and a grouped softmax loss.

## Debug Tool

`debug_decision_point.py` reads PP-attachment-style examples, creates
`LexicalContext` objects, runs `SemanticDecisionPipeline`, and prints the
source, candidate count, candidate signatures, heads, support counts, and typed
signatures.

Example:

```bash
python src/semantic/debug_decision_point.py --pp-path datalake/ppattach/devset --limit 5
```

Set `ACE_BIN` and `ERG_DAT` to use real ACE/PyDelphin analyses. Without them,
the fallback generator is used and diagnostics will report fallback mode.

## Difference From The Main Pipeline

The package-local pipeline is analysis-centric:

```text
analysis -> fact -> canonical candidate
```

The main pipeline is transition-centric:

```text
SBN graph -> SequentialState -> verified Action transition
-> grouped decision point -> SFT/GRPO cache -> local CUDA training
```

For current reward details, boxed scope/discourse transition behavior,
backtracking decode, and cache-first training, read the root `PIPELINE.md`.

## Review Notes

- This package should remain import-clean without ACE, ERG, or PyDelphin. The
  fallback path is useful for smoke tests but should not be interpreted as the
  current supervision source.
- `PreferenceDatasetBuilder` is kept for compatibility with older flat-row
  helpers. New SFT/GRPO training should continue to use grouped point caches
  built by `lambda_DRT.py`.
