# SFT CoT Construction

`data_factory/sft-cot/` constructs CoT trajectories for supervised fine-tuning.

```text
candidate pool
    |
    v
deduplication
    |
    v
teacher CoT generation
    |
    v
hard-rule filters
    |
    v
LLM judge filters
    |
    v
fuse keep_high / keep_mid / reject
    |
    v
audit
    |
    v
export
```

Core files:

- `protocol.md`: step protocol, file conventions, and the SFT training-side
  prompt-protocol-v2 (topology rules + canonical prompt constants).
- `scripts/01_pool/`: candidate pool creation.
- `scripts/02_dedup/`: deduplication across sources.
- `scripts/03_build/`: teacher CoT generation pipelines, per dataset
  (`cgbench`, `finevideo`, `self_curated`).
- `scripts/04_filter/`: hard-rule filters and leakage checks.
- `scripts/05_judge/`: LLM judge filters.
- `scripts/06_fuse/`: fuse keep_high / keep_mid / reject and answer-mode
  topology repair.
- `scripts/07_audit/`: prompt-protocol compliance audit.
- `scripts/08_common/`: shared answer-mode repair utilities.
- `scripts/09_export/`: SFT export (lmms format, single-stage CoT rewrite).
- `prompts/`: teacher, judge, and SFT protocol prompt templates.
- `tests/`: contract tests for hard rules, judge payloads, fuse behavior,
  and prompt-protocol compliance.

Provider keys and model endpoints should be supplied through environment
variables or config files. Do not hard-code private endpoints or API keys.
