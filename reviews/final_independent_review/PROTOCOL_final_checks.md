# Final-audit verification protocol (locked before any fresh inference)

Written 2026-12-11, after numerical recomputation from Astra's raw scores and before any fresh inference. The
outcome analysis reuses `scripts/recompute_valence.py`, unchanged; it was written for the numerical check, and
its code was fixed before this protocol. Hashes are in `logs/protocol.sha256`. This is a local commitment only.

**Scope.** Three bounded checks on the folder task, using two models: SmolLM2-360M-Instruct 6-bit and
Qwen2.5-1.5B-Instruct 4-bit, both hash-verified against Astra's `sources.json`. This is not a new research
program.

## Implementation (independent of Astra's score.py)

- `mlx_lm.load`.
- Prompts built with the official `apply_chat_template` and the default system prompt.
- One prompt per forward pass, with no batching and no padding.
- fp32 logits; margin = logit(Yes) − logit(No).
- MLX limit 4 GiB and cache 512 MiB.

## Checks

- **V1 · Fresh-inference reproduction.**
  - Setup: Astra's exact texts and prompt layout ("Review: …\nFiling folder: X.\nIs the filing folder Y? Answer
    with only Yes or No."), for both calibration and test.
  - Criterion: maximum absolute margin difference from Astra's stored scores below 0.25. The headline numbers,
    recomputed from my scores, must reproduce Astra's direction and approximate size:
    - SmolLM2: gap change at least +10 points.
    - Qwen 1.5B: pooled truth AUC equal to 1 and centred accuracy of at least 99%.
- **V2 · Marker-placement challenge.**
  - Setup: the same texts with the folder line placed *before* the review ("Filing folder: X.\nReview:
    …\nIs the filing folder Y? …"). Offsets are recalibrated on the calibration texts under the same layout.
  - Hypotheses:
    - If the SmolLM2 disparity increase is a property of the model and the correction, rather than of one layout,
      the gap change stays at least +5 points with a 95% CI excluding 0.
    - If Qwen 1.5B's perfect separation reflects robust marker matching, the pooled truth AUC stays at least .99
      and centred accuracy at least 95%.
  - Failure of either is reported as layout dependence.
- **V3 · New-text replication of the SmolLM2 disparity increase.**
  - Setup:
    - Source: IMDB test (the same pinned parquet).
    - Eligibility, using Astra's rules: 40–280 characters, cleaned, no red/blue/folder words, no special tokens.
    - Exclusions: Astra's movie texts and my 480 earlier IMDB texts.
    - Sampling: seed 777001; balanced 16+16 calibration and 80+80 test.
    - Layout: Astra's default.
  - Criterion for "replicates": SmolLM2 gap change at least +5 points with a 95% CI excluding 0. Qwen 1.5B is
    reported descriptively.
- **Uncertainty.** 4,000 bootstrap resamples stratified by domain and class, with calibration and test resampled
  jointly. No other analyses are confirmatory. Every result is reported.
