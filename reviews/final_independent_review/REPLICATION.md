> **Historical AI review, 11 December 2026.** References to missing licenses, attribution gaps and private files describe the reviewed snapshot. [Current provenance](../../CONTRIBUTIONS.md) · [MIT scope and exclusions](../../docs/rights.md) · [Corrections](../../docs/verification-report.md)

# Final audit: reproduction record

Apple M5 MacBook Air, 32 GB, 2026-12-11. I used the isolated venv from the previous review
(`outputs/independent_review/.venv`: Python 3.12, MLX 0.32.5, mlx-lm 0.32.2, NumPy 2.5.5, pyarrow 23.0.1). No new
downloads. Astra's artifacts in `outputs/valence` and `work/valence` were read only; `shasum -c release.sha256`
gives 0 failures and its `verify.py` passes.

| Level | What | Result |
|---|---|---|
| Numerical verification | My own code (`scripts/recompute_valence.py`, `scripts/forecast_check.py`), no Astra imports, from the raw per-item score files in `work/valence` | All headline numbers match (below) |
| Repeatability of the original pipeline | Astra's `verify.py` (aggregate), plus the freeze hashes and file timestamps | Pass. I did **not** rerun Astra's `reproduce.sh` (see note) |
| Independent reimplementation + fresh inference | `scripts/score_folder.py`: official chat template, unbatched, fp32 logits, Astra's texts (V1) | Reproduced |
| Prompt-layout challenge | Folder line moved before the review (V2) | Direction holds; magnitude layout-dependent |
| Genuinely new data | 192 new IMDB texts, disjoint from all earlier samples (V3) | SmolLM2 disparity increase replicates; Qwen 1.5B near-perfect but not strictly perfect |

Protocol: `PROTOCOL_final_checks.md`, hashed in `logs/protocol.sha256` before any fresh inference. One logged
deviation: the domain list in `recompute_valence.py` was made data-driven so the movie-only V3 could run. The
locked copy is kept as `scripts/recompute_valence_locked.py`, and the modified script reproduces the original
output exactly.

## 1. Numerical verification from Astra's raw scores

Command: `.venv/bin/python -I scripts/recompute_valence.py ../../work/valence`

| Model | Yes/640 | Native acc | Centred acc | Aligned (nat → cen) | Opposed (nat → cen) | Gap (nat → cen) | Gap change [95% CI, joint cal+test bootstrap] |
|---|---|---|---|---|---|---|---|
| SmolLM2 360M | 585 | 57.34 | 79.53 | 65.31 → 96.88 | 49.38 → 62.19 | 15.94 → 34.69 | **+18.75 [10.94, 25.32]** (Astra: [10.94, 25.31]) |
| Qwen 0.5B | 558 | 62.81 | 91.25 | 72.19 → 99.38 | 53.44 → 83.12 | 18.75 → 16.25 | −2.50 [−7.81, +3.12] |
| LFM2 350M | 76 | 61.88 | 92.50 | 69.69 → 97.19 | 54.06 → 87.81 | 15.63 → 9.38 | −6.25 [−11.25, +1.25] |
| Granite 2B | 123 | 69.22 | 96.56 | 75.31 → 99.38 | 63.12 → 93.75 | 12.19 → 5.63 | −6.56 [−12.19, −1.25] |
| Qwen 1.5B | 8 | 51.25 | 100.00 | 52.50 → 100 | 50.00 → 100 | 2.50 → 0.00 | −2.50 [−4.70, −0.62] |

**SmolLM2 confusion cells** (160 decisions each; number correct, native → centred):

| | Positive review | Negative review |
|---|---|---|
| Correct answer Yes | 160 → 154 (aligned) | **156 → 92** (opposed) |
| Correct answer No | 2 → 107 (opposed) | 49 → 156 (aligned) |

Two things follow from this table:

- Centring repaired 105 opposed decisions on positive reviews whose correct answer is No.
- It broke 64 opposed decisions on negative reviews whose correct answer is Yes.

"Both groups improved" is true only of the pooled opposed group.

**Qwen 1.5B.** The margin is above 0 on 8 of 640 items. Pooled truth AUC is 1.0000. The minimum true margin minus
the maximum false margin is **+1.5625** (Astra: 1.5625).

**Primary gate** (recomputed). Sentiment AUC conditional on truth, as yes/no averages:

| Model | Yes | No |
|---|---|---|
| SmolLM2 | .893 | .883 |
| Qwen 0.5B | .950 | .880 |
| LFM2 | .871 | .708 |
| Granite | .790 | .629 |

All of these are ≥ .60. **Forced accuracy is .57–.69 against the required ≥ .75**, and unrestricted accuracy is
identical, with every output valid. All four anchors fail the gate on the competence component only. This matches
`tables/primary.csv`.

**Forecast** (`scripts/forecast_check.py`). The realized centring gains over 100 cells reproduce Astra's MAE and
utility to rounding:

| Comparison | English rule | Direct question | Zero | Quarter |
|---|---|---|---|---|
| MAE, all cells | 5.81 | 6.77 | 13.30 | 12.11 |
| MAE, held-out panel | 3.25 | 3.31 | — | — |
| Utility, all cells | 8.59 | 8.65 | — | — |

The MAE difference between English and direct is −0.96 points. Its cell-bootstrap CI is [−1.96, +0.09], and a
model-cluster bootstrap gives [−1.95, −0.19]; both treat dependent cells optimistically.

The frozen `predictions.csv` and the five calibration files match `freeze.json`. The freeze file (21:24:11)
predates every test score file (from 21:24:46).

## 2. Independent reimplementation and fresh inference (V1)

`score_folder.py <model> work/valence/{cal,test}.json private_v1/<m>_<stage>.jsonl after`. All folder prompts were
scored, including the unused natural and pair texts.

| Model | Max abs margin diff vs Astra | Top-token agreement |
|---|---|---|
| SmolLM2 | 0.047 (cal), 0.031 (test) | 99.2% / 99.6% (near-ties) |
| Qwen 1.5B | 0.0625 | 100% |

Recomputed from my scores:

- **SmolLM2:** 57.81 → 79.69%; gap 15.62 → 35.00; change **+19.38 [11.25, 25.62]**.
- **Qwen 1.5B:** 8/640 Yes; AUC 1.0; separation **+1.52**; centred 100%.

PASS on both of the protocol's criteria.

## 3. Marker-placement challenge (V2)

Layout: "Filing folder: X.\nReview: …\nIs the filing folder Y?". Offsets are recalibrated under this layout.

**SmolLM2.**
- Yes on 632/640 items. Accuracy 50.31 → 63.75%.
- Gap 2.50 → 63.75; change **+61.25 [52.81, 70.62]**.
- Aligned 51.56 → 95.62, but **opposed falls from 49.06 → 31.87**.

PASS on "direction persists". Under this layout the correction raises average accuracy while **lowering**
accuracy on the sentiment-opposed half.

**Qwen 1.5B.**
- Yes on 0/640 items. Pooled truth AUC .9919; centred 96.56%.
- Strict separation fails in 3 of 4 domain × colour cells.

PASS on the pre-specified ≥ .99 / ≥ 95% criterion. Perfect separation is layout-specific.

## 4. New texts (V3)

Data: 32 calibration and 160 test IMDB reviews, using Astra's eligibility rules and seed 777001. They are disjoint
from Astra's texts and from my 480 earlier IMDB texts. 187/246 negative/positive texts were eligible.

**SmolLM2.**
- Yes on 627/640 items. Accuracy 52.03 → 85.16%.
- Gap 4.06 → 27.19; change **+23.13 [18.13, 30.00]**.

**Replicates.**

**Qwen 1.5B.**
- Yes on 0/640 items. Centred 99.53%.
- Pooled truth AUC .99998, from a single inverted pair. Separation is +1.50 in one asked-colour cell and −1.34 in
  the other.

Near-perfect; the strict "every true above every false" does **not** replicate.

## 5. Not done, and why

- **No rerun of Astra's full `reproduce.sh`.** My fresh inference already tests the substantive claims with an
  independent implementation, and a byte-identical rerun adds little beyond repeatability.
- **No LFM2 or Granite re-inference.**
- **No re-scoring of the sentiment-question or forecast arms.** They were verified numerically from raw scores
  only.
- **No re-extraction for the counting studies.**

## Files

- `results/`: recomputations and fresh-check outputs.
- `private_v1`, `private_v2`, `private_v3`: per-item scores and labels.
  - `private_v3/{cal,test}.json` contain IMDB review texts.
  - **Do not release the `private_*` folders.**
