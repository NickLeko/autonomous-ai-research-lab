> **Historical AI review, 11 December 2026.** References to missing licenses, attribution gaps and private files describe the reviewed snapshot. [Current provenance](../../CONTRIBUTIONS.md) · [MIT scope and exclusions](../../docs/rights.md) · [Corrections](../../docs/verification-report.md)

> **Historical AI review.** Read [the investigator response](../../experiments/valence/REVIEW_RESPONSE.md) and [the reviewer’s corrections in §3](../final_independent_review/FINAL_REVIEW.md). The implication about AUC and maximum accuracy is false. Lines involving restricted transfer results are marked.

# Claims audit: native-output study (primary) and counting studies (context)

Verdict scale: **verified**, **partially supported**, **unsupported**, **contradicted**, **not independently testable**.

"Recomputed" means I recomputed the claim with my own code from the raw JSONL (`scripts/recompute.py`, `scripts/recompute_study1.py`). "Re-inferred" means I ran fresh inference with my own scorer (EXPERIMENTS.md).

## A. Native study: focal claims (report.html §01, §02)

| # | Original claim | Supporting evidence (Astra) | Independent verification | Limitations | Verdict |
|---|---|---|---|---|---|
| A1 | SmolLM2 answered "Yes" to both the positive and the negative sentiment question on all 320 reviews | `replication/test_smol.jsonl` top tokens; `paired.csv` | Recomputed: 320/320 both. Re-inferred unbatched: 320/320. fp32 original weights: 320/320. New IMDB data: 320/320 (6-bit), 319/318 (fp32) | The minimum negative-question margin is 0.047 at 6-bit and 0.014 at fp32. The literal "all" is fragile to precision | **Verified** (literal all-Yes is precision-sensitive on new data) |
| A2 | Both questions start at 50%; calibration gives 78.44% and 40.31% | `methods.csv` | Recomputed exactly: 123/32 and 73/104 flips. Re-inferred at fp32: 75.6% and 40.9%. IMDB: 89.7% and 24.1% | The 50% baseline is the accuracy of a constant predictor on a balanced set, by construction | **Verified, and replicated on new data** |
| A3 | Gain CIs [23.75, 32.81] and [−15.00, −4.38]; difference 38.13 [29.69, 46.56] | `analyze.weights` stratified paired bootstrap | My bootstrap: [23.75, 33.13], [−15.00, −4.38], difference [30.0, 46.6]. With calibration resampling: [−15.0, −4.1] | Conditional on a fixed checkpoint and prompt wording. SST-2 sentences from the same source review are not clustered (minor) | **Verified** |
| A4 | Raw AUC .858 and .652; paired rank correlation +.693 | `methods.csv`, `paired.csv` | .858 / .652. Spearman .695 (arbitrary tie-breaking) | Oriented AUC .348 = 1 − .652 is an identity | **Verified** |
| A5 | The best hindsight increasing threshold reaches only 50% on the negative question | `oracle()` | 50.00%. A best *decreasing* threshold would reach about 60% (C7: 8-label logistic gives 58%) | It follows from the ROC lying below the diagonal | **Verified, but near-tautological** |
| A6 | Class-balance breakpoints of 58.8% and 79.4%; −0.63 and +23.50 at 80% | Closed-form expressions in the report | 104/177 = 58.76%; 123/155 = 79.35% | Offsets are held fixed. A calibration set skewed in the same way would move the offset too. Descriptive algebra | **Verified (descriptive)** |
| A7 | "Identical observable answers can conceal substantially different underlying score rankings and opposite responses to calibration" | A1–A5 | True for these arms | Constant outputs carry no information by definition, so *any* score structure can sit beneath them. That is already the "separation" diagnostic of the Label Collapse paper (2026). The opposite responses follow from oriented AUC above versus below .5 | **Verified as a case. Not a new phenomenon** |
| A8 | The model "extracts relevant information but incorrectly applies the question" (implied in §01 and §04-1: "The question changes the meaning of 'Yes'") | Raw AUC > .5 under the negative question | **Challenged.** Under content-irrelevant questions ("Is this text written in English?", "…mention the weather?") the raw Yes AUC is .77–.97 in both families. The negative question *lowers* the association relative to that baseline | Valence leakage explains the result more simply. The question is partly processed, not misapplied | **Partially supported; a better alternative explanation exists** |
| A9 | Replication protocol 2 passed strictly on SST-2 (confirmatory) | `decision.json` and protocol lock | Byte-identical rerun. Independent re-inference also passes. Passes on new IMDB data | Same benchmark pool, checkpoint, prompts and offsets as the discovery. The lock has no external timestamp. Given study-1's effect, success was highly likely | **Verified as a within-benchmark replication** |

## B. Native study: secondary claims

| # | Original claim | Independent verification | Verdict |
|---|---|---|---|
| B1 | Study-1 broad restoration failed (1 of 4 cells) | Recomputed all study-1 accuracies. The Qwen movie history average is 64.53 → 90.94 and matches | **Verified** (honestly reported negative result) |
| B2 | Full centring largely corrects a bias already present on clean prompts; both histories hurt | Clean 73.75 → 92.81 with the same rule. Both history arms are below clean (67.8, 61.3) | **Verified** |
| B3 | Large decision gaps exist without an external detector or synthetic lists (3 of 4 clean cells) | Recomputed: +19.06, +37.81, +31.25 | **Verified, and already well known** (contextual/batch calibration) |
[Transfer discussion withheld for rights review.]
| B5 | "Qwen provides a useful counterexample … the signed pattern does not span both families" | Qwen's own neg AUC is .48 on SST-2 and .32 on IMDB (question tracking). But with "Did the reviewer dislike the movie?" and "Is this review unfavorable?" Qwen gives raw AUC .72–.92 in the wrong direction. Corrected accuracy falls to 15.0% (4-bit, IMDB) | **Contradicted as a family-level statement.** True only for one wording |
| B6 | Answer order alone changes SmolLM2 news AUC from .937 to .402 | Matches the archive (`contrasts.csv`; replay passes). Not re-inferred | **Verified from archive.** The inverse arm is confounded by topic order (disclosed) |
| B7 | Authored pairs: Smol movie gain +14.58 and −14.58 | Archive only. 48 items, authored by the AI investigator, without independent annotation | **Not independently testable (weak evidence)** |
| B8 | 19,008 prompts all began with Yes/No; greedy prefixes agree in 1,248 audits | Replay audits pass. My re-inference: 0 non-Yes/No top tokens across 26,000+ prompts, including new prompts | **Verified** for the first token. Says nothing about longer generations (disclosed) |
| B9 | Brier can improve while accuracy falls (.331 → .274 versus 50% → 36.56%) | Archive (`metrics.csv`) | **Verified from archive.** Expected when an inverted score is shrunk towards .5 |
| B10 | Batch-vs-native logit difference ≤ .03125 | My unbatched implementation: max .031 (Smol), .094 (Qwen); 100% top agreement | **Verified** |

## C. Native study: forecast claims (report.html §05)

| # | Original claim | Independent verification | Verdict |
|---|---|---|---|
| C1 | The first public forecast passed its locked criterion: MAE 7.58 versus 13.23 for zero; 19/21 signs | Recomputed: 7.58 / 13.23 / 19 of 21 | **Verified, but the gate is weak.** "Always predict a positive gain" also scores 19/21 (Astra discloses this). The 36 cells share items and are not independent |
| C2 | The forecast failed on the focal case and lost to zero on new distributions | Archive (`comparison.csv`) | **Verified** (honest negative) |
| C3 | "A deterministic predictor given only identical top tokens must err by at least 19.06 points on average" | Triangle inequality: \|f−g₁\| + \|f−g₂\| ≥ \|g₁−g₂\| = 38.13 | **True but tautological.** It should not be presented as a result |
| C4 | "Without assumptions, even perfectly measured margins cannot resolve that ambiguity" (label complement) | This is the sign symmetry of unsupervised scoring (cf. CCS) | **True, known** |

## D. Native study: framing and novelty claims (§07, README)

| # | Claim | Verdict |
|---|---|---|
| D1 | "A replication worth sharing"; the contribution is "a reproducible case … a precommitted replication … a concrete class-balance boundary" | **Partially supported.** The reproducibility value is real. The scientific contribution is a case study of known mechanisms. The literature search found a closer precedent (Gundem et al., 2025) than any Astra cites for the shift-versus-orientation point. Astra cites the Label Collapse paper and is appropriately modest |
| D2 | Recommendation: "Prepare a public reproducibility repository and a short technical note" | **Partially supported.** A repository is reasonable. A technical note would first have to be reframed around valence leakage and wording-dependence (see REVIEW.md) |
| D3 | Statements that no internal circuit, genuine learning or general competence is claimed | **Appropriately scoped** |

## E. Earlier counting studies (context only; Level-1 verification)

| # | Claim | Verification | Verdict |
|---|---|---|---|
| E1 | A pre-rotation detector reaches 91.1% on padded 48-item lists, against 4.2% after rotation (+86.9 [84.8, 88.9]) | `study/verify.py` PASS (per-seed accuracies, slot totals) | **Verified from archive.** Not re-extracted. Expected in direction from the RoPE/NoPE length-generalization literature |
| E2 | A spectral initialization removed extreme failures | Archive. 5 streams; three runs scored higher with the original start | **Partially supported** (n = 5 streams, post-hoc method) |
| E3 | A short-list forecast predicts the long-list FPR profile (detrended r .842) and moves with reassigned distances | `forecast/verify.py` and `replay.py` pass | **Verified from archive.** A simpler mean-only forecast did as well (disclosed) |
| E4 | A fixed threshold shift raises perfect set recovery from 14.58% to 80.63% on A–H; I–P reaches only 27.29% | Archive (`exchange/`) | **Verified from archive.** Synthetic, single checkpoint, detector-specific |
| E5 | Native study: "Do not assume external-detector results transfer to native behaviour" | — | Astra treats this correctly. The native study tests transfer and finds only partial and disanalogous transfer |
