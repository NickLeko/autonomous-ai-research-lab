> **Historical AI review, 11 December 2026.** References to missing licenses, attribution gaps and private files describe the reviewed snapshot. [Current provenance](../../CONTRIBUTIONS.md) · [MIT scope and exclusions](../../docs/rights.md) · [Corrections](../../docs/verification-report.md)

# Independent challenge experiments

The protocol is in `PROTOCOL_challenge.md`. It was hashed in `logs/protocol.sha256` at 20:41 PST on 2026-12-11, before any challenge prompt was scored. The analysis code (`scripts/challenge_analyze.py`) was hashed at the same time and was not changed afterwards. The raw scores are in `scores/`. The machine-readable outputs are `results/challenge_rep.json`, `results/challenge_new-final.json` and `results/verdicts.json`.

## 1. Why these experiments

Astra explains the focal SmolLM2 result as a model that extracts sentiment but misapplies the polarity of the question. That reading predicts something specific: the positive raw association under "Is the reviewer negative?" should come from the question being processed wrongly. Astra never tested two alternatives:

- **H0. Quantization artifact.** Every result came from 4-bit or 6-bit checkpoints, and the all-Yes claim rests on a minimum margin of 0.047 logits.
- **H2. Question-independent valence leakage.** The Yes-minus-No first-token margin of these small instruct models may rise with the positivity of the text no matter what is asked. If so, the negative question does not create the positive association. The association is already there, and the negative question fails to remove it.

Two other gaps had to be closed as well. The study had no labelled calibration baseline. And Qwen was presented as a counterexample, which needed checking against more than one wording of the negative question.

## 2. Design (summary of the locked protocol)

- **Data.**
  - **D-rep** is Astra's replication SST-2 evaluation split (320 items) and Astra's study-1 SST-2 calibration items (96). The texts were rebuilt from the pinned parquet, and all 416 SHA-256 hashes matched Astra's manifests.
  - **D-new** is new data: the IMDB test split (stanfordnlp/imdb). Reviews were cleaned and limited to 500 characters or fewer. Fixed seed. Balanced, disjoint splits: calibration 96, development 64, final 320.
- **Models.**
  - `smol6`: Astra's SmolLM2-360M-Instruct, 6-bit.
  - `smol32`: the original bf16 HuggingFaceTB weights, cast to fp32.
  - `qwen4`: Astra's Qwen2.5-0.5B-Instruct, 4-bit.
  - `qwen32`: the original bf16 Qwen weights, cast to fp32.
- **Prompts.**
  - `pos` and `neg`: Astra's exact wording.
  - Two negative paraphrases: `neg2` "Did the reviewer dislike the movie?" and `neg3` "Is this review unfavorable?"
  - Two content-irrelevant questions: `irr1` "Does the review mention the weather?" and `irr2` "Is this text written in English?"
  - A neutral label format, `label`: "Is the review positive or negative? Answer with only Positive or Negative."
- **Implementation.** This is independent of Astra's code. It uses `mlx_lm.load` and the official `apply_chat_template`. Each prompt is scored in its own unbatched forward pass with no padding, and logits are read in fp32. Peak MLX memory was 2.57 GB or less.
- **Correction.** Mean-centring offsets come from the matching calibration items, scored under the same model and prompt. This is Astra's rule.
- **Uncertainty.** 4,000 class-stratified bootstrap resamples, paired across prompts. A joint variant also resamples the calibration set.

Development data was used only to check that the pipeline was sound: no non-answer top tokens and high option mass. Nothing was tuned.

## 3. Results

### C1. Implementation equivalence (PASS)

My unbatched scores reproduce Astra's stored batched logits on all 832 prompt-item pairs per model.

| Model | Max abs margin diff | Mean abs margin diff | Top-token agreement |
|---|---|---|---|
| smol6 | 0.031 | 0.009 | 100% |
| qwen4 | 0.094 | 0.017 | 100% |

### C2. Precision robustness on D-rep (PASS: H0 rejected)

| Condition | Top-Yes pos/neg | Neg raw AUC [95% CI] | Pos gain [CI] | Neg gain [CI] |
|---|---|---|---|---|
| smol6 (my re-score) | 320/320 | .655 [.593, .713] | +28.4 [+24.1, +33.1] | −10.3 [−15.6, −5.0] |
| smol32 (fp32) | 320/320 | .617 [.553, .678] | +25.6 [+20.6, +30.0] | −9.1 [−14.4, −3.4] |

At fp32 the literal all-Yes result still holds on both questions, and the signed contrast is still there. My smol6 negative gain (−10.3) differs from Astra's (−9.7) by two items. The cause is margins of 0.03 logits or less near the threshold, which my unbatched path computes slightly differently. That difference is immaterial.

### C3. New-data replication on IMDB (PASS, stronger than the original)

| Condition | Top-Yes pos/neg | Neg raw AUC | Pos: before → after (gain [CI]) | Neg: before → after (gain [CI]) |
|---|---|---|---|---|
| smol6 | 320/320 | .807 [.758, .850] | 50.0 → 89.7 (+39.7 [+36.2, +42.8]) | 50.0 → 24.1 (−25.9 [−30.3, −21.2]) |
| smol32 | 319/318 | .771 [.719, .819] | 50.3 → 89.7 (+39.4 [+35.9, +42.5]) | 49.4 → 28.8 (−20.6 [−25.3, −15.6]) |

Astra's focal phenomenon **replicates on a genuinely new dataset, with an independent implementation and at higher precision**. It is larger here than on SST-2. The literal "all 320 Yes on both questions" result appears again at 6-bit. At fp32 it falls to 319/318, which is still the substance of the claim but shows that the literal version depends on precision.

### C4. Retained information in the neutral label format (smol: FAIL, fragile; qwen: PASS)

On IMDB the label-format raw AUC was .790 for smol6, .796 for smol32, .964 for qwen4 and .985 for qwen32. Both SmolLM2 results fall short of the .80 threshold by less than .02, so they count as fragile. Two points follow:

- Asked directly for a label, SmolLM2 discriminates *worse* than its Yes/No margin under the positive question (.96).
- Calling its best signal "understanding" is therefore questionable. Its strongest sentiment signal is the Yes margin itself.

### C5. Valence leakage (H2 SUPPORTED in all four model conditions; H1 as a question-specific failure NOT supported)

These are raw Yes-minus-No AUCs against review positivity on IMDB final. The correct answers to irr1 and irr2 have nothing to do with sentiment.

| Model | pos | neg | neg2 | neg3 | irr1 (weather) | irr2 (English) |
|---|---|---|---|---|---|---|
| smol6 | .961 | .807 | .918 | .903 | .815 [.767, .860] | .902 [.866, .933] |
| smol32 | .963 | .771 | .919 | .910 | .853 [.809, .893] | .916 [.883, .944] |
| qwen4 | .975 | .322 | .722 | .921 | .787 [.734, .835] | .959 [.938, .976] |
| qwen32 | .982 | .505 | .781 | .892 | .858 [.816, .898] | .972 [.953, .987] |

On D-rep (SST-2) the pattern is the same. For SmolLM2, irr1 and irr2 range from .77 to .81 while neg sits at .62–.66. For Qwen, irr2 is .94–.95.

**Interpretation.**

- In both families and at both precisions, the first-token Yes-minus-No margin is largely a **question-independent sentiment detector**. Positive text pushes towards "Yes" even for "Is this text written in English?".
- Relative to that baseline, the negative question moves the score *towards* correct tracking, never away from it. Neg AUC is at most the irrelevant-question AUC in every condition. All paired CIs exclude 0 except smol6 against irr1 (−.009 [−.047, +.031]).
- The positive raw AUC under the negative question is therefore **left over from the valence leakage, not created by the negative question**. SmolLM2 does process the polarity of the question, but only weakly. Qwen processes it strongly for the exact wording "negative" (IMDB raw AUC .32, a genuine reversal). It fails for "dislike" (.72–.78) and "unfavorable" (.89–.92).

**Consequence for Astra's claims.**

- **The Qwen counterexample depends on the wording.** Under two reasonable paraphrases, Qwen shows the same wrong-direction pattern as SmolLM2, and more strongly: qwen4 neg3 corrected accuracy is 15.0%, a gain of −32.8 points. "The signed pattern does not span both families" is **contradicted**.
- **Calibrated "accuracy" on the positive question also cannot be read as comprehension of the question.** With Astra's own mean-centring, "Is this text written in English?" gives 82.5% (smol6) and 88.4% (qwen4) sentiment accuracy on IMDB, against 89.7% and 92.8% for the real question.

### C6. Paraphrase generality (descriptive)

For SmolLM2, the negative paraphrases give larger reversals than Astra's wording, with gains of −31 to −35 points on IMDB. For Qwen, the sign depends on the wording, as shown in C5.

### C7. A labelled baseline removes the harm (descriptive)

These are results for the `neg` prompt on IMDB final, using 1-D logistic regression on the raw margin fitted to k balanced labelled calibration items (200 draws).

| Model | Mean-centring | k=8 | k=16 | k=32 | k=96 | Hindsight best decreasing threshold |
|---|---|---|---|---|---|---|
| smol6 | 24.1% | 72.9% | 74.6% | 75.3% | 75.9% | 75.9% |
| smol32 | 28.8% | 69.7% | 71.0% | 71.4% | 71.9% | 72.5% |
| qwen4 | 61.3% | 55.5% | 55.3% | 59.4% | 61.3% | — (increasing ceiling 65.9%) |

**Eight labelled examples are enough to learn the inverted orientation** and recover almost the hindsight ceiling for SmolLM2. The harm comes entirely from the label-free assumption that a larger oriented score means more positive. That is the known limitation of shift-only calibration (Gundem et al., arXiv 2505.23783). It is not a property of the model's information.

### C8. Calibration sample size (descriptive)

The mean-centring gains are stable from k = 4 unlabelled calibration items upwards. For smol6 neg on IMDB the mean gain was −22.5 points at k = 4 and −25.9 at k = 96. The share of draws with a negative gain was 1.00 at every k. For smol6 pos on D-rep the mean gain was +25.9 at k = 4 and +28.4 at k = 96. Uncertainty in the calibration sample does not threaten the signed contrast.

## 4. Protocol deviations

- The development and final IMDB splits were scored in separate runs, as planned. The per-model `scores/*_new.jsonl` files are concatenations of the cal+dev and final runs.
- In C2 and C3, "top-Yes ≥95%" was implemented as at least 304 of 320. This is as specified.
- No analysis code was changed after scoring. `scripts/verdicts.py` and `scripts/c1_equivalence.py` only compute the protocol's stated criteria from the locked outputs. They were written after scoring and contain no tunable choices.

## 5. Limitations of these experiments

- Two small models only. The irrelevant questions are only two items of wording.
- IMDB is public and probably in pretraining.
- The reviewer designed and ran these experiments alone. There was no independent annotation and no external registration.
- First-token scores only. Astra's greedy-prefix audit suggests that free generation agrees at the first token, but I did not repeat it.
