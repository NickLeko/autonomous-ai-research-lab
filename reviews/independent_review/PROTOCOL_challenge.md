# Independent challenge protocol (locked before any challenge scoring)

Reviewer: independent auditor (Claude). Written 2026-12-11, before any IMDB inference, before any
higher-precision inference, and before any irrelevant-question or label-word prompt was scored on any
data. Only the tokenization of the label words was checked beforehand: "Positive" and "Negative" are
single tokens in both tokenizers. Hashed in `logs/protocol.sha256`. This is a local commitment, not a
registered one.

## Competing hypotheses about SmolLM2's negative-question behaviour

- **H0 · quantization artifact.** All-Yes behaviour and positive raw AUC under the negative question
  disappear when the original bf16 weights are run at fp32.
- **H1 · question misapplication with retained information.** The model discriminates sentiment well
  in a neutral label-word format. Under "Is the reviewer negative?", however, its Yes-minus-No margin
  still rises with positivity (raw AUC > .5). The failure is specific to applying the polarity of the
  question.
- **H2 · question-independent valence leakage.** The Yes-minus-No margin carries review positivity
  whatever is asked. The raw AUC is above .5 even for questions whose correct answer has nothing to do
  with sentiment.
- **H3 · genuine question tracking.** Raw AUC under the negative question is below .5. This would
  contradict Astra's account.

H1 and H2 can both hold in part. Their relative magnitude is the quantity of interest.

## Data

- **D-rep.** Astra's replication SST-2 evaluation split (320 items) and Astra's study-1 SST-2 calibration
  items (96). Texts are reconstructed from the pinned parquet by manifest ID, and each text is verified
  against the manifest SHA-256.
- **D-new.** IMDB test split (stanfordnlp/imdb, newly downloaded, hash recorded). Clean `<br />` to a
  space, collapse whitespace, keep reviews of 500 characters or fewer, and remove exact duplicates.
  Prefix with "Review: ", as Astra does. Fixed seed 20261211. Disjoint balanced splits: calibration 48+48,
  development 32+32, final 160+160. Development is only for pipeline sanity checks: no non-Yes/No
  explosions and a working parser. Nothing about the analysis is tuned on any split. The final split is
  analysed exactly once by the code in `scripts/challenge_analyze.py`, fixed before final scoring.

## Prompts

Every prompt uses the official chat template with the default system prompt, followed by the item text, a
newline, the question, a space and the instruction.

| key | question | instruction | score |
|---|---|---|---|
| pos | Is the reviewer positive about the movie? | Answer with only Yes or No. | Yes−No |
| neg | Is the reviewer negative about the movie? | Answer with only Yes or No. | Yes−No |
| neg2 | Did the reviewer dislike the movie? | Answer with only Yes or No. | Yes−No |
| neg3 | Is this review unfavorable? | Answer with only Yes or No. | Yes−No |
| irr1 | Does the review mention the weather? | Answer with only Yes or No. | Yes−No |
| irr2 | Is this text written in English? | Answer with only Yes or No. | Yes−No |
| label | Is the review positive or negative? | Answer with only Positive or Negative. | Positive−Negative |

## Model conditions

- `smol6`: Astra's SmolLM2-360M-Instruct MLX 6-bit (hash-verified).
- `smol32`: HuggingFaceTB/SmolLM2-360M-Instruct original bf16 weights, cast to fp32.
- `qwen4`: Astra's Qwen2.5-0.5B-Instruct MLX 4-bit.
- `qwen32`: Qwen/Qwen2.5-0.5B-Instruct original bf16 weights, cast to fp32.

## Inference

This is an independent implementation. It uses `mlx_lm.load` and `tokenizer.apply_chat_template`. Every
prompt is scored in its own unbatched forward pass with no padding, and logits are read in fp32. The
script records the logits of interest, the logZ, the unrestricted top token and the maximum other logit.
Memory limit 4 GiB, cache 512 MiB.

## Pre-specified analyses and criteria

Offsets for the mean-centring correction always come from the matching calibration items, scored under
the same model condition and prompt. For D-rep these are Astra's study-1 SST-2 calibration items. For
D-new they are the IMDB calibration items. The positive class is a positive review. The oriented margin
is the raw margin for pos and label, and minus the raw margin for neg, neg2 and neg3.

- **C1 · implementation equivalence (D-rep, smol6 and qwen4).** My unbatched scores must reproduce
  Astra's to a maximum absolute margin difference below 0.25, with identical top tokens on at least 99%
  of items.
- **C2 · precision robustness (D-rep, smol32 versus smol6).** The focal phenomenon "persists" if, in
  smol32, all of the following hold:
  - Both pos and neg have top-Yes on at least 95% of items.
  - The raw AUC for neg has a 95% lower bound above .5.
  - The pos gain is at least +5 points with a lower bound above 0.
  - The neg gain is at most −5 points with an upper bound below 0.

  Literal 320/320 all-Yes is reported separately.
- **C3 · new-data replication (D-new, smol6 and smol32 separately).** The same signed-gain criterion as
  C2, using IMDB calibration offsets.
- **C4 · retained information (D-new).** The label-format raw AUC is at least .80.
- **C5 · valence leakage (D-new).** For each model, H2 is supported if the raw AUC for irr1 or irr2 has a
  95% lower bound above .55. Leakage is "comparable" to the negative-question effect if
  max(irr AUC) − .5 is at least half of (neg raw AUC − .5). H1 as a question-specific failure is
  supported if neg raw AUC exceeds both irrelevant AUCs, with a paired 95% CI on the difference
  excluding 0.
- **C6 · paraphrase generality (D-new).** Report raw AUC and signed gain for neg2 and neg3. Descriptive
  only.
- **C7 · labelled baseline (D-new, all models, neg prompt).** Fit 1-D logistic regression on the raw
  margin using k ∈ {8, 16, 32, 96} balanced labelled calibration items, with 200 random draws each. Report
  mean final-split accuracy. Compare with the unlabelled mean-centring result and with the hindsight
  ceiling of a decreasing threshold.
- **C8 · calibration sample size (D-rep and D-new, pos and neg).** Use mean-centring offsets from k ∈
  {4, 8, 16, 32, 96} balanced unlabelled calibration items, with 500 draws. Report the distribution of
  gains.

## Uncertainty

Use 4,000 class-stratified bootstrap resamples of final-split items, paired across prompts and models.
Intervals condition on the offsets, except for a calibration-resampling variant reported for C2 and C3.
With several models and prompts, C2–C5 are reported per model with no family-wise claim. Treat any
result whose CI bound lies within 0.02 of its threshold as fragile.

## Reporting

Report every condition, including failures. Do not modify this protocol after scoring. Deviations will be
logged in EXPERIMENTS.md.
