> **Historical AI review, 11 December 2026.** References to missing licenses, attribution gaps and private files describe the reviewed snapshot. [Current provenance](../../CONTRIBUTIONS.md) · [MIT scope and exclusions](../../docs/rights.md) · [Corrections](../../docs/verification-report.md)

> **Historical AI review.** Read [the investigator response](../../experiments/valence/REVIEW_RESPONSE.md) and [the reviewer’s corrections in §3](../final_independent_review/FINAL_REVIEW.md). The implication about AUC and maximum accuracy is false. Lines involving restricted transfer results are marked.

# Final verdict for the project owner

## In one paragraph

Astra's native-output study is **correct and reproducible, but scientifically modest, and its interpretation is incomplete**.

The focal finding replicates under every check I ran: an independent implementation, fp32 original weights, and a new dataset (IMDB, where it is stronger). That finding is that SmolLM2 says "Yes" to both "is it positive?" and "is it negative?", and that mean-centring calibration then helps one question and hurts the other.

However, the mechanism (a shift cannot fix an inverted ranking) and the behaviours (negation insensitivity, yes-bias, logit gaps hidden behind collapsed answers) are already documented. My preregistered challenge also found something Astra missed. The Yes-margin of **both** models tracks review sentiment even when the question is "Is this text written in English?" (AUC up to .97). So what the report describes as "misapplying the question" is mostly question-independent valence leakage, with weak processing of the question's polarity. The report's "Qwen is a counterexample" claim reverses under simple paraphrases.

The work is a good **educational and reproducibility artifact**. In its current framing it is not a research contribution.

## Scores

These are subjective review judgments on a 0–10 scale, not measured probabilities. ± is my rough uncertainty.

### Native-output study (primary)

| Dimension | Score | Evidence | ± |
|---|---|---|---|
| Scientific validity | **5** | All numbers are correct and the effect is robust, including on new data. The central interpretation omits a stronger alternative (valence leakage). One family-level claim (Qwen counterexample) is contradicted by paraphrase | 1.5 |
| Statistical rigor | **7** | Paired, class-stratified whole-item bootstrap. Calibration-resampled intervals. Prespecified gates, and one confirmatory test. Weaknesses: tautologies presented as results, a weak forecast gate (matched by "always positive"), and dependent cells pooled in the forecast MAE | 1 |
| Experimental design | **6** | Good controls: wrong-sign, hindsight, prevalence, order, unrestricted-token audit. Missing: irrelevant-question controls, multiple wordings, a labelled baseline, higher precision. The study-1 primary stress was poorly motivated and mostly produced "no loss" | 1.5 |
| Implementation correctness | **9** | No bugs found. Templates byte-identical to official ones. Batch path within 0.03–0.09 logits of an independent unbatched path; 100% top-token agreement | 0.5 |
| Reproducibility | **9** | Byte-identical full rerun. Offline verifier. Hash locks. An independent reimplementation and new-data replication succeed. The fresh-download route is untested, and the locks are local and untimestamped | 0.5 |
| Scientific novelty | **2** | An instance of Gundem et al. (2025), Guo & Yuan (2026), Jang et al. (2023) and Dentella / Bhatt & Ivanova. The only plausibly new element (irrelevant-question valence leakage) came from this review, and even that is close to domain-label bias (Fei et al. 2023) | 1 |
[Transfer discussion withheld for rights review.]
| Publication readiness | **3** | Needs reframing, wider models and wordings, a labelled baseline, AI-authorship disclosure, a code licence and a dataset-terms audit | 1 |
| Quality of autonomous research execution | **7** | Disciplined loop, honest negatives, correct code, critiques absorbed. It did not seek the most threatening control, missed the closest prior art, and its framing overstates. The process apparatus is more sophisticated than the science it supports | 1.5 |

### Earlier counting and forecast studies (context; Level-1 verification only)

| Dimension | Score | Note |
|---|---|---|
| Scientific validity | 6 | Careful within its synthetic, detector-specific scope. The pre- versus post-rotation result is plausible a priori from the length-generalization literature |
| Statistical rigor | 7 | Locked gates. Paired stratified bootstrap. Per-stream reporting exposed unstable fits honestly |
| Experimental design | 6 | Good controls: shuffled labels, shifted keys, reciprocal swaps, equivalence margin. Synthetic one-token task with a trivial exact solution |
| Implementation correctness | 8 (not re-run) | Verifiers pass. I did not re-extract activations |
| Reproducibility | 8 | Offline verifiers pass. Full re-extraction not attempted |
| Scientific novelty | 3 | A small probe case study. Interpolation and threshold-calibration ideas have precedents |
| Generalizability | 2 | Synthetic lists, one checkpoint, external detectors. No bearing on native behaviour, and the native study confirms that |
| Publication readiness | 3 | Could be an appendix or companion repository. Not standalone |
| Autonomous execution | 7 | Responded well to instability (fresh streams, a new protocol) |

## Decision points

[Transfer discussion withheld for rights review.]

- **Weakest or most misleading claim.** That the result shows a model "extracting relevant information but incorrectly applying the question", together with the claim that Qwen is a family-level counterexample. Irrelevant-question controls show the Yes-margin carries sentiment regardless of the question. Qwen shows the same reversal under "dislike" and "unfavorable". A close second is the "impossibility bound", which is a triangle inequality presented as a finding.

- **Most important unresolved scientific question.** How much of a small LM's first-token Yes/No score reflects question-conditioned judgment, and how much reflects question-independent content valence? How does that split change with scale, wording and instruction tuning?

- **Highest-value next experiment.** A preregistered wording × model-scale grid:
  - ≥4 families at 0.5B–8B;
  - ≥5 positive wordings, ≥5 negative wordings and ≥3 irrelevant wordings;
  - ≥2 sentiment datasets.

  Estimate per model the question-independent valence component (from the irrelevant prompts) and the question-polarity modulation (negative minus irrelevant). Compare label-free centring, contextual calibration and 8-label orientation-aware calibration. This would turn an anecdote into a measured, generalizable evaluation warning.

- **Recommend public release today?** **Only as a clearly labelled educational and reproducibility repository**, and only after:
  - (1) adding an AI-authorship and human-role statement;
  - (2) choosing a code licence and checking dataset terms (especially Yelp and AG News);
  - (3) editing the README and report to drop "misapplies the question" and the Qwen family-level claim, and to cite Gundem et al. and Guo & Yuan;
  - (4) optionally including this review's results.

  Do not release it framed as a novel finding.

- **Recommend submission as a technical paper after revisions?** **Not yet. Conditionally yes, to a workshop**, once the next experiment above is done and the work is reframed as an evaluation-practice note on valence leakage and orientation-blind calibration. As currently scoped it would likely be rejected for limited novelty. A reproducibility-track submission is a reasonable alternative.

## What this review itself contributed

All the new evidence below comes from one independent reviewer (an AI system, Claude Opus 5.5), under a local, unregistered protocol (`PROTOCOL_challenge.md`, hashed before scoring). It is not human peer review.

- An exact reproduction of every focal number.
- A byte-identical pipeline rerun.
- An independent reimplementation.
- An fp32 precision check.
- A new-dataset replication.
- Irrelevant-question controls, paraphrase tests, a few-label baseline and a calibration-size analysis.
