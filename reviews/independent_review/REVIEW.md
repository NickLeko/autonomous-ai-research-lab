> **Historical AI review, 11 December 2026.** References to missing licenses, attribution gaps and private files describe the reviewed snapshot. [Current provenance](../../CONTRIBUTIONS.md) · [MIT scope and exclusions](../../docs/rights.md) · [Corrections](../../docs/verification-report.md)

> **Historical AI review.** Read [the investigator response](../../experiments/valence/REVIEW_RESPONSE.md) and [the reviewer’s corrections in §3](../final_independent_review/FINAL_REVIEW.md). The implication about AUC and maximum accuracy is false. Lines involving restricted transfer results are marked.

# Independent peer review: "Two questions, 640 yeses" (native-output study) and the earlier counting studies

Reviewer: independent auditor (Claude Opus 5.5). Date: 2026-12-11.

Materials reviewed: `outputs/native` (primary), `outputs/study` and `outputs/forecast` (context), and `work/` where relevant.

The supporting documents are CLAIMS_AUDIT.md, REPLICATION.md, NOVELTY_REVIEW.md, EXPERIMENTS.md and FINAL_VERDICT.md. My pre-review notes are in `logs/initial_assessment.md`, written before I read Astra's AI reviews.

---

## 1. Executive verdict

**The numbers are correct, the code is correct, and the focal phenomenon is real and robust.** I reproduced every focal figure from raw scores with my own code. A full pipeline rerun was byte-identical. An independent unbatched implementation matched Astra's logits to within 0.03. The SmolLM2 "Yes to both questions, opposite calibration effects" result **survives fp32 inference from the original bf16 weights**. It **replicates, with a larger effect, on a new dataset (IMDB)** that Astra never touched.

**The interpretation and the claimed contribution are weaker than presented.**

1. The mechanism behind the "opposite calibration effects" is already stated in the literature: shift-only calibration cannot fix an inverted ranking (Gundem et al., 2025). The "identical answers hide different logit-gap rankings" diagnostic is the separation diagnostic of Guo & Yuan (2026). The behaviour, ignoring an inverted question and a Yes bias, is documented negation-insensitivity and yes-bias.
2. My preregistered challenge points to **a more parsimonious explanation that Astra never tested.** In both models, the first-token Yes-minus-No margin is largely a **question-independent sentiment signal**. Its AUC against review sentiment is .79–.97 even for "Is this text written in English?". The negative question *reduces* this association rather than creating it. The model is not so much "extracting the information and misapplying the question" as answering every question with sentiment-coloured Yes-propensity, while processing the polarity of the question only weakly.
3. The claim that Qwen is a counterexample, so the pattern does not span both families, **depends on the wording**. With "Did the reviewer dislike the movie?" or "Is this review unfavorable?", Qwen shows the same wrong-direction pattern, and more strongly. Corrected accuracy falls to 15%.
4. Two highlighted analytical results are tautologies. These are the hindsight ceiling given AUC < .5 and the 19.06-point "impossibility bound". The class-balance breakpoints are elementary algebra.

**Bottom line.** This is a rigorous, honest, highly reproducible small case study of known mechanisms, with modest scientific novelty. It is suitable as an educational and reproducibility repository. It could become a short technical note after reframing and broadening. It is not ready for workshop or paper submission as currently framed.

---

## 2. Summary of the research

Three stages, all produced autonomously by an AI system described to me as "GPT-6.3 Astra":

1. **Counting (study).** A 337-parameter external readout on frozen Qwen2.5-0.5B-Instruct-4bit attention scores, trained from list totals. A pre-RoPE-rotation readout length-generalizes (91.1% against 4.2% on 48-item lists).
2. **Forecasting and threshold exchange (forecast).** Short-list simulation predicts the long-list false-positive profile. Prospective gates passed. A fixed scalar threshold shift recovers much of the long-list loss (14.6% → 80.6% perfect sets on A–H; 27.3% on I–P).
3. **Native outputs (native).**
   - Six prompt arms × three tasks × two checkpoints (Qwen 4-bit, SmolLM2 6-bit), using native first-token Yes/No logits and mean-centring offsets from a balanced calibration split.
   - Study 1's primary "history-stress restoration" hypothesis failed (1 of 4 cells).
[Transfer discussion withheld for rights review.]
   - A vote-based label-free forecast of calibration gain passed a weak in-distribution gate and failed out of distribution.

---

## 3. Major strengths

1. **Implementation correctness.**
   - The hand-written ChatML prompts are byte-identical to the official templates.
   - Single-token label checks, a right-padding-safe causal readout and a tied-embedding readout validated against the native forward.
   - Tie rules declared, and unrestricted top-token and greedy-prefix audits.
   - I found no bugs.
2. **Reproducibility.** Hash-locked inputs, models and protocols. An offline verifier that rebuilds every table. A byte-identical full rerun.
[Transfer discussion withheld for rights review.]
4. **Sound statistics for the design.**
   - Class-stratified, whole-item, paired bootstrap.
   - Authored pairs clustered.
   - Calibration-resampling intervals in study 1.
   - Prespecified gates, and one confirmatory test in study 2 with everything else labelled descriptive.
5. **Self-aware scoping.** No mechanistic or "understanding" claims. Algebraic identities are mostly flagged as such.

---

## 4. Critical flaws and weaknesses (ordered by consequence)

### F1. The key alternative explanation was untested: question-independent valence leakage

Astra's framing ("the question changes the meaning of 'Yes'"; "extracting relevant information but incorrectly applying the question") needs a baseline. What does the Yes-margin do when the question is unrelated to sentiment? I tested this under a locked protocol (EXPERIMENTS.md §C5):

- **IMDB raw AUC.** "Is this text written in English?" gives .90 (smol6), .92 (smol32), .96 (qwen4) and .97 (qwen32). "Does the review mention the weather?" gives .79–.86.
- **Negative question compared with that baseline.** The negative question's AUC is *lower* than the irrelevant baseline in every condition. The paired CIs exclude 0 in 7 of 8 comparisons.
- **What follows.** The positive association under the negative question is left over from a general "positive text → Yes" tendency. The negative question does not create it.

This also undermines reading the *positive*-question gains as evidence of comprehension. Mean-centred "Is this text written in English?" yields 82.5% (Smol) and 88.4% (Qwen) sentiment accuracy on IMDB.

### F2. The family-level conclusion rests on one wording

Astra used one wording per polarity. Qwen's apparent question tracking ("negative": AUC .48 on SST-2, .32 on IMDB) disappears under paraphrase: "dislike" gives .72–.85 and "unfavorable" .84–.92. "The signed pattern does not span both families" is **contradicted**. With prompt sensitivity this large (cf. Sclar et al., 2024), per-wording conclusions do not generalize.

### F3. Novelty is overstated by the framing, though not by the explicit text

The headline, the narrative and "A replication worth sharing" present as a discovery what is an instance of:

- (a) shift-only calibration failing under inverted orientation (Gundem et al.);
- (b) negated-prompt insensitivity (Jang et al.; Kassner & Schütze);
- (c) yes-bias (Dentella et al.; Bhatt & Ivanova);
- (d) the label logit-gap diagnostic behind collapsed outputs (Guo & Yuan).

Astra's literature section concedes that "the broad effect is established territory" but misses the closest precedent, (a).

### F4. Tautologies presented as results

- The 50% hindsight ceiling follows from AUC < .5 under increasing thresholds.
- The "impossibility bound" is |f−g₁| + |f−g₂| ≥ |g₁−g₂|.
- "Complementing labels reverses the gain" is the sign symmetry of any label-free method.
- Opposite gains from a constant baseline at 50% prevalence equal balanced accuracy minus .5, whose sign is set by the side of the diagonal the threshold lands on.

All of these are correct. None is empirical evidence, and the report gives them more weight than it should.

### F5. The "confirmatory replication" is weak as a test

It reuses the same SST-2 validation pool, checkpoint, prompts and offsets as the discovery. It was designed after the effect was observed. Given study 1's oriented AUC (~.35) and n = 320, success was very likely. It establishes sampling stability, not generality. My IMDB test is a stronger replication, and the result holds.

### F6. No labelled baseline and no orientation-aware baseline

A practitioner faced with a suspect prompt would label a handful of items. With **8 labels**, 1-D logistic regression recovers 73% on the SmolLM2 negative question, against 24% for mean-centring and a 76% hindsight ceiling (C7). The forecast study, the most elaborate part of the native work, is outperformed in practice by this trivial step. Astra notes in its recommendation that the step is needed but did not run it.

### F7. The study-1 primary design was weakly motivated

- The fictional "previous batch 9/10 Yes" stress mostly failed to cause a loss (3 of 4 cells showed "no loss").
- Where it did cause one, centring also corrected bias already present on clean prompts.
- These outcomes were reported honestly. But the design bridged badly from detector-threshold displacement to native outputs, and the strongest native findings came from secondary arms, not the hypothesis.

### F8. Narrow scope with confounds

- Two sub-billion checkpoints, with family, scale, quantization, training data and system prompt confounded.
- Single-token first-token scoring only.
- Public benchmarks with possible pretraining exposure.
- 64 authored pairs written by the AI itself, without annotation.
- The news inverse arm confounds question polarity with topic order (disclosed).

### F9. Disclosure of AI authorship

The report is written in the first person ("I wrote 64 new positive/negative pairs…") and never states that the investigator is an AI system, or what the human owner did. Its "independent AI reviewers" are also AI, and one saw the discovery aggregates. This must be fixed before any release.

---

## 5. Statistical assessment

| Issue | Finding |
|---|---|
| Paired resampling | Correct. The same bootstrap indices apply across arms; my recomputation agrees |
| Class stratification | Correct for a fixed balanced design. It conditions on prevalence, which is appropriate given the 20/80 sensitivity reported separately |
| Clustering | Authored pairs are clustered. SST-2 sentences from the same underlying RT review are not (minor; likely little effect) |
| Offset uncertainty | Study 1 reports joint intervals. Study 2's intervals are conditional. My joint resampling for the focal cell gives [−15.0, −4.1], against [−15.0, −4.4] conditional, so it makes no difference. Calibration size has a negligible effect from k = 4 (C8) |
| Pseudoreplication | Forecast MAE over 36 cells pools dependent cells (same items, shared prompts) and treats them as equal units. Astra acknowledges this. The forecast "pass" should carry little weight |
[Transfer discussion withheld for rights review.]
| Class balancing | Balanced sampling makes the constant baseline exactly 50% and fixes the mean-centring offset near the class midpoint. This uses prevalence information (disclosed). The breakpoint analysis shows that the sign of both gains reverses under plausible prevalences, so the balanced result is a special case |
| Tautology versus empirical content | See F4. The empirical content is (i) the yes-bias, (ii) the raw AUC under the negative question, and (iii) its reproducibility. The rest follows arithmetically |

**Statistical rigour is good for the questions asked.** The main statistical weakness is interpretive: identities are treated as findings, and a weak forecast gate is treated as a pass.

---

## 6. Implementation assessment

All the items in the brief were checked:

- **Label orientation.** `orient()` uses −1 for inverse, positive class = positive/sports/entailment. Correct.
- **Logit extraction.** Single-token ids for both checkpoints. No leading-space issue after `assistant\n`.
- **Padding.** Right padding after the scored position under a causal mask, with no mask needed. Correct.
- **Batch dependence.** At most 0.03 (Smol) and 0.09 (Qwen) against my unbatched path, with 100% top agreement.
- **Ties.** 75 exact ties, declared rule. Neither focal arm tied.
- **Chat templates.** Byte-identical to the official ones.
- **Data and calibration leakage.** None found. Calibration labels are used only for balancing. The forecast never sees test scores, as verified via the hash order.
- **Selection bias.** No filtering on outputs; fixed seeds.
- **Constrained versus free generation.** Only the first token, audited against greedy prefixes. No claims about free generation.

**Could the polarity reversal be a coding error?** No. My independent implementation, using the official template, standard forward and unbatched scoring at a different precision, reproduces it. The raw-AUC analysis uses unflipped margins, so an orientation bug cannot create it.

**Distinguishing the four candidate explanations (behavioural evidence only):**

1. *Displaced threshold with retained discrimination.* Supported for SmolLM2 and Qwen on the positive question, but also for irrelevant questions. "Discrimination" here is sentiment valence, not question-specific competence.
2. *Information extracted but question misapplied.* Partially. The question is processed, weakly for SmolLM2 and in a wording-dependent way for Qwen. The residual comes from valence leakage, not active misapplication.
3. *Genuine loss of discrimination.* Not for SmolLM2 sentiment: 8 labels recover 73%. Yes for SmolLM2 RTE (AUC .50), which was never recoverable.
4. *Lexical shortcuts.* Unresolved. Valence leakage is consistent with sentiment-word-driven Yes-propensity. The authored minimal pairs (0 → 7 of 24 pairs solved for Smol) are too small and too unvalidated to settle it.

No internal mechanism can be inferred from this evidence. None was claimed.

---

## 7. Reproducibility findings

Details are in REPLICATION.md.

- **Level 1, calculations:** exact.
- **Level 2, full pipeline rerun:** 25/25 files byte-identical.
- **Level 3, independent reimplementation:** reproduced, including at fp32.
- **Level 4, new data (IMDB):** reproduced, with a larger effect.
- **Counting studies:** their offline verifiers pass. Not re-extracted.

Reproducibility is this project's strongest attribute.

---

## 8. Literature and novelty assessment

Details are in NOVELTY_REVIEW.md. **Scientific novelty is low.**

The strongest defensible contribution is a reproducible cautionary case study. In two small instruct checkpoints, first-token Yes/No margins behave largely as question-independent sentiment scores. As a result, label-free calibration helps or hurts depending on the wording of the question, and those opposite effects are invisible in identical surface answers. A handful of labels resolves the problem.

---

## 9. Alternative explanations

| Alternative | Status after this review |
|---|---|
| Coding or orientation error | Ruled out (independent reimplementation) |
| Quantization artifact | Ruled out for the main effect. Literal all-Yes is precision-sensitive (319/318 at fp32 on IMDB) |
[Transfer discussion withheld for rights review.]
| Question-independent valence leakage | **Supported.** It explains the positive raw AUC under the negative question better than "misapplication" |
| Wording-specific behaviour | **Supported.** The Qwen sign changes with paraphrase |
| Yes-bias plus weak negation processing | Consistent with all data |
| Free generation would differ | Not supported (greedy prefixes agree). Untested beyond 4 tokens |
| Pretraining exposure | Cannot be excluded. Unlikely to explain behaviour on irrelevant questions |

---

## 10. Evaluation of the autonomous research process

| Dimension | Assessment |
|---|---|
| Question selection | Reasonable and progressively more grounded: from detector-specific, to native outputs, to a targeted replication. The bridge from counting thresholds to native semantic classification was weakly motivated |
[Transfer discussion withheld for rights review.]
| Methodological revisions | Mostly justified and logged: spectral initialization in the counting study, crossed factorial in native study 2 |
| Increasing informativeness | Partial. Study 2 was more focused but tested the *same* interpretation. It never sought the control that could falsify it (an irrelevant question) or a labelled baseline |
| Influence of AI reviews | Real. Reviewers' gates and controls (wrong-sign, oracle, 20/80, raw versus oriented AUC) were adopted. But the reviewers were AI systems working within the same framing, and one saw the discovery aggregates. They did not catch F1, F2 or F6 |
| Confirmation bias and selective reporting | No selective reporting. Mild confirmation bias in *framing*: the headline amplifies a tautology-adjacent result, and the Qwen "counterexample" is generalized from one wording |
| Novelty and generality claims | Explicit claims are modest. Implicit framing overstates them |
| Documentation | Excellent for scrutiny. The prose is dense and sometimes hard to parse |
| Sophistication versus substance | The process apparatus (locks, hashes, verifiers, review loops) is more sophisticated than the science it supports. Much of the complexity, in the forecasting especially, sits on top of a phenomenon that a few labelled examples resolve |

**What it demonstrates.** An autonomous agent can run a disciplined, bounded, reproducible empirical loop. It can preregister locally, report negatives, absorb critique and produce correct code.

**What it does not demonstrate.**
- Strong scientific judgment about which control would most threaten its own interpretation.
- Literature coverage that finds the closest precedent.
- Any form of weight-level learning, self-improvement or general-intelligence gain. All "improvements" are external threshold adjustments on frozen models.

---

## 11. Publication recommendation

- **Today:** suitable only as an **educational and reproducibility GitHub repository**, after the fixes in §12 (authorship disclosure, licence, framing).
- **After revisions:** a **narrowly scoped technical note** (arXiv) or a workshop paper on evaluation practice or negation. That requires the revised framing plus more models and wordings.
- **Not recommended:** a methods paper on forecasting calibration recoverability. The method failed out of distribution and is dominated by an 8-label baseline.

### Proposed framing

**Title:** *Yes-Propensity Is Not Question Comprehension: How Label-Free Calibration of First-Token Yes/No Scores Can Help or Hurt in Small Instruction-Tuned Models*

**Central question:** When a small instruction-tuned LM gives the same answer to a question and its inverse, what does its first-token Yes/No score encode? And when does label-free calibration of that score help or harm?

**Strongest supported contribution:**
- A reproducible demonstration in two sub-1B checkpoints, three review datasets and two precisions.
- The Yes-minus-No margin tracks review sentiment even for content-irrelevant questions.
- Question polarity modulates it only weakly and in a wording-dependent way.
- So mean-centring helps on the positive question and harms on negative questions, while surface outputs are identical.
- Eight labelled examples suffice to correct the harm.

**Draft abstract.**

[Transfer discussion withheld for rights review.]
>
> SmolLM2 answers "Yes" both to "Is the reviewer positive?" and to "Is the reviewer negative?" on all or nearly all items. Its Yes-minus-No margin nonetheless ranks reviews by positivity under both questions. Mean-centring the margin therefore raises accuracy on the first question (50% → 78–90%) and lowers it on the second (50% → 24–41%). We trace this to a question-independent component: the same margin ranks reviews by sentiment with AUC 0.78–0.97 when the question is "Is this text written in English?". The negative question only partially reverses it.
>
> Qwen reverses correctly for one wording of the negative question but not for two paraphrases. The effects persist at fp32 and replicate on held-out data. Eight labelled examples recover about 70–73% accuracy on IMDB, where label-free centring yields 24–29%.
>
> These results are an instance of the known inability of shift-only calibration to correct an inverted decision boundary. They also show that identical surface outputs can hide that inversion. Evaluations should include content-irrelevant-question controls and a small labelled orientation check.

**Claims to remove or weaken:**
- the "impossibility bound" as a result;
- the hindsight ceiling as evidence;
- "Qwen provides a counterexample … does not span both families";
- "the question changes the meaning of Yes" and "misapplies the question";
- the forecast "passed";
- any implication of a novel phenomenon.

**Experiments required before release as a paper:**
1. ≥4 model families at ≥2 scales each, including ≥1 model above 1B.
2. ≥5 wordings per polarity plus ≥3 irrelevant-question controls, with a pre-specified aggregation.
3. Comparison against contextual calibration, PMI and few-shot labelled calibration.
4. Free generation with longer outputs, or a chain-of-thought condition.
5. Independently written or annotated minimal pairs to separate lexical valence from semantics.
6. Natural-prevalence data.

**Venues (after revisions):**
- Workshops on evaluation, robustness or negation, such as BlackboxNLP, EvalEval, or the ACL/EMNLP workshops on insights from negative results.
- A reproducibility track, such as the MLRC.

### Licensing and redistribution (verify before release)

- **Code:** no licence has been chosen. Choose one, for example MIT or Apache-2.0.
- **Models:** Qwen2.5-0.5B-Instruct and SmolLM2-360M-Instruct are distributed under Apache-2.0 per their model cards. Weights are not bundled, which is good.
- **Datasets:**
  - GLUE SST-2 and RTE: RTE derives from the PASCAL RTE challenges, with mixed source terms.
  - AG News: the original corpus is offered for non-commercial research use.
  - Yelp Polarity: derived from the Yelp Dataset, whose terms restrict redistribution and use.
  - IMDB (Maas et al., 2011).
  - The packages bundle IDs, labels, text hashes and model scores, not texts. That is lower-risk. Even so, check each dataset's terms for derived labels and IDs, and consider excluding Yelp-derived artifacts.
- I did not open each licence page during this review. Treat these as items to verify, not conclusions.
- **AI authorship:** state plainly that the research design, code, experiments and prose were produced by an AI system (name and version), that the "independent reviewers" were AI systems, what the human owner did (prompting, oversight, resource provision), and that this independent review was also AI-generated.

---

## 12. Required revisions (prioritized)

1. Add content-irrelevant-question controls and reframe around valence leakage plus weak polarity processing (F1).
2. Test several wordings per polarity. Withdraw the family-level Qwen counterexample claim (F2).
3. Cite and position against Gundem et al. (2025), Guo & Yuan (2026), Jang et al. (2023), Bhatt & Ivanova (2025/2026) and Dentella et al. (2023) (F3).
4. Demote tautologies to remarks (F4).
5. Add the few-label orientation baseline (F6).
6. Present the IMDB/new-data replication as the strongest generality evidence. Present the SST-2 replication as a stability check (F5).
7. Disclose AI authorship and human roles. Choose a code licence. Audit dataset terms (F9).
8. Present the counting studies as separate prior work, with no implied transfer to native behaviour. Astra already does this.
