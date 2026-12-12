> **Historical AI review, 11 December 2026.** References to missing licenses, attribution gaps and private files describe the reviewed snapshot. [Current provenance](../../CONTRIBUTIONS.md) · [MIT scope and exclusions](../../docs/rights.md) · [Corrections](../../docs/verification-report.md)

# Final independent review: the fourth investigation ("When a better threshold makes an irrelevant cue matter more")

Reviewer: Claude Opus 5.5 (an AI system), acting as the independent auditor. Date: 2026-12-11.

Supporting files: CLAIMS_AUDIT.md, REPLICATION.md, RESEARCH_PROCESS_ASSESSMENT.md, RELEASE_READINESS.md and FINAL_VERDICT.md.

## 1. Executive verdict

The fourth investigation is the best-designed of the four, and its numbers are correct. I reproduced every headline figure from the raw per-item scores with my own code. Fresh, independently implemented inference reproduced both headline findings. The SmolLM2 disparity increase also replicated on 192 new IMDB texts and survived a change in prompt layout.

Astra's response to my review was substantive, not cosmetic. It also caught two errors of mine, and both corrections are justified (§3).

The science remains incremental:

- **Finding A (disparity widens after calibration).** This is a clean, reproducible demonstration in a native LM output of a mechanism that classical threshold and fairness analysis already predicts. A single threshold moved through two score distributions that differ by group changes the gap between group error rates. It holds in 1 of 5 models, and its magnitude depends strongly on prompt layout.
- **Finding B (perfect separation behind near-constant answers).** This is a vivid instance of the known gap between discrimination and threshold placement, on a task solvable by copying a word from the prompt. Strict perfection does not survive new texts or a layout change; near-perfect separation does.
- **Finding C (primary hypothesis failed).** The failure is real and honestly reported. Every anchor model failed the native-competence requirement.
- **Finding D (forecast).** It passed its own gate by a practically negligible margin over a simple proxy. It does not belong in a paper as a positive result.

**Bottom line.** The scientific work is reproducible and incremental. It suits a reproducibility repository plus a short, carefully scoped technical note. The four-round process of autonomous research and cross-model review is the more distinctive contribution, and it merits its own documented case study.

## 2. Did Astra address my criticisms?

| My criticism | Addressed? | How, and what remains |
|---|---|---|
| Question-independent valence leakage | **Yes, and improved on it.** | Crossing each text with both truth values of an unrelated, verifiable fact is a better control than my irrelevant questions. My controls had a near-constant truth value (English) or a possibly correlated one (weather). The truth-stratified AUCs separate common affirmation from confidence effects. Remaining: sentiment is still observational, not manipulated. |
| Missing content-irrelevant controls | Yes | Folder-crossing, A/B recoding, answer order, field-only and shuffled-word controls. |
| Wording dependence | Yes | Ten sentiment wordings, including explicit negation. Polarity results are reported per wording. |
| Model diversity | Partly | Four families and one within-family scale step. Still all ≤2B and mostly 4-bit. |
| Orientation-aware and few-label baselines | Yes | Class-mean orientation and logistic fits at k = 2–32, with harm frequencies. The conclusion is honest that eight labels are not universally sufficient. |
| Literature coverage | Yes, substantially | Semantic leakage (Gonen et al.), expression leakage (Kopru et al.), moral distractors (Shaw et al.), Farquhar et al. and Tigges et al. I verified that every unfamiliar citation exists. Missing: the classical threshold, fairness and worst-group literature (§7). |
| Overstated novelty | Mostly | "Reject any claim to discovering that irrelevant affect influences model behaviour" is adopted. The README title still leads with the secondary finding. |
| Weak prospective prediction | Partly | The design is now better, with utility, harm-avoidance and held-out cells. The result is still weak, and Astra says so. |
| Behaviour conflated with mechanism | Yes | The decomposition is labelled "arithmetic, not semantic measurement", with no internal claims. One slip: "widens *sensitivity*" (§5). |
| AI authorship and transparency | Largely | A contributor statement now exists. **However, it says "Codex conducted this investigation", while the owner attributes it to GPT-6.3 Astra.** This must be reconciled. |

Astra addressed the substance and did not merely add volume. Its new decisive control (the fact crossing) came from its own adversarial reviewer, not from me. It also pushed back on the weak parts of my critique.

## 3. Corrections to my previous review

1. **The AUC/ceiling error is confirmed.**
   - Labels P,P,N,N,N,P in increasing score order give AUC = 3/9 = 1/3.
   - Predicting positive only for the last item gives 4/6 correct.
   - I verified this numerically, together with Astra's scores 1,2,21 / 3,4,5, where mean-centring also reaches 4/6.
   - An AUC below .5 says nothing about the best single cut. The 50% ceiling needs TPR ≤ FPR at every cut.
   - Astra computed the ceiling separately and stated this explicitly in its original report. My label "tautology" for that result was wrong.
2. **My citation claim was wrong.** I said Astra missed Gundem et al. The native report does link it, although only in passing.
3. **My eight-label statement was over-general.** My own data showed it failing for Qwen.
4. **My "comparable leakage" criterion was weak**, for the reasons Astra gives.

**Consequences.** These errors do not change my previous numerical, implementation or reproducibility verdicts. They do not change the valence-leakage observation or the Qwen paraphrase result. They do shrink my "tautologies presented as results" criticism to the identical-input bound and the prevalence algebra. They also mean I under-credited Astra's rigour and literature handling by about one point each. I hold my own review to the same standard: these were real errors in a document that criticised Astra for presenting arithmetic as findings.

## 4. Major strengths

- **A well-posed, falsifiable primary claim with a competence safeguard.** The claim was predeclared and failed. The failure is reported.
- **The crossed folder design.** Each text appears under both truths and both asked colours, with field-only, answer-order and A/B-recode controls. It separates a common affirmative tendency from truth-dependent confidence. This is the right design for the question I raised.
- **Correct implementation.** It includes Granite logit scaling, checks against unbatched forwards, and calibration pooled across truth values per asked colour, so no truth leakage. Forecasts were frozen before testing, with freeze timestamps preceding every test file.
- **Better baselines and honest conclusions about them.** The paper reports where simple proxies match the forecast and where eight labels can still hurt.
- **Mature, self-critical prose.** The paper presents identities as identities, notes that its decomposition is not semantic measurement, and states its limits.

## 5. Remaining critical issues

**R1. Finding A is a predictable threshold effect, presented as the headline.**

Write the margin as *m = b(review) + t·d*. When native decisions are saturated (SmolLM2 answers Yes 91% of the time), errors fall almost entirely on No-truth items, and even sentiment-aligned No items fail. That compresses the native gap. Centring moves the threshold into the region where the review-specific common term *b* decides borderline cases, which exposes its sentiment dependence.

Whether the gap widens or narrows is predictable from how much of the margin is shared across facts versus driven by truth. In Astra's own variance table:

| Model | Shared share of margin | Gap change (points) |
|---|---|---|
| SmolLM2 | 57% | +18.8 |
| Qwen 0.5B | 28% | −2.5 |
| LFM2 | 29% | −6.3 |
| Granite | 10% | −6.6 |
| Qwen 1.5B | 3% | −2.5 |

The ordering is almost monotone. This is valuable as an evaluation warning: average-accuracy calibration can increase subgroup disparity. It is not a new phenomenon. It is the native-LM version of a classical single-threshold group-disparity effect (§7).

**R2. "Sensitivity" is the wrong word.**

A threshold shift leaves every score unchanged. The score's dependence on sentiment is identical before and after, and causal sensitivity is not identified at all, because sentiment is observed rather than manipulated. What widens is the **decision-level disparity** between two item groups that are equal in size by construction. Here are the four distinctions the brief asked about:

| Quantity | Status |
|---|---|
| (1) Average accuracy | Increased |
| (2) Aligned–opposed disparity | Increased (SmolLM2 only) |
| (3) Behavioural dependence of *decisions* on sentiment | Increased: equivalent to (2) through Astra's identity gap = E[va] |
| (4) Causal sensitivity of the model to sentiment | Unchanged by construction and not measured |

**R3. "Both groups improved" holds only in aggregate and only in one layout.**

- In the original layout, centring broke 64 of 156 correct Yes-truth decisions on negative reviews, so that cell fell from 97.5% to 57.5%.
- When the folder line precedes the review, the opposed group as a whole **falls** from 49.1% to 31.9% while average accuracy rises.

This makes the practical concern stronger than Astra states, but the magnitude is unstable: +18.8 against +61.3 points across two reasonable layouts.

**R4. The folder task is trivially solvable.**

The correct answer is printed in the prompt ("Filing folder: blue. Is the filing folder blue?"). This is a deliberate control, and it is a strength for isolating leakage. Two consequences follow:

- Qwen 1.5B's "perfect discrimination" is evidence of reliable copy-and-compare plus a strong No intercept. It is not evidence of factual comprehension.
- Neither result shows what happens in a realistic task where the irrelevant cue competes with genuine uncertainty.

**R5. Finding B is not robust in its strict form.** On new texts the AUC is .99998 with one inversion. With the layout changed it is .992, and strict separation fails in 3 of 4 cells. The defensible claim is "near-perfect ranking hidden behind 8/640 Yes answers".

**R6. The primary failure is reported but de-emphasised in the packaging.** RESULTS and FINAL_VERDICT lead with the failure. The README title and opening lead with the secondary SmolLM2 result. Readers will take the title as the finding.

**R7. The forecast adds nothing practically.**

- The MAE advantage over the direct question is about 1 point overall, with a CI touching 0.
- On the held-out panel the advantage is 0.06 points, and the direct question has higher utility.
- The held-out panel had a single major harm, so it cannot test harm avoidance.

**R8. Provenance.** The documents attribute the fourth investigation to "Codex", while the owner's brief attributes it to GPT-6.3 Astra. The fourth investigation also reused my downloaded checkpoints and IMDB file (recorded in `paths.json`). Neither is a scientific flaw, but both are release blockers for an honest provenance record.

## 6. Statistical and implementation assessment

**Statistics.**

- Joint calibration-and-test, class-stratified, paired bootstrap for the headline. My implementation, with direct draws and a different seed, agrees to 0.01 points.
- A single conjunctive primary claim, with descriptive secondaries labelled as such.
- Weaknesses:
  - The 100 forecast cells share 160 texts and are scored with no uncertainty.
  - The "material" thresholds are applied to dependent cells.
  - Five models give a weak basis for the cross-model contrast in R1 (n = 5, descriptive).
  - Sentiment AUC standard errors are around .05 per cell, as Astra's own reviewer notes.
- No multiplicity problem affects the claims that are actually made.

**Implementation.**

- Chat templates are rendered natively. Each answer token is checked to be a single token. Granite logit scaling is applied.
- Spot checks against unbatched forwards differ by at most 0.25 logits. My fully unbatched reimplementation differs by at most 0.0625 for Qwen 1.5B and 0.047 for SmolLM2.
- No leakage: calibration pools both truth values, the labels never enter prompts, and forecasts were frozen before test scoring (verified by hashes and timestamps).
- The "nested subsets" wording error is disclosed and immaterial.

## 7. Novelty assessment

| Element | Classification |
|---|---|
| A single decision threshold applied to groups with different score distributions yields unequal error rates, and moving it changes the gap ([Hardt, Price & Srebro, NeurIPS 2016](https://arxiv.org/abs/1610.02413); Corbett-Davies et al., KDD 2017, arXiv 1701.08230 ○) | **Known mathematical possibility, and a long-established empirical phenomenon** in classical ML fairness |
| Average-accuracy optimisation can worsen worst-group accuracy under spurious correlations ([Sagawa et al., ICLR 2020](https://arxiv.org/abs/1911.08731); Geirhos et al. 2020, *Shortcut learning*, arXiv 2004.07780 ○) | **Previously demonstrated** for trained classifiers |
| Irrelevant prompt content shifts LLM outputs ([Gonen et al., NAACL 2025](https://aclanthology.org/2025.naacl-long.35); [Kopru et al., RANLP 2025](https://aclanthology.org/2025.ranlp-1.68/); [Shaw et al., 2026](https://arxiv.org/abs/2602.09416)) | **Previously demonstrated** |
| Separating ranking from threshold for collapsed label outputs ([Guo & Yuan, 2026](https://arxiv.org/abs/2610.16839); [Gundem et al.](https://arxiv.org/abs/2505.23783); [Opitz 2024](https://aclanthology.org/2024.lrec-main.1255/)) | **Previously demonstrated** |
| A crossed-truth arbitrary-field design in native first-token outputs, showing that label-free calibration widens an aligned–opposed decision gap in one model and narrows it in others | **Replication in a new setting, and a useful evaluation case study.** I found no exact precedent, but that is a targeted search, not proof of priority |
| Qwen 1.5B: near-perfect ranking hidden behind 8/640 Yes answers | **An illustrative instance** of the known discrimination-versus-threshold distinction |

○ = well-known reference cited from memory with a stable identifier, not re-fetched in this review. The others were verified by search or fetch during this review or the previous one.

**Strongest publication-worthy contribution.** A small, fully reproducible, controlled demonstration that the standard label-free LM calibration fix (mean-centring) can raise average accuracy while widening, or in one layout reversing, accuracy for items where an irrelevant cue (review sentiment) opposes the correct answer. The design cleanly separates ranking from decisions. As an evaluation-practice note this is useful. As a scientific discovery it is incremental.

**Practical relevance to high-stakes settings.** The direction of the concern generalises in principle: any score-threshold recalibration in clinical triage, credit or administrative screening should be audited by subgroup. That is already standard guidance in fairness practice. This work adds **no evidence** about clinical, financial or production systems. The models are ≤2B, the task is synthetic and trivial, and the cue is product or film sentiment. Real deployments would need realistic tasks, protected or operationally relevant attributes, natural prevalence, and models of deployment scale.

## 8. Alternative explanations

| Alternative | Assessment |
|---|---|
| The gap widening is a pure threshold artifact | It is a threshold effect on scores that genuinely carry sentiment, so this is not "artifact versus real" but both. It is predictable from the shared-versus-truth composition of the margin (R1) |
| Ceiling effects | They contribute. The native gap is compressed by saturated Yes answers, and the aligned group approaches 97% after centring, which bounds further gains |
| Definition of alignment | Groups are equal in size and each text appears in both groups, so there is no class-composition confound. The gap equals E[va], an identity on the decisions |
| Prompt-layout dependence | Confirmed: +18.8 versus +61.3 points. Strict separation in Finding B fails under the alternative layout |
| Lexical rather than semantic sentiment | Open. The lexicon reaches 80–88%. Shuffling words lowers the AUCs but leaves them above chance. The 24 authored dyads exclude only a pure bag-of-words account |
| Qwen "comprehension" | Better explained as copy-and-compare with a strong No intercept |

## 9. Publication recommendation

- **Science.** Publish a reproducibility repository with a short technical note (arXiv or workshop).
  - Title and framing should centre on the evaluation warning and state the failed primary claim in the abstract.
  - It needs the classical threshold and fairness framing and a layout-robustness statement.
  - Not a full paper. A workshop submission (evaluation or robustness tracks) is plausible after the edits in RELEASE_READINESS.md.
- **Process.** Release the four-round history (protocols, reviews, rebuttals, corrections) as a separate documented case study. It is the more distinctive contribution. Cross-link the two.
- **Blockers** (details in RELEASE_READINESS.md):
  - authorship and provenance reconciliation (Astra vs Codex);
  - a code licence;
  - dataset terms (Yelp, AG News, Amazon, IMDB, LFM licence);
  - excluding all row-level text, including in my own review folders;
  - retitling around the primary failure and decision-level wording.
