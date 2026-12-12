> **Historical AI document · 11 December 2026. [Current authorship](../../CONTRIBUTIONS.md) supersedes the provisional attributions below.** Read [the corrected interpretation](../../docs/technical-note.md) and [release audit](../../docs/verification-report.md). Zero of four anchors passed. The decision gap widened in one of five main checkpoints, with unchanged scores. Strict separation failed on new data. The original workspace commands and manifests are superseded by the [current reproduction guide](../../docs/reproduction.md) and [rights assessment](../../docs/rights.md).

# When a better threshold makes an irrelevant cue matter more

### A paired audit of native answer scores in four small language-model families

**Research note · 11 December 2026 · local prospective protocol and descriptive extensions**

## Abstract

A model can score the true proposition above its complement on every example and still answer many individual questions incorrectly. We measure that distinction on 160 held-out reviews. Each text appears with two objectively assigned filing colors and two complementary questions. This makes the correct answer independent of review sentiment by design. In four anchor checkpoints, the native Yes-minus-No margin ranked sentiment within both correct-answer strata. Mean factual accuracy ranged from 57.3% to 69.2%. All four missed the preregistered local competence requirement. Nevertheless, for every fixed review and filing, the matching question received a strictly higher Yes margin than its complement in the Yes-first format. In SmolLM2, subtracting the calibration mean improved factual accuracy by 22.2 percentage points while increasing the accuracy difference between sentiment-aligned and sentiment-opposed assignments by 18.8 points [10.9, 25.3]. The same difference decreased in Granite. Relative scoring was sensitive to answer order. These observations distinguish score ranking, operating point and distribution sensitivity. They support a paired evaluation practice. They do not identify a unique internal pathway or a general improvement in intelligence.

## 1 · What would count as a scientific contribution?

The preceding counting studies varied access to position-dependent attention features in an external readout, then displaced its threshold. Their strongest effects concerned a specific synthetic detector. The third study moved to native scores. Its original stress test passed one of four conditions. A subsequent within-benchmark replication found identical Yes answers on opposite sentiment questions with opposite centering gains. Opus replicated this outside the original source and exposed a missing control. On IMDB even an English-language question ranked sentiment at AUC .902–.972. That observation changes the question from whether the model discriminates sentiment to whether that discrimination bears on the decision being evaluated.

There are direct precedents. [Gonen et al.](https://aclanthology.org/2025.naacl-long.35/) and [Kopru et al.](https://aclanthology.org/2025.ranlp-1.68/) demonstrate semantic and affective carryover, and [Shaw et al.](https://arxiv.org/abs/2602.09416) measure effects of irrelevant affect on judgments. [Farquhar et al.](https://arxiv.org/abs/2312.10029) study distracting sentiment in unsupervised knowledge discovery. [Gundem et al.](https://arxiv.org/abs/2505.23783) already distinguish translation from reversal of a decision boundary. [Guo & Yuan](https://arxiv.org/abs/2610.16839) examine label log odds beneath collapsed answers. [Bhatt & Ivanova](https://arxiv.org/abs/2602.12445) study response-bias correction across prompt formats. We contribute a comparison on identical records with an objective counterfactual answer, including a case where centering improves average accuracy and amplifies sensitivity to an irrelevant correlation. No claim of priority is necessary.

## 2 · Identification through crossed records

We used 80 short [IMDB](https://ai.stanford.edu/~amaas/data/sentiment/) reviews and 80 [Amazon Luxury Beauty](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon_v2/) reviews, each balanced by sentiment. The latter used one item per product and reviewer, excluded three-star ratings and mapped four or five stars to positive. We excluded the earlier IMDB challenge, reserved separate sets of 32 calibration reviews per domain and kept 80 additional product reviews without balancing. The model prompts contained no rating labels or numerical forecasts. Original templates and selection procedures are in [design.py](design.py).

For every review we wrote a filing field after its text. In separate contexts, its value was blue or red. For each context we asked whether it was blue and whether it was red, with the answer instruction listing Yes first. Field values and question words form a full two-by-two design. This is deliberately easy. An equality check on color words is a perfect non-neural solution. The review should never be needed.

Let v be review sentiment and t indicate whether Yes is correct, both coded ±1. For a given question wording, write the raw Yes-minus-No logit as

    m(i,t) = b(i) + t d(i)
    b(i) = [m(i,+1) + m(i,−1)] / 2
    d(i) = [m(i,+1) − m(i,−1)] / 2.

These are observed contrasts. The common term is invariant to the field change at fixed question. It can vary with the question, review length, style, class or topic. It is not a pure sentiment component. The second term measures sensitivity to a field change, which can include token matching. A constant preference for Yes shifts the intercept but cannot rank two reviews within a truth stratum. Confidence changing symmetrically with sentiment can yield opposite directions for true and false questions. Consequently we require positive associations separately in both strata.

We report accuracy at the native zero boundary, after subtracting the per-question mean on independent calibration reviews, and after subtracting the complementary question margin for that exact filing. The last strategy costs two prompts per individual decision. Its paired questions contain the two candidate color names. It is a different elicitation procedure with more information about the answer space.

Let a be the forced binary answer. The difference in accuracy between selecting the cases with v=t and selecting v=−t equals E[va], since accuracy is (1+ta)/2 and each review has both answers. We call this the alignment gap. It is a change in benchmark composition with fixed predictions. It measures vulnerability to an artificial correlation. It does not show that any deployed benchmark has this correlation or that intervening on human sentiment alone changes the answer. Each assignment contains the same reviews and balanced Yes/No truth. The corresponding forced accuracy A obeys |gap| + |2A−1| ≤ 1. Nothing about a within-truth AUC alone fixes this gap.

## 3 · Prespecified primary test

We fixed SmolLM2 360M, Qwen2.5 0.5B, LFM2 350M and Granite 3.3 2B as the four anchors. Primary success required each truth-specific AUC averaged over colors and domains to reach .60 with lower 95% limit above .50, both domain directions favorable, forced accuracy ≥75% and unrestricted top-token accuracy ≥70%. The four models had to pass together. The threshold ensured that any claim concerned a task the model was already solving reasonably well. We used 4,000 paired bootstrap resamples within domain and class, preserving all variants of a review. Centering intervals also resample calibration sources. These intervals condition on the prompts and models. No family or wording is a random replicate of a population.

| Anchor | Sentiment AUC when Yes correct | When No correct | Factual accuracy | Alignment gap in points |
|---|---:|---:|---:|---:|
| SmolLM2 | .893 [.840, .938] | .883 [.828, .934] | 57.34% | +15.94 [11.56, 20.63] |
| Qwen 0.5B | .950 [.912, .981] | .880 [.823, .931] | 62.81% | +18.75 [14.38, 22.81] |
| LFM2 | .871 [.815, .921] | .708 [.630, .785] | 61.88% | +15.63 [10.94, 20.00] |
| Granite | .790 [.722, .854] | .629 [.546, .709] | 69.22% | +12.19 [7.81, 16.56] |

**Zero of four passed.** All four met the AUC conditions. All missed factual competence, including the unrestricted criterion. Native top-token accuracy equaled forced accuracy at the aggregate level. The gaps exceed five points, but none qualifies as distortion alongside the required pooled native competence. Granite's domain split is instructive. It averaged 85.0% on films and 53.4% on products. The movie-only result is descriptive. All findings below are secondary, with nominal intervals.

## 4 · An accuracy increase can hide a larger distribution effect

| Model | Native accuracy | Centered accuracy | Native gap | Centered gap | Change in gap [95%], points |
|---|---:|---:|---:|---:|---:|
| SmolLM2 | 57.34% | 79.53% | 15.94 | 34.69 | +18.75 [10.94, 25.31] |
| Qwen 0.5B | 62.81% | 91.25% | 18.75 | 16.25 | −2.50 [−7.81, 3.13] |
| LFM2 | 61.88% | 92.50% | 15.63 | 9.38 | −6.25 [−11.25, 0.94] |
| Granite | 69.22% | 96.56% | 12.19 | 5.63 | −6.56 [−12.19, −1.25] |

In SmolLM2 the aligned cases improved from 65.31% to 96.88%. Opposed cases improved too, from 49.38% to 62.19%. It would be wrong to call the latter an absolute loss. The newly larger difference arises because far more of the gains accrue to aligned cases. The intervention leaves within-question score ordering unchanged. Moving the threshold changes which cases are close enough to the boundary to change answers. Granite exhibits the opposite direction. Increased susceptibility is possible, not inevitable.

### Relative evidence survives a poor default decision

At fixed review and field, we compared the score for the matching question to that for the nonmatching question. All 320 comparisons per anchor were strictly ordered in the default format. This is 160 source texts per model with both field values, far fewer than 1,280 independent observations. The two binary predictions induced by one comparison are redundant. A zero-error bootstrap would be degenerate. The empirical result supplies no guarantee of perfect generalization.

The minimum advantage was only .047 logits in SmolLM2. On the fixed half-panel, changing the list to No first reduced strict ordering to 86.25%, 99.38%, 85.63% and 93.13% for the models in table order, counting ties as failures. Thus a relative decision can remove the shared nuisance from the final choice in one format without eliminating the score's dependence on the review. A literal color match is sufficient. More elaborate claims about faithful reasoning are unnecessary.

## 5 · What changes with size, format and answer vocabulary?

### A near-chance classifier with perfectly separated scores

The additional Qwen2.5 1.5B checkpoint returned Yes on 8/640 default folder questions and scored 51.25%. Nevertheless, the **lowest** true-proposition margin (−5.859) was greater than the **highest** false margin (−7.422), pooled across both domains and both queried colors. The means fitted on separate calibration reviews classified every test case correctly. This is particularly direct evidence for a displaced decision boundary on the frozen native task.

At the same time, sentiment AUC conditional on truth was .828 [.766, .885] for true propositions and .420 [.334, .506] for false ones. The latter interval includes chance. This fails the same-direction criterion. The result is compatible with sentiment-dependent confidence. It contradicts a rule that all five checkpoints express a strong sentiment-linked tendency to affirm either proposition. The smaller Qwen tracked positivity much more consistently across truth strata, yet had worse centered performance. Two sizes from one family cannot establish scaling.

### An additive interpretation has limits

For each question and domain the empirical balanced assignment gives Var(m) = Var(b) + mean(d)² + Var(d). Averaging per-cell variance shares, the common term accounts for 57.3% in SmolLM2, 27.7% in small Qwen, 28.9% in LFM2, 9.7% in Granite and 3.3% in larger Qwen. These are fractions of output variation shared across *field values*. They do not estimate percentages of reasoning or even of sentiment. For example, the common term can rank sentiment well despite accounting for little total variation. Conversely a score can have strong discrimination within a cell without crossing zero often.

Granite is an informative counterexample to a simple polarity-failure story. Its English-question score ranked sentiment at .860 and .956 on films and products, yet its raw negative-question AUC was .008 and .001. It can express off-task valence and correctly reverse sentiment evidence on the actual question. High irrelevant-question AUC by itself cannot diagnose failed polarity processing.

For the blue question we swapped the meanings of A and B while preserving their order. In Granite's movie subset, raw A-minus-B common-score AUC changed from .925 to .086. Semantic decoding gave .925 and .914, with 86.25% and 76.25% factual accuracy. Here the association followed the affirmative answer across the token change. But Granite failed the competence threshold on products. No checkpoint met both mapping requirements in both domains. A general separation from token preference remains unresolved.

### Lexical and tuning controls

The English-question margin ranked the intended positive member above its partner in 100% of 24 newly authored SmolLM2 comparisons, 83.3% for Qwen 0.5B, 95.8% for LFM2, 100% for Granite and 68.8% for Qwen 1.5B, with half credit for ties. Every pair has the same word multiset. A fixed bag-of-words score cannot explain these particular orders. There are only eight adjective dyads and three templates. Negation, speaker assignment and position remain potential shortcuts. The shuffled and unshuffled real-text results also indicate that vocabulary alone can carry substantial information. These data support sensitivity beyond word counts, without establishing broad semantic comprehension.

Under identical plain prompts in SmolLM2 BF16, the base model showed conditional AUC .884/.818, while the tuned model gave .584/.573. Only 51.9% of tuned plain folder outputs selected an allowed first token. Returning the tuned model to chat gave .843/.842 at BF16 versus .865/.863 at 6-bit on the matched subset. A base model can exhibit the association. The comparison does not isolate a causal effect of instruction tuning under valid response behavior. Model precision alone is an inadequate explanation of the chat result.

## 6 · Before changing a threshold, compare simpler decisions

On 100 balanced sentiment cells (five checkpoints, two domains, ten wordings), native accuracy averaged 71.84% and mean centering 76.44%. Balanced eight-label orientation correction gave 85.97%, slightly above logistic regression at 85.76%. Centering helped positive wordings on average and hurt inverse wordings. A two-question centered contrast gave 92.33%. As a retrospective cost check, using just the five positive forms and centering already gave 92.40%. No practical advantage over that choice is established for sentiment. The extra query is easier to justify when the target is consistency under both questions. Neither the pool of wordings nor these model choices represent random samples.

### Can an irrelevant question forecast harmful calibration?

For the target prompt let c be the signed change in a binary prediction when centering is applied. The actual expected gain is the mean of c times the true signed label. We forecast it on unlabeled calibration scores by substituting the sign of the centered English-question margin for that label. This is a strong, direction-specific assumption. The same scores would yield opposite gains under label complementation. English is a proxy whose validity rests on the population, prompt and class definition. We froze numerical forecasts before any evaluation forward. The test uses in-domain calibration margins for all models, including held-out families.

The English predictor had 5.81 points mean absolute error, versus 13.30 for zero, 12.11 for quarter of the crossing rate, 6.77 for a direct positive proxy, and 5.29 for the labeled 32-item estimate. Applying centering only for positive forecasts gained 8.59 points, versus 4.60 always, 0 never and 8.95 in hindsight. The rule skipped all 20 losses of at least five points, missed one material improvement and incurred three smaller losses. A direct question gained 8.65 points. Among the 20 new family-by-product conditions, English beat direct MAE by just 0.0625 points and improved on always by 0.1875 points. Only one material harm occurred there.

**The prespecified forecast rule passed, narrowly.** No uncertainty calculation treats 100 correlated conditions as independent. Numerical success is compatible with simple prompt polarity, label balance and the small set of models. A retrospective positive-wording-only action rule also avoided all 20 large losses but missed 14 large improvements. We see no defensible basis for preferring the English forecast over a competent direct question or for trusting it to prevent harm on an unknown domain. Calibration on the new domain was available. The protocol did not test a frozen zero-access domain transfer.

## 7 · Limits, provenance and decision

Case composition, short reviews, exact color names, paired answer choices, low precision, default tokenization and fixed wording constrain every estimate. Review ratings and words covary. The task manipulates file assignment, not latent sentiment in naturally written reviews. The mechanism may involve lexical associations, uncertainty, prompt conventions and other interactions. No internal intervention was performed. Full-vocabulary first-token behavior supplies no evidence about long generated explanations. No weights changed.

The balance of evidence warrants a **narrow empirical evaluation note and reproducibility repository** after human checks and rights review. The original hypothesis failed. The most useful result is a worked counterexample to the expectation that a successful threshold correction should reduce dependence on irrelevant content. A future independent test should use a task without direct lexical matching, human-validated content interventions and multiple naturally occurring group correlations. A forecasting-method paper would need stronger independent transfer and a credible advantage over the direct proxy.

The human owner supplied direction, oversight and compute and identifies GPT-6.3 Astra as the original AI investigator and Claude Opus 5.5 as the independent AI reviewer and challenge experimenter. Codex conducted this follow-up with separate AI novelty and methodology reviewers. This is AI-led research without human academic peer review. Reproducibility of the workflow is separate from the evidentiary value of the findings. See [all results](RESULTS.md), [protocol](PROTOCOL.md), [adversarial record](ADVERSARIAL_REVIEWS.md), [prior art](LITERATURE_REVIEW.md), [reproduction](../../docs/reproduction.md) and [release boundary](../../docs/rights.md).
