> **Historical AI document · 11 December 2026.** Read [the corrected interpretation](../../docs/technical-note.md) and [release audit](../../docs/verification-report.md). Zero of four anchors passed. The decision gap widened in one of five main checkpoints, with unchanged scores. Strict separation failed on new data. The original workspace commands and manifests are superseded by the [current reproduction guide](../../docs/reproduction.md) and [rights assessment](../../docs/rights.md).

# Evidence ledger

The following references to result tables describe the private run. Only resource counters are bundled. Rates are fractions in CSVs. Percentages and percentage points are distinguished below. The technical note describes the scientific interpretation. The [locked plan](PROTOCOL.md) controls which results count as primary.

## 1. Primary failure and decision sensitivity

Across four fixed anchors, the empirical off-task sentiment AUC criterion passed four times. Native competence passed zero times. The intersection failed. All first-token outputs on the default folder questions were valid Yes or No, so ignoring invalid responses cannot explain that result. The observed fraction of all four related decisions correct per text was just 7.50%, 20.63%, 20.63%, 31.88% and 1.88% in table order. This is stricter than individual accuracy.

| Checkpoint | Yes / 640 | AUC if Yes correct | AUC if No correct | Native | Centered | Contrast | Gap before → after centering |
|---|---:|---:|---:|---:|---:|---:|---:|
| SmolLM2 360M | 585 | .893 | .883 | 57.34% | 79.53% | 100% | 15.94 → 34.69 |
| Qwen 0.5B | 558 | .950 | .880 | 62.81% | 91.25% | 100% | 18.75 → 16.25 |
| LFM2 350M | 76 | .871 | .708 | 61.88% | 92.50% | 100% | 15.63 → 9.38 |
| Granite 2B | 123 | .790 | .629 | 69.22% | 96.56% | 100% | 12.19 → 5.63 |
| Qwen 1.5B · secondary | 8 | .828 | .420 | 51.25% | 100% | 100% | 2.50 → 0.00 |

The four anchor gaps were material in size. None satisfied the joint native competence requirement. Responses favored No for LFM2 and Granite while sentiment raised the relative Yes score. An overall Yes majority is unnecessary. In larger Qwen the Yes answer was generally disfavored even when correct. Even at 51.25% accuracy the raw scores for all true propositions exceeded all false scores. The lowest true margin exceeded the highest false by 1.5625. This is stronger evidence for a threshold error than raw review sentiment AUC.

Primary intervals use matched resampling across prompts. Decision comparisons include joint calibration and test resampling for centering. Question-level results give accuracy, aligned and opposed accuracy, unrestricted top-token and mass audits, AUC of factual truth and sentiment, and both-facts and all-four success. f0/f1 ask blue/red with Yes first. o0/o1 reverse answer order. c0/c1 ask blue with opposing A/B mappings. gap is aligned minus opposed forced accuracy. top_gap uses raw winners, counting invalid as wrong. Per-question intervals are conditional on models and templates. Blank means unavailable. Short-panel rows in primary.csv have pass_gate set false by design and are excluded from the primary denominator.

### Same score, different interpretations

For fixed query and domain the mean shares in variance.csv separate the common review term, average truth effect and interaction. These are ordinary arithmetic decompositions of native margins, not semantic measurements. In the table below the first three shares sum to 100% up to rounding. The final columns are AUCs of the per-review average score b and half-difference d, respectively, against positive review labels.

| Model | Shared across facts | Average truth | Interaction | b AUC | d AUC |
|---|---:|---:|---:|---:|---:|
| Smol | 57.29% | 41.04% | 1.67% | .892 | .558 |
| Qwen 0.5B | 27.69% | 67.61% | 4.69% | .941 | .822 |
| LFM2 | 28.90% | 65.63% | 5.47% | .825 | .753 |
| Granite | 9.74% | 81.83% | 8.44% | .795 | .768 |
| Qwen 1.5B | 3.34% | 93.77% | 2.89% | .726 | .829 |

An exploratory correlation after removing within-class means of b and English margins averaged .579, .748, .579, .117 and .023 respectively across question and domain. The same raw association with sentiment can coexist with little residual correspondence. Wording dependence is inconsistent with treating b as a universal latent signal. See residual.csv.

## 2. Attacks on the interpretation

- **Answer order.** On the same half-panel strict complementary ordering in the standard format is 100% in each checkpoint. No-first gives 86.25%, 99.38%, 85.63%, 93.13% and 100%. A tie fails the strict test. The decision comparisons in effects.csv and the contrast fields in facts.csv use the prespecified strict-positive threshold where a tie predicts No. Strict order by domain is a descriptive check after observing high contrasts. Comparisons of two decisions induced by one score difference are redundant.
- **Arbitrary codes.** Mean forced accuracies under the two mappings are 45.63/50.00%, 50/50%, 50/50%, 80.00/73.75% and 57.50/51.88%. All models failed the two-map, two-domain competence rule. Granite movie is a descriptive local exception. Matched panel includes the raw A-minus-B and decoded common-score AUCs. Field-only checks show whether each mapping worked even on an empty review. The two mapping instructions change the order of the answer meanings, so no isolated causal assertion about token identity is justified.
- **Negation.** The movie negative question gives Qwen 0.5B raw AUC .353. Dislike gives .826, unfavorable .884, and explicitly asking whether it is true that the review is not positive .072. The corresponding product numbers are .666, .800, .966 and .105. The unfavorable product prompt falls from 48.75% to 12.50% when centered. Qwen 1.5B gives raw AUC ≤.015 for these four negative forms in both domains. There is no universal failure to process negation. Answer-order polarity checks show that the fraction correct on both first-wording polarities for Qwen 1.5B falls from 82.5% to 17.5% with reversed answer order, while negative AUC remains near .01.
- **Base and precision.** On the same 80 reviews, Smol plain BF16 base, plain BF16 tuned, chat BF16 tuned and chat 6-bit tuned have raw English AUC .926, .574, .882 and .890. Conditional folder AUCs are .884/.818, .584/.573, .843/.842 and .865/.863. The tuned model in plain completion format often emits other tokens. Poor adherence blocks a clean estimate of tuning. Evidence for the usual chat effect survives higher precision. Opus's separate FP32-compute audit is covered in [the response](REVIEW_RESPONSE.md).
- **Lexical shortcuts.** The fixed signed lexicon already scores 87.5% on movies and 80.0% on products with ties called negative. Length-only AUCs are .482 and .575. Shuffling whitespace-separated words changes the matched half-panel English AUC from .890 to .583, .939 to .833, .913 to .841, .934 to .652, and .638 to .513. The shuffle changes syntax, fluency and sometimes tokenization. Both lexical content and sequence information are plausible. Lexical checks.
- **Attribution and reversal.** In matched.csv, s0 and s1 are the positive and negative questions, s10 is English and common averages the four folder margins. The ordering statistic is always relative to positivity, so correct negative tracking points toward zero. Across 24 pairs the common statistic was 100%, 83.3%, 85.4%, 95.8% and 87.5%. Word count ties score 50%. The unit of resampling was the adjective dyad (eight clusters). All 24 matched bags were verified. A fully tied or perfect sample gives a degenerate bootstrap interval. These investigator-written contrasts rule out a pure word-count explanation on these items. Their author labels are neither independent human ratings nor a full test of sarcasm.

## 3. Sentiment decision baselines

Means over 100 equally weighted balanced cells. These cells share 160 evaluation reviews. Complementary contrasts reuse the same pair twice. The separate natural product sample is excluded. Off-task English and weather are evaluated against sentiment in diagnostic rows only. All wording scores follow the index in [design.py](design.py).

| Single-question rule, unless indicated | Accuracy |
|---|---:|
| Native constrained | 71.84% |
| N/A contextual | 67.74% |
| Empty review reference | 74.82% |
| Fixed mean of two unrelated calibration prompts | 73.55% |
| Balanced calibration mean | 76.44% |
| Centered same-review English subtraction, two passes | 83.16% |
| Eight-label logistic | 85.76% |
| Eight-label centered class orientation | 85.97% |
| Complementary difference, two passes | 85.95% |
| Centered complementary difference, two passes | 92.33% |

Across positive vs negative wordings, centering changed 79.40% → 92.40% and 64.28% → 60.48%. A retrospective shortcut that always uses the first positive wording and centers reaches 93.38%. This switches the question, so it is only applicable when objective sentiment classification can replace strict instruction adherence. The unstratified product sample was 90% positive, so a constant positive label scores 90%. For available sentiment prompts s0, s1 and s5, native → centered averaged 35.42 → 44.17%, 38.33 → 46.25%, 65.83 → 58.75%, 96.25 → 95.00% and 93.33 → 92.92%. It is an empirical sample of eligible unique short product reviews. It cannot establish population prevalence. It is also a different set of texts from the balanced test.

| Labels | Logistic accuracy | Orientation accuracy | Logistic worse than native | Orientation worse than native |
|---:|---:|---:|---:|---:|
| 2 | 82.56% | 82.58% | 18.00% | 18.06% |
| 4 | 84.62% | 84.92% | 14.79% | 13.34% |
| 8 | 85.76% | 85.97% | 12.34% | 9.79% |
| 16 | 86.53% | 86.59% | 8.90% | 7.49% |
| 32 | 86.86% | 86.81% | 6.00% | 7.00% |

Each smaller budget uses 200 draws per condition from a fixed 32-item pool, summaries in labels.csv. Fractions worse count any reduction. At 32 there is one draw. The k=8 logistic lower decile averaged 81.81% across cells. This is an average of within-cell quantiles, not an uncertainty interval on the mean. A balanced two-label budget presumes one example of each class is available. Finding them may require labeling more examples. The sign rule is competitive with logistic here. Nothing suggests eight labels always suffice.

## 4. Forecasts before the intervention

The English sign vote predicts whether individual threshold crossings help. A positive prediction triggers centering. Policies give every result, including quarter and full crossing-rate baselines, zero and oracle. Frozen forecasts (local only) require calibration scores from the target family and domain. The held-out panel is 20 product cells within LFM2 and Granite. No validation labels from those domains were used to design the rule. The fitted offsets and voting scores do use a balanced target-domain calibration sample. This is a new-domain test of a fixed procedure, without zero-shot guarantees.

| Policy | MAE overall, points | Utility overall, points | MAE held, points | Utility held, points |
|---|---:|---:|---:|---:|
| Never center | 13.30 | 0 | 5.44 | 0 |
| Always center | — | 4.60 | — | 4.19 |
| Quarter of crossing rate | 12.11 | 4.59 | 3.66 | 4.19 |
| Full crossing rate | 21.32 | 4.59 | 10.00 | 4.19 |
| English | 5.81 | 8.59 | 3.25 | 4.38 |
| Positive question | 6.77 | 8.65 | 3.31 | 4.44 |
| Positive minus English | 6.63 | 8.61 | 4.63 | 4.25 |
| 2 labeled | 16.16 | 5.53 | 10.93 | 2.44 |
| 4 labeled | 11.61 | 6.90 | 8.12 | 3.42 |
| 8 labeled | 8.59 | 7.84 | 6.28 | 3.82 |
| 16 labeled | 6.45 | 8.43 | 4.59 | 4.30 |
| 32 labeled | 5.29 | 8.61 | 3.44 | 4.38 |
| Hindsight | 0 | 8.95 | 0 | 4.81 |

The locked English rule passed on point estimates. It triggered 54 actions, avoiding all 20 major harms while missing one of 37 major gains. Smaller losses occurred on LFM2 product favorable and unfavorable, and Qwen 1.5B movie unfavorable. The 20 major harms occurred 10/7/3/0/0 times by model. Only one was in the 20-cell held-out panel. A positive question alone had marginally higher realized utility on both panels. A retrospective polarity-only policy gained 6.50 points overall and 1.38 held. It too skipped every large harm. The nontrivial question concerns magnitude of missed opportunity. Evidence for an incremental advantage over strong proxies is weak.

## 5. Audit record

All 29,310 prompt evaluations completed, counting prompt records and excluding technical checks. 2,464,781 prompt tokens, 651.4 seconds of summed scoring stages, peak MLX allocation 2.181 GB. The initial free disk estimate was 553 GiB, later 549 GiB. New inputs and weights occupied roughly 3 GB. The 39 unbatched checks gave maximum difference .25 logits. These are spot checks. Small margins may move on other backends. Detailed costs.

[Independent audit](independent.py) checks raw counterfactual ordering and recomputes uncertainty from direct draws with seed 17191. Its interval for the Smol gap increase was [10.93, 25.63] points versus [10.94, 25.31] from multinomial weights. Output (local only). [Standard-library checks](verify.py) independently recompute rank AUC, winner IDs, signed changes, alignment and forecast statistics from the available private data. No exact text matches were found against the reviewer IMDB challenge or the previous semantic samples. Pretraining exposure, shared products beyond recorded IDs and semantic near duplicates remain possible.

**Execution notes.** No model or stimulus was replaced after lock. Interim checks examined completed models to validate analysis and spot gross errors. A partial table without held-out checkpoints had an empty-scope warning. Final tables use all models. Descriptive variance shares, raw extrema, strict comparisons, residual correlation, and a simple polarity-only policy are secondary or retrospective. The primary and label-free forecast rules stayed fixed. The plan's “nested subsets” wording was imprecise. The same pool and seed were reused at different k, without guaranteeing strict nesting. Each budget is paired across methods. This affects comparisons across budgets, not the primary endpoint. The model scores are unchanged. A report parser initially treated policy names as numbers and was corrected. No reruns selected for accuracy.
