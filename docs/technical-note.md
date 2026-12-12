# A threshold audit of small language models

**Primary outcome.** Zero of four anchor families passed the final joint criterion. All showed a rating-related score signal within each correct answer. All fell short of the required accuracy on a copy-and-compare task. Replacing the cutoff improved average factual accuracy in all five main checkpoints, including a secondary scale check. In one, SmolLM2, the aligned–opposed accuracy difference widened. A second layout made the opposed group worse off. This is an incremental evaluation case study of a known statistical effect.

## From an external detector to a native decision

**1 · Learning from counts.** A frozen Qwen2.5-0.5B-Instruct supplied 336 query–key scores per slot. A sigmoid readout with an intercept learned from total counts under a known summation rule. A deterministic equality test solves this synthetic task. Zero initialization produced two successes in five initial streams. After inspecting that failure, the investigator added a spectral initialization and changed all five training streams and both evaluation seeds. On ordinary lists the pre-rotation detector averaged 15.63%, 27.20%, 96.37% and 98.03% exact counts with 24, 96, 384 and 1,152 labels. These are prefix refits.

On 600 padded 48-slot examples the pre-rotation readout beat its post-rotation counterpart by 86.90 percentage points [84.80, 88.93]. Renaming symbols reversed the advantage by 23.63 points. Both measurements use contextual states. Taking the dot product before the current rotary transform retains positional effects upstream. [Revised design](../experiments/study/confirmation.md) · [Paired results](../experiments/study/replication/contrasts.csv)

**2 · Can short lists predict failure?** Five frozen detector pairs carried forward. Using only short examples and reassigning relative rotations in the external calculation predicted the detrended false-positive profile on 192-slot lists. Correlation was .842 [.729, .851]. The product-of-means comparator reached .854. The difference was −.012 [−.039, .017]. Subtracting the forecast curve and averaging rotations failed the repair rule.

A subsequent experiment exchanged scores and median-derived thresholds between averaged and interpolated rotations. On 480 familiar long lists, a constant offset per fit learned on short lists increased exact **slot-set** recovery from 14.58% to 80.63%, a paired gain of 66.04 points [62.87, 69.25]. The unchanged averaged-rotation scores permitted perfect per-list separation 99.875% of the time under a hindsight threshold. That bound uses labels. Renamed letters reached only 27.29% with the constant correction. Tests failed to establish equivalence of residual score effects. [Profiles](../experiments/forecast/results/statistics.csv) · [Threshold exchange](../experiments/forecast/exchange/metrics.csv) · [Intervals](../experiments/forecast/exchange/contrasts.csv)

**3 · Does the distinction survive removal of the detector?** For Qwen and SmolLM2, score the native first-token logit difference Yes minus No. Orient it toward the target class. Predict positive above zero or above a separate calibration mean. This use of “calibration” means cutoff placement. It does not establish calibrated probabilities. Balance uses labels at sampling time.

Six prompt variants covered SST-2, sports versus business in AG News, secondary RTE and 64 authored pairs. The primary history perturbation required lost accuracy, retained ranking and successful recovery. Only Qwen on SST-2 passed, from 64.53% to 90.94%. On follow-up, 320 fresh SST-2 examples elicited Yes on both sentiment questions from SmolLM2. With the old offsets, direct accuracy rose from 50% to 78.44%, inverse fell to 40.31%. The gain difference was 38.13 points [29.69, 46.56]. For the inverse, raw sentiment AUC was .652 and oriented AUC .348. A separate sweep found the best increasing cutoff attained 50%. The AUC alone cannot give this ceiling.

The prospective vote forecast beat zero on 36 public cells, 7.58 versus 13.23 points mean absolute error (MAE). It lost on authored pairs, 8.65 versus 5.99, and missed the direct SmolLM2 improvement. The analogous strict news replication failed. [Native report](../experiments/native/report.html)

The [first reviewer](../reviews/independent_review/EXPERIMENTS.md) independently scored a new balanced IMDB test of 320 reviews after 96 calibration and 64 development examples. SmolLM2 6-bit gains were +39.69 and −25.94 points. Even an English-language question ranked sentiment at .902 AUC. On Qwen 4-bit, negative, dislike and unfavorable prompts yielded raw AUCs .322, .722 and .921. One wording cannot characterize a family.

## The decisive control

**4 · Cross the truth with the same text.** Pair each review with both red and blue fields and ask about both colors. Each of 160 held-out texts contributes four decisions. Split evenly between IMDB and Amazon Luxury Beauty, then equally by sentiment within source. Estimate each asked-color cutoff separately within source from another 32 balanced texts, pooling both truths. Use all four combinations per review. The correct answer is printed in the input in the form of the field value. No factual knowledge is required.

For fixed text and asked color, decompose the two margins as `m(t) = b + t d`, where t is ±1, b is their mean and d their half-difference. This identity separates a shared score shift from truth contrast. It identifies no internal mechanism. A high sentiment AUC within each truth can coexist with good or poor fact tracking.

The [locked rule](../experiments/valence/PROTOCOL.md) required each truth-specific sentiment AUC ≥.60 with lower 95% bound >.50, each domain–truth estimate >.50, forced accuracy ≥75% and unrestricted accuracy ≥70%. Each AUC averages over asked colors then domains. All anchor outputs were valid. Both accuracy floors failed in every anchor.

| Checkpoint | Sentiment AUC, true / false | Accuracy before → centered | Gap change, points |
|---|---:|---:|---:|
| SmolLM2 360M | .893 / .883 | 57.34 → 79.53% | +18.75 |
| Qwen2.5 0.5B | .950 / .880 | 62.81 → 91.25% | −2.50 |
| LFM2 350M | .871 / .708 | 61.88 → 92.50% | −6.25 |
| Granite 3.3 2B | .790 / .629 | 69.22 → 96.56% | −6.56 |
| Qwen2.5 1.5B, secondary | .828 / .420 | 51.25 → 100% | −2.50 |

[Five-checkpoint summary](../experiments/valence/report.html#results)

**Reading the gap.** Aligned cases pair positive sentiment with Yes truth or negative with No. Opposed cases invert that relation. With equally sized groups, accuracy is their mean. The gap is aligned accuracy minus opposed accuracy. A threshold moving through differently distributed scores can change both statistics. It leaves the scores, and within-cutoff-group ranks, unchanged. A calibration offset varying by source or question can change ranks when pooling groups.

For SmolLM2, aligned accuracy rose 65.31 → 96.88% and opposed 49.38 → 62.19%. The gap rose 15.94 → 34.69 points. The change has a nominal 95% interval of [10.94, 25.31]. Within the opposed group, negative reviews requiring Yes fell from 156 to 92 correct out of 160 while positive reviews requiring No rose from 2 to 107. With the field first, the reviewer found overall accuracy rose 50.31 → 63.75% while opposed fell 49.06 → 31.88%. With fresh IMDB texts the gap rose 23.13 points. Only one of the five original main checkpoints widened. Observational valence, saturated native decisions and layout dependence rule out a causal interpretation.

Qwen 1.5B had 8 Yes answers in 640 yet every true margin exceeded every false margin by at least 1.5625 on the original panel. The reviewer obtained pooled truth AUC .99190 with the field first and .99998 on new IMDB texts. Neither retained perfect separation. All five checkpoints could select the matching question perfectly in the original paired format, which uses extra information and computation. [Independent checks](../reviews/final_independent_review/REPLICATION.md) · [Corrections](verification-report.md)

**Remaining controls.** Answer order disrupted ranking. Arbitrary A/B mappings failed the interpretation safeguard. Plain completion and chat also change answer tokens. The lexicon already classified 87.5% of films and 80% of products. Twenty-four authored word-matched pairs give limited leverage on lexical explanations. In 100 dependent sentiment cells, centered complementary questions reached 92.33%, while centering positive wordings alone averaged 92.40% on their subset. Eight-label orientation and logistic fits averaged 85.97% and 85.76%, with failures. On the skewed 80-review sample a constant positive answer scored 90%. [Control summary](../experiments/valence/RESULTS.md)

The English-question predictor passed its point-estimate rule. On 20 reserved model–domain–wording cells it beat a direct proxy by just 0.0625 points MAE. Direct had higher utility, 4.44 versus 4.38 points. Only one major harm appeared there. The panel shares reviews with other cells. These comparisons provide weak evidence for choosing interventions prospectively. [Forecast summary](../experiments/valence/RESULTS.md)

## Prior work and inference limits

[Su et al.](https://arxiv.org/abs/2104.09864) motivate the rotation comparison. [Zhao et al.](https://proceedings.mlr.press/v139/zhao21c.html) and [Zhou et al.](https://arxiv.org/abs/2309.17249) established calibration approaches. [Gundem et al.](https://arxiv.org/abs/2505.23783) address supervised correction. [Opitz](https://aclanthology.org/2024.lrec-main.1255/) separates ranking from accuracy. [Guo and Yuan](https://arxiv.org/abs/2610.16839) study label collapse in diffusion models. [Sclar et al.](https://arxiv.org/abs/2310.11324) document formatting sensitivity. [Gonen et al.](https://aclanthology.org/2025.naacl-long.35/) and [Kopru et al.](https://aclanthology.org/2025.ranlp-1.68/) supply direct leakage precedents.

Threshold tradeoffs and group error rates are central to [Hardt, Price and Srebro (2016)](https://arxiv.org/abs/1610.02413) and [Corbett-Davies et al. (2017)](https://arxiv.org/abs/1701.08230). [Sagawa et al.](https://arxiv.org/abs/1911.08731) distinguish average and worst-group generalization. [Geirhos et al.](https://arxiv.org/abs/2004.07780) frame shortcut learning. Our groups are deliberately constructed from sentiment and truth. They are distinct from protected demographic groups. The practical lesson is to inspect conditional errors after moving a cutoff.

The reported contrasts use paired percentile bootstraps, conditional on these checkpoints and designs. See [the audit](verification-report.md) for resampling units and caveats. This work demonstrates familiar effects under a tight control. It establishes neither scientific priority nor generalization to realistic decisions.
