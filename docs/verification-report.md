# Final verification record · 12 December 2026

> These calculations used the full local evidence. The private GitHub edition withholds benchmark exports, including per-condition score files. [Current verification scope](reproduction.md) · [Current attribution](../CONTRIBUTIONS.md) · [License](../LICENSE)

## Disposition

The four-study sequence is complete. The failed final gate stands. Numerical checks support the narrower decision-level interpretation in the [technical note](technical-note.md). Two statements in review prose require explicit correction. This was a bounded release audit. There was one fresh synthetic prompt and no new scientific experiment.

## What the evidence can establish

| Evidence level | Work performed and outcome |
|---|---|
| Original observations | Frozen study outputs, decisions, protocols and critique records retained where rights allow. Distinguish the initial counting run from its redesigned confirmation, and the native discovery from the targeted follow-up. |
| Numerical verification this pass | Ran saved verifiers and recomputed results from archived predictions or scores. Rebuilt semantic tables privately, excluding raw examples from publication. Six lightweight release tests and synthetic reanalysis are separate from these private checks. |
| Same-pipeline repeatability | The earlier forecast rerun matched the eight tables, also compared here. The reviewer repeated native inference using the original code. This pass compared all 25 non-cost files with that repeat, byte for byte. This uses the same data and machine. |
| Independent implementation | Opus wrote separate unbatched scorers and analyses. The investigator wrote a separate review check. Libraries, weights and hardware were shared. Separate code does not establish independent data. |
| Fresh inference | Prior reviewer runs used new forwards on both known and new examples. This release pass ran only the [24-slot example](reproduction.md) in a clean copy with cached, verified Qwen and the original isolated runtime. Direct answer 3, detector 5, correct positions 3/7/11/18/24. Sandboxed MLX could not see Metal. The local GPU retry passed. |
| New data | Reviewer IMDB challenge and later V3 use fresh selections within a public corpus. V2 changes layout on the same texts. New selections do not rule out pretraining exposure. |
| Review | Two AI scientific reviews, internal AI critics, a release audit and an AI package check. No human academic peer review, external registration, provider attestation or independent laboratory replication. |

## Audit trail

**Counting.** The standard-library verifier passed seven dataset hashes, commitments, extraction source identity, labels, train/evaluation separation (11,520 distinct training lists), all per-stream accuracy rows and aggregate slot counts. Both phases' metrics and 10,000-draw paired case-bootstrap contrasts matched their archived CSVs exactly. The headline gap is 91.1333 minus 4.2333 = 86.90 points. Five fits share 600 source cases. Mean over fits within each case before resampling. The five positive pad contrasts and adverse rename result are in [the table](../experiments/study/replication/contrasts.csv). Initial fitting instability and rejected controls remain in the original results. No full re-extraction, optimization or timing rerun.

**Forecast.** The ten carried-over vectors equal the revised fits. Replay regenerated all six sets, checked disjoint lists, labels, masks, profiles, rank bounds, five forecast checks and eight tables. Both designs use 480 calibration, 480 short and 480 long source lists, with variants sharing long sources. The five primary checks passed. The product-of-means comparison did not favor the elaborate forecast. A paired 4,000-draw list bootstrap stratified by prevalence gave .842 [.729, .851] for the familiar profile. Perfect sets with fixed offset improved by .66042 [.62875, .69250]. The [residual effect](../experiments/forecast/exchange/contrasts.csv) was −.11083 [−.13667, −.08667], outside the claimed equivalence region. The [separate numerical audit](../experiments/forecast/results/precision.json) reports .84270 with library rotations. Historical repeat data were compared, without rerunning inference.

**Native.** Original private release checksums, both protocol and prediction locks, calibration files and test sets passed. Clean reconstruction matched the two generated manifest digests and input hashes. The initial 1,200 texts comprise 256 calibration, 816 public test and 128 authored cases. Follow-up has 288 calibration and 960 test cases. The original replay regenerated both analyses including 4,000-draw class-stratified intervals, clustering authored pairs. Top tokens, greedy samples, gains and average-rank AUC were checked. The original 1/4 primary result and both follow-up decisions were verified privately. Restricted transfer outcomes and pooled summaries are withheld. The unchanged prior offsets on SST-2 repaired 123 and broke 32 direct answers, repaired 73 and broke 104 inverse answers. These net changes give +91/320 and −31/320. The gain difference 122/320 has interval [29.69, 46.56] points conditional on the offsets. The first reviewer's bootstrap has a slightly different lower endpoint. [Native report](../experiments/native/report.html)

**First AI review.** The eight protocol digests passed, including recreated calibration/test selections. Recomputed the reviewer's rep, new-dev and new-final JSON files, equivalence summary and verdicts from private scores. Challenge summaries and verdicts matched byte for byte. Separate investigator code checked 56 prompt–dataset–checkpoint rows via ranks and exhaustive cuts and checked supervised fits with a different solver (mean accuracy tolerance .002). The 832 matched margins per quantized model differed by at most .03125 Smol and .09375 Qwen, with 100% top agreement in that comparison. Higher precision means BF16 source weights converted to FP32 by the reviewer. Literal all-Yes was fragile on new IMDB examples. [Review record](../reviews/independent_review/REPLICATION.md) · [Response](../experiments/valence/REVIEW_RESPONSE.md)

**Final study.** Verified the original release, phase and design locks, five saved calibration hashes and prediction hash. Rebuilt the three input files from cached sources and compared all **16 CSVs byte for byte** after fresh analysis of saved scores. The independent score audit agreed on rankings, native accuracy, decision gaps and gain. All 24 synthetic pairs matched word multisets. Primary anchor accuracy range 57.34–69.22% missed *both* 75% forced and 70% unrestricted floors. The secondary gap analysis failed the native-competence safeguard too.

For the SmolLM2 change of +18.75 points the 4,000-draw paired percentile interval was [10.94, 25.31]. Resample by text within domain and class, retaining the four linked decisions, independently redrawing calibration texts for the cutoff. The investigator's alternate implementation gave [10.93, 25.63]. Replaying the reviewer's separate code gave [10.94, 25.32]. These small endpoint differences are compatible with finite resampling. Intervals are descriptive for secondary claims. The label subsets are synchronized across conditions, not guaranteed nested across budgets. The insufficient-negative All Beauty pilot was discarded before scoring. The five checkpoints, 100 overlapping forecast cells and 20 held cells do not provide independent replications.

**Second AI review.** Verified the eight local digest entries with the preserved locked script. The documented revision derives domains from labels to handle movie-only data. V3 preparation reproduced the three locked input files. Recomputed the original folder and forecast summaries and regenerated V1, V2 and V3 JSON byte for byte from the reviewer's private scores. V1 gap change +19.38, V2 +61.25 and V3 +23.13 points. V3 uses 32 new calibration and 160 new test reviews. V1 and V2 each use the original 160 balanced test reviews for the main comparison. The forecast MAE advantage of 0.96 points overall fell to 0.0625 on the held panel. A direct proxy had higher utility. Bootstrap comparisons across dependent forecast cells should not be used to claim significance.

### Explicit corrections

1. The [first critique](../reviews/independent_review/REVIEW.md) incorrectly equated sub-.5 AUC with a maximum increasing-cut accuracy of .5 on balanced data. That ceiling requires true-positive rate ≤ false-positive rate at **every** cutoff. The [six-number counterexample](autonomous-research-case-study.md), [response](../experiments/valence/REVIEW_RESPONSE.md) and [reviewer's acknowledgment in section 3](../reviews/final_independent_review/FINAL_REVIEW.md) resolve this. The native report already cited Gundem et al. Eight labels were never uniformly sufficient.
2. The final AI review says **one** inverted pair on new data. Direct enumeration by [check_reviews.py](../scripts/check_reviews.py) found **two** in 320 × 320 pooled truth comparisons, with zero ties. The reported AUC **.99998046875 is correct**. V1 had no inversions or ties. V2 had 817 inversions and 24 ties, giving .991904296875. Retain the historical error so the correction can be inspected. V2 opposed accuracy 102/320 = 31.875%, rounded here to 31.88%.
3. Original wording about increased “sensitivity” is superseded. At a fixed layout the intervention changes only decisions. Both aggregate groups improved in the original SmolLM2 layout. One constituent cell deteriorated. Under V2 the entire opposed group deteriorated. A cross-model explanation from the shared score component is retrospective and unvalidated.

## Compute accounting

Run `python3 -B scripts/costs.py`. Study 1 multiplies length by count within extraction batches. Study 2 sums the four stage logs. Study 3 uses the eight model-stage counters including first-stage audit time. Study 4 sums the thirteen rows of costs.csv. These are logged initial input tokens. Timing scopes differ.

| Study | Prompt evaluations | Input tokens | Logged seconds | Max MLX bytes |
|---|---:|---:|---:|---:|
| Counting | 27,000 | 1,572,840 | 133.34 | 1,290,940,036 |
| Forecast | 5,280 | 841,440 | 82.31 | 1,164,597,752 |
| Native | 24,384 | 2,279,316 | 182.31 | 1,161,425,368 |
| Folder | 29,310 | 2,464,781 | 651.40 | 2,181,181,860 |
| Total / maximum | **85,974** | **7,158,377** | **1,049.36** | **2,181,181,860** |

The earlier rough 7.15 million figure rounds to **7.16 million** at two decimals. Counts cover original recorded stages including training-input extraction, calibration, development items in those batches, synthetic challenges, reused sources, controls and precision arms. Excluded are separate benchmarks, greedy continuation tokens, extra QA forwards, the rotation precision audit, repeats, reviewer inference, release smoke and AI-agent tokens. Reviewer score files separately contain 25,088 first-round and 7,168 final-round challenge records after avoiding duplicate split exports. Stage seconds exclude much of setup, fitting (29.46 s for the counting fits), analysis and review. Peak MLX allocation differs from process or machine memory. No estimate of total human or system effort follows.

## Integrity, bibliography and remaining uncertainty

Rechecked source file digests, quantization groups (64), checkpoint families and BF16 storage. Qwen 0.5B and 1.5B, LFM2 350M and Granite 3.3 2B use 4-bit MLX conversions. SmolLM2 360M Instruct uses 6-bit. Base and tuned Smol precision controls retain BF16 checkpoints. A logits cast alone does not imply FP32 weights. Standard chat and plain completion also differ in answer encoding.

The evidence manifest pins this edition. [Original hashes](original-hashes.json) identify the local sources of adapted historical files. Protocol texts were preserved. Local records put freezes before the corresponding test files. These dates can be modified locally. See [chronology](../CONTRIBUTIONS.md). Release commits record curation only.

Checked the technical note's central author/title and identifier pairs against primary proceedings, ACL Anthology and arXiv records, including the four classical additions and the previously disputed Gundem citation. See [inline references](technical-note.md). Historical review bibliographies remain source records. Peripheral quotations, every external URL and priority claims were not exhaustively reverified.

Release checks cover local HTML links, two Chrome widths, cached input preparation for both semantic studies and reviewer challenges, and the public calculation suite. Fresh downloads, all-install paths, end-to-end reviewer inference orchestration, GitHub-hosted CI, Pages deployment and other platforms remain untested. No original private package was edited. See [privacy audit](../SECURITY.md) and [release decisions](release.md).

## Independent release review

A separate AI reviewer examined the assembled package before final packaging, ran the six standard-library tests and cross-checked the joint gate, direction counts, V2 opposed accuracy, V3 pair arithmetic and held-out utility. It found an indirect transfer conclusion and an orphaned heading after redaction, an omitted forecast footnote, ambiguous independence and equivalence language, and historical documents that looked current. The release removes the indirect conclusion, marks the omission, restores the materiality and retrospective-baseline caveats, names the same-investigator confirmation, narrows the comparison and labels historical documents at entry. The local candidate checks were rerun after these changes. The GitHub edition then retained a narrower set of files and checks. This bounded review did not clear the rights or human-review gates.
