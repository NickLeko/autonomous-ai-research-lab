> **Historical AI review, 11 December 2026.** References to missing licenses, attribution gaps and private files describe the reviewed snapshot. [Current provenance](../../CONTRIBUTIONS.md) · [MIT scope and exclusions](../../docs/rights.md) · [Corrections](../../docs/verification-report.md)

# Claims audit: fourth investigation (`outputs/valence`), plus corrections to my previous audit

"Recomputed" means checked with my own code from the raw per-item scores. "Fresh" means my own unbatched
re-inference (REPLICATION.md §2–4).

## A. Corrections to my previous review (`outputs/independent_review`)

| Previous statement | Where | Status | Correction |
|---|---|---|---|
| The 50% hindsight ceiling "follows from AUC < .5 under increasing thresholds", so it is "near-tautological" | REVIEW F4, CLAIMS A5, NOVELTY §3, initial notes | **Wrong** | AUC < .5 does not bound the best increasing-threshold accuracy at 50%. Counterexample: labels P,P,N,N,N,P in score order give AUC 1/3, yet a cut above the fifth item gives 4/6. Mean-centring also gives 4/6 on scores 1,2,21 / 3,4,5 (verified). The ceiling requires TPR ≤ FPR at *every* cut, which is a separate empirical fact. Astra computed it separately and said so in the original report. The focal 50% ceiling is therefore a genuine (small) empirical finding. |
| "Astra's literature section … misses the closest precedent (Gundem et al.)" | REVIEW F3, CLAIMS D1 | **Wrong** | The native report's prior-art paragraph links arXiv 2505.23783 ("Work on boundary orientation"). Astra cited it but under-used it. |
| "Eight labelled examples remove/correct the harm" (framed generally in the proposed abstract) | REVIEW §11, FINAL_VERDICT | **Over-general** | This holds for SmolLM2 on IMDB. My own C7 table shows Qwen 4-bit at 55.5% (8 labels) against 61.3% from centring. Astra also notes SmolLM2 on SST-2 at 57.9%. |
| C5 "comparable leakage" criterion | PROTOCOL_challenge | **Weak (fair criticism)** | It compares AUC excesses that need not share a scale, and it becomes degenerate when the negative-question excess is negative. The English question has an almost constant true answer, and the weather question is not guaranteed sentiment-independent. The core observation stands: a high sentiment AUC under off-task questions. Its interpretation as one shared mechanism was too strong. |

**Effect on my previous conclusions.**
- Verdicts on numbers, implementation, reproducibility, the valence-leakage observation and the Qwen paraphrase
  reversal are **unchanged**.
- The "tautology" criticism (F4) **shrinks to two items**: the identical-input bound and the prevalence
  breakpoints, both of which Astra now also demotes.
- Two statements about Astra's literature handling and rigour were unfair. My earlier scores for statistical
  rigour (7) and literature handling should each have been about one point higher.

## B. Fourth investigation: claims

| # | Claim | Evidence | Verification | Alternatives and limitations | Verdict |
|---|---|---|---|---|---|
| B1 | SmolLM2 folder accuracy 57.34 → 79.53% after centring; aligned 65.31 → 96.88; opposed 49.38 → 62.19; gap 15.94 → 34.69; increase +18.75 [10.94, 25.31] | `tables/effects.csv`, `facts.csv`; `independent.py` | Recomputed exactly; bootstrap [10.94, 25.32]. Fresh: +19.38 [11.25, 25.62]. New IMDB texts: +23.13 [18.13, 30.00]. Marker before review: +61.25 [52.81, 70.62] | Observational sentiment. Trivial string-match task. The size depends strongly on layout. The pooled opposed group improved, but one opposed cell (Yes-correct, negative reviews) fell 97.5 → 57.5%. In the alternative layout the opposed group fell overall | **Verified and replicated (SmolLM2)** |
| B2 | "An accuracy repair widens sensitivity to an irrelevant correlation" (verdict / README framing) | B1 | Decision-level disparity widens. The scores are unchanged by a threshold shift, so the score's dependence on sentiment, and any causal sensitivity to it, is unchanged | The widening follows mechanically when native decisions are saturated (91% Yes) and the shared sentiment component is large relative to the truth component. Across models, the change tracks the "shared across facts" variance share: Smol 57% (+18.8); Qwen 28% (−2.5); LFM 29% (−6.3); Granite 10% (−6.6); Q1.5 3% (−2.5) | **Partially supported.** True for decision-level disparity. "Sensitivity" is ambiguous and should say *decision disparity* |
| B3 | Granite's gap shrank | effects.csv | Recomputed: −6.56 [−12.19, −1.25] | Consistent with the mechanism in B2 | **Verified** |
| B4 | Qwen 1.5B: 8/640 Yes, 51.25%; every true score exceeds every false score (by 1.5625); separate centring gives 100% | crosscheck.txt | Recomputed exactly. Fresh, same texts: separation +1.52, 100% | New texts: AUC .99998 (one inverted pair), 99.53%. Marker before review: AUC .992, 96.6%, strict separation fails. The answer is printed in the prompt one line above the question, so this is a copy/match task | **Verified on the original texts; strict perfection does not generalize.** Near-perfect discrimination with a large No intercept does replicate |
| B5 | Zero of four anchors passed the primary conjunction | primary.csv | Recomputed. Every anchor passes the sentiment-AUC parts and fails the forced-accuracy ≥ .75 component (.57–.69) | The competence requirement is a justified safeguard. Without it, sentiment correlation in a broken prompt could be the model's default output | **Verified.** Honestly reported in RESULTS and FINAL_VERDICT. The README and title foreground the secondary finding |
| B6 | Large sentiment AUC within both truth strata (e.g. Smol .893 / .883) | primary.csv | Recomputed | Observational sentiment. Lexicon scores alone reach 80–88% | **Verified** |
| B7 | Answer-order and A/B-code checks: perfect complementary contrast breaks under No-first; models fail both arbitrary code mappings | strict.csv, same_panel.csv | Archive only (`verify.py` pass) | A failed mapping leaves token-level explanations open, as Astra notes | **Verified from archive (not re-inferred)** |
| B8 | Negation is not universally failed (Qwen 1.5B raw AUC ≤ .015 on negative forms) | polarities.csv | Archive only | Consistent with my earlier finding that negation handling is wording- and model-specific | **Verified from archive** |
| B9 | Matched authored dyads: common-score ordering 83–100%, ruling out pure word-count explanations | matched.csv | Archive only. 24 items, eight clusters, labels written by the AI author | Rules out unigram bag only. Order and recency are uncontrolled. Tiny n | **Partially supported (weak evidence)** |
| B10 | The English-proxy forecast passed its locked criterion | policies.csv, predictions.csv | Recomputed: MAE 5.81 vs 6.77 (direct), 13.30 (zero). Utility 8.59 vs 8.65 (direct). Held-out MAE 3.25 vs 3.31 | 100 cells share 160 texts. The advantage over the direct question is about 1 point (CI touches 0). The direct question has higher utility. Only 1 major harm on the held-out panel | **Verified as passed, but practically negligible.** Astra says "weak evidence", which is accurate |
| B11 | Eight-label orientation gives 85.97% vs 76.44% for centring across 100 sentiment cells | sentiment.csv, labels.csv | Not recomputed (archive and `verify.py` only) | Harm frequency at k=8 is still 9.8–12.3%. Astra correctly refuses to call eight labels universally sufficient | **Verified from archive** |
| B12 | 29,310 prompts; 2.46 M tokens; 5 + 3 configurations | costs.csv | Line counts of the raw files are consistent (smol/qwen/lfm/granite/q15 cal+test plus 3 short panels). Not independently summed | — | **Plausible, not independently verified.** The 85,974-prompt / 7.15 M-token project total is **not verified** |
| B13 | Authorship: "Codex conducted this investigation" | RIGHTS.md, README, FINAL_VERDICT | The owner's brief attributes it to GPT-6.3 Astra | Provenance inconsistency | **Must be resolved before release** |
| B14 | No individual review texts, labels or per-item scores are in the package | RIGHTS.md, zip listing | Zip listing confirmed (50 files, aggregates only). No personal paths or credentials found | Row-level reproducibility then depends on private files | **Verified** |
