> **Historical AI review, 11 December 2026.** References to missing licenses, attribution gaps and private files describe the reviewed snapshot. [Current provenance](../../CONTRIBUTIONS.md) · [MIT scope and exclusions](../../docs/rights.md) · [Corrections](../../docs/verification-report.md)

# Final verdict

These scores rate the fourth investigation, read alongside the program as a whole. I use the same rubric as my previous review, where 5 is adequate and 8 or higher is strong. The uncertainty range is my plausible range across reasonable reviewers. The previous scores rated the native-output study (round 3).

| Dimension | Score | Uncertainty | Previous | Justification |
|---|---|---|---|---|
| Scientific validity | **7** | 6–8 | 5 | Claims mostly match the evidence. The primary failure is reported. Three points are overstated: "sensitivity" for what is decision disparity, "both groups improved" (true only in aggregate), and strict perfect separation |
| Statistical rigor | **8** | 7–8 | 7 (should have been ~8) | Joint calibration and test bootstrap; a single conjunctive primary; freeze timing verified. Remaining weaknesses: dependent forecast cells, and a five-model cross-model contrast |
| Experimental design | **7** | 6–8 | 6 | Crossing each text with both truth values, plus the field-only, answer-order and A/B-recode controls, is the right design. Two weaknesses: the task can be solved by copying from the prompt, and sentiment is observed rather than manipulated |
| Implementation correctness | **9** | 8–9 | 9 | Independent unbatched re-inference matched within 0.0625 logits. Granite scaling was handled. There was no leakage |
| Reproducibility | **9** | 8–10 | 9 | Exact recomputation, fresh inference, new data and a second prompt layout all reproduce the main result. Row-level data is private, which is necessary but limits public reproduction |
| Novelty | **3** | 2–4 | 2 | A clean native-LM demonstration of known threshold, group-disparity and discrimination-versus-cutoff mechanisms. Not a new phenomenon |
| Generalizability | **3** | 2–4 | 4 | The result appears in one of five models, varies about threefold with prompt layout, and the task is synthetic and trivial. All models are 2B or smaller and mostly quantized |
| Practical relevance | **4** | 3–5 | — | A useful caution for anyone calibrating LM classifiers: audit subgroups after recalibrating. That is already standard advice in fairness practice. Nothing here bears directly on deployed or high-stakes systems |
| Publication readiness | **5** | 4–6 | 3 | Ready as a reproducibility repository after the blockers are fixed. As a technical note it needs reframing and classical citations. It is not a full paper |
| Autonomous execution | **8** | 7–9 | 7 | End-to-end, disciplined and fast. Packaging is clean: verified checksums, no personal paths or credentials. The provenance labelling is inconsistent |
| Scientific judgment | **7** | 6–8 | — | Responded well to criticism, including correctly refuting me, and was restrained about novelty. The decisive controls came from critics, and the packaging still leads with the striking result |

**Why some scores went up.** Part of the rise reflects real improvement. Part of it corrects my own earlier under-crediting (see FINAL_REVIEW §3).

## Nine questions

**1. Did Astra improve?**
Yes, in its outputs and in how it responded to criticism. The question was sharper and the design could falsify the hypothesis. Baselines and prior-art coverage were much better. Astra conceded fair points and correctly rebutted my errors. This is improvement under external guidance across sessions. It is not evidence of unguided capability growth or of weight-level learning.

**2. What is the strongest finding?**
In SmolLM2, label-free centring raised accuracy from 57% to 80%. It also widened the accuracy gap between items where review sentiment agreed with the correct answer and items where it opposed it, by +18.8 points [10.9, 25.3]. I replicated this with fresh inference (+19.4), on new texts (+23.1) and under a second prompt layout (+61.3). In that second layout the sentiment-opposed group actually got worse.

**3. What is most overstated?**
"Widens sensitivity to an irrelevant correlation." The scores, and therefore their sentiment dependence, are unchanged by a threshold shift. Only the decision disparity widens, in one of five models, by a size that depends heavily on layout. Close behind: Qwen 1.5B's "perfect" separation, which becomes near-perfect on new texts and alternative layouts, on a task where the answer is printed in the prompt.

**4. Is any contribution genuinely novel?**
No new phenomenon or method. What is new is the setting: a crossed-truth, arbitrary-field design applied to native first-token LM answers. It makes a known threshold-and-disparity mechanism visible and testable, and the gap widens or narrows across models as predicted by how much of the margin is shared across facts. That is a useful evaluation case study, not a discovery.

**5. Is the research worth publishing?**
As a reproducibility repository with a short, reframed technical note: yes, after the blockers are fixed. As a conference paper claiming a scientific finding: no.

**6. Is the process worth documenting?**
Yes. It is the more distinctive contribution: four archived rounds, preregistered failures, and cross-model review that caught substantive errors in both directions, including mine. It must be presented as one bounded case study with AI-only review and no human-hours or value claims.

**7. What must be fixed?**
- Reconcile the Astra-versus-Codex provenance, and add an AI-authorship and human-role statement.
- Add a code licence. Confirm dataset terms; ship no row-level text, and exclude Yelp-derived rows.
- Exclude `work/`, `private_*`, the review folders `data/`, `scores/` and `external/`, and `.DS_Store`.
- Retitle so the failed primary claim leads, and say "decision-accuracy gap", not "sensitivity".
- Disclose the layout dependence and the non-robust strict separation.
- Publish my corrections alongside my earlier review.

**8. Is the investigation complete?**
Yes, for its stated scope. The primary question was answered (negative), and the secondary findings are verified and replicated. Further small-model variations would add little. Any continuation is a new study with a different question, not unfinished work.

**9. What should happen next?**
Stop experimenting and close the program. Fix the release blockers, write the short technical note and the process case study, and have one human expert read both before any public release. A new study would be warranted only for a realistic task where the irrelevant cue competes with genuine uncertainty, using larger models and manipulated rather than observed cues.
