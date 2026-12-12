> **Historical AI review, 11 December 2026.** References to missing licenses, attribution gaps and private files describe the reviewed snapshot. [Current provenance](../../CONTRIBUTIONS.md) · [MIT scope and exclusions](../../docs/rights.md) · [Corrections](../../docs/verification-report.md)

# Assessment of the four-investigation autonomous research workflow

This is **one bounded case study**. It is not a controlled comparison with human researchers, and it supports no claims about human-equivalent hours, economic value or general scientific capability. My evidence is the artifacts on disk plus the owner's two review briefs. I cannot observe interactions between the owner and Astra that left no files.

## 1. What actually happened

| Round | Investigator | Question | Outcome |
|---|---|---|---|
| 1. Counting | Astra | Can a tiny external readout on frozen Qwen attention scores count, and does reading before or after RoPE matter for length generalisation? | Pre-rotation readout transfers (91% vs 4%). First fits were unstable, so a fresh replication used a new initialisation |
| 2. Forecast / threshold exchange | Astra | Can short contexts forecast long-list errors? Is the long-list loss a ranking problem or a threshold problem? | Prospective gates passed. A fixed threshold shift recovered much of the loss |
| 3. Native outputs | Astra | Do threshold displacements appear in native LM answers? | The primary claim failed (1 of 4). A SmolLM2 polarity contrast was found and then replicated in a locked follow-up |
| Review 1 | Claude Opus (me) | Audit | Numbers and implementation confirmed. Found the missing off-task control, the wording dependence of the Qwen result and the absent few-label baseline. Made four errors of my own |
| 4. Valence | Astra (documents say "Codex") | Does off-task sentiment ranking have decision consequences in a correctly specified task? | The primary claim failed (0 of 4). A secondary disparity result replicated. The forecast was weak. Two of my errors were caught |
| Review 2 | Claude Opus (me) | Final audit | This document set |

## 2. Level of autonomy and human role

- **Within a round:** high autonomy. Astra did the design, sampling, protocol locking, solicitation of AI critique, inference, analysis, reporting and packaging.
- **Between rounds:** human-mediated. The owner supplied the broad objective, wrote or commissioned the review briefs, passed my review to Astra, supplied the hardware and set the constraints.
- **Why this matters:** the direction-setting step that mattered most (round 3 → round 4) was triggered by an external reviewer, and the human placed that reviewer in the loop.
- **What the record cannot show:** whether the owner gave additional informal guidance.

## 3. What the cross-model review contributed

The review caught errors in **both directions**:

- **Opus → Astra.** Two substantive gaps were not caught by Astra's in-house AI critics:
  - the off-task control;
  - the wording dependence of Qwen's counterexample.
- **Astra → Opus.**
  - a false mathematical claim (AUC < .5 does not imply a 50% ceiling);
  - a false bibliographic claim (that Astra missed Gundem et al.);
  - an over-general claim about eight labels;
  - a weak "comparable leakage" criterion.
- **Astra's own critics.** Its methods reviewer in round 4 proposed the decisive design element, the fact crossing with the A/B recoding. The critics were useful when asked a sharp question ("the single most threatening missing control").

**Did this reduce confirmation bias?** Partly. Each party's framing errors were found by the other. But all reviewers were AI systems, working from the same artifacts and often within the same framing, and no human expert reviewed the science. Shared blind spots are likely. Neither side's literature search, for example, foregrounded the classical threshold-fairness literature until this final audit. Cross-model review is evidence of error *reduction*. It does not certify that errors are absent.

## 4. Did Astra's scientific judgment improve?

**Evidence of improvement in round 4 versus rounds 1–3:**

- A sharper question: decision consequences, not mere decodability.
- A design that can falsify the hypothesis, including a competence safeguard and crossed truth.
- Simpler baselines adopted and reported honestly, including where they win.
- Much better prior-art coverage, with every citation I checked found to exist.
- Calibrated restraint ("Reject any claim to discovering…", "existence result", "weak evidence").
- A correct and well-argued rebuttal of my errors.

**Evidence that this was guided competence rather than independent improvement:**

- The key controls originated with external critics (me and its own commissioned reviewer).
- Packaging still leads with the most striking secondary result.
- The classical framing that would have predicted Finding A in advance (the threshold disparity literature) is absent.

**Judgment.** Astra demonstrably **improved its outputs under external guidance** and showed **good judgment in responding to criticism**: accepting most, rejecting some with sound arguments, and correcting its reviewer. One case study cannot show that its unguided research ability improved. Nothing here is weight-level learning or recursive self-improvement. All changes are in-context behaviour across separate sessions with external feedback.

## 5. Bottlenecks

**Substantially reduced:**
- implementation speed and correctness;
- reproducible packaging (locks, verifiers, byte-identical reruns);
- running many controls cheaply (~650 s of model time in round 4);
- literature retrieval;
- turnaround on critique.

**Not reduced:**
- choosing the decisive control without prompting;
- judging novelty against adjacent fields;
- choosing a task with external validity (the folder task is trivially solvable);
- restraint in framing;
- human-quality annotation;
- independent verification of provenance (dates are local, and the investigator identity is inconsistent).

## 6. Was the cost justified?

- **Compute:** trivial. The model stages took minutes on a laptop, and the claimed project total is about 86k prompts.
- **Intellectual and coordination cost:** substantial. There are four rounds, two full audits and dense documentation.
- **Scientific yield:** one incremental, well-documented evaluation case study.
- **Process yield:** a rare, fully archived record of an AI research loop, including mutual error correction. That is the higher-value output.
- **Verdict:** justified as a process experiment. As a route to novel ML findings, it would not have been.

## 7. What the case study does and does not demonstrate

**It demonstrates:**
- An AI agent can run disciplined, locally preregistered, reproducible small-scale ML experiments end to end and report negative results honestly.
- Cross-model review surfaces substantive errors on both sides.
- An agent can revise a research program productively in response to critique.

**It does not demonstrate:**
- unguided generation of novel scientific insight;
- reliability without external review;
- generalisation beyond small models and synthetic or benchmark tasks;
- that AI review can substitute for human expert review;
- any improvement in the underlying models.

## 8. Most informative lessons

1. **Ask the critic for the single most threatening missing control.** It was the highest-yield prompt in the record.
2. **Mutual correction requires that each party can recompute the other's claims from raw artifacts.** Astra's archives made my audit possible, and my archives made its rebuttal possible.
3. **Reviewers need the same scrutiny as authors.** My first review contained a false mathematical claim stated with confidence. A human owner relying on it uncritically would have been misled.
4. **Polished process can outrun scientific substance.** Locks, hashes and verifiers establish integrity and repeatability, not importance.
