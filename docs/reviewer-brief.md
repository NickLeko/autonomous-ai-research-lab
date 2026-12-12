# Guide for human reviewers

Please assess whether the evidence supports a narrowly framed reproducibility note and an account of AI-led research under human direction. Independent human feedback is welcome. This public case study has had two AI reviews and no human academic peer review. Please share only non-sensitive feedback and omit source examples.

Start with the [technical note](technical-note.md), [case study](autonomous-research-case-study.md) and [audit and corrections](verification-report.md). Compare the [locked final criterion](../experiments/valence/PROTOCOL.md) with [the second AI review](../reviews/final_independent_review/REPLICATION.md).

- Does the account give sufficient weight to the **0/4** primary failure and the simplicity of the folder comparison?
- Only one of five checkpoints widened the original decision gap. Does the note distinguish threshold effects from causation and explain how the alternative layout hurt the opposed group?
- Are the per-text bootstrap, dependent forecast cells, observed sentiment, post-discovery changes and uncertainty about generalization adequately described?
- Do the [contribution disclosures](../CONTRIBUTIONS.md) distinguish human direction, AI-generated work and independent AI checks?

Run `python3 -B scripts/verify.py` from the checkout. The [optional replay](reproduction.md) covers the synthetic studies. The benchmark exports are withheld. No data acquisition is requested.

Please identify any unsupported claim, the specific evidence or file involved, and the smallest correction needed. State what you personally inspected or ran. No endorsement is assumed.
