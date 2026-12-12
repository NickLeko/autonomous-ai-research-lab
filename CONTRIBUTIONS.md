# Contributions and provenance

| Participant | Work and basis of attribution |
|---|---|
| Human owner | Initiated the question, supplied local hardware, directed successive investigations, requested external criticism, relayed findings and retained oversight and release authority. No claim of personally implementing or independently checking every experiment. |
| GPT-6.3 Astra in Codex | Investigation design, original code, local execution, analysis, interpretation, reports and response to criticism. Codex is the agentic execution environment. This project's local OpenAI session metadata records `gpt-6.3-astra` on the turns initiating **each of studies 1, 2, 3 and 4** and on the continuation of study 3. This establishes a recorded model identifier, without independent server attestation. “Codex” and first-person prose in the original reports refer to the investigator in that environment. |
| Claude Opus 5.5 | Two review rounds, challenge designs, numerical audits, fresh inference, independently written scoring code and review documents. Identity is owner-reported and consistent with reviewer self-attribution in the files. No separate provider-side identity check. |
| ChatGPT | The owner reports assistance with research direction, prompt construction and identification of the AUC error. The precise version and private exchange were not independently verified. Astra documented and checked the counterexample. Opus acknowledged it. |
| Additional AI critics | Separate adversarial methods and literature reviews in the forecast, native and valence folders. Their roles are documented. No independent human status or separately authenticated model identities are claimed. |
| Release preparation | AI-assisted curation, writing, tests, audit and a separate bounded AI package review under the owner's instructions. The release pass did not design another scientific study. |

## Release attribution

NickLeko is the GitHub owner and authorized the private deposit and MIT grant for eligible original software. Generic archive commits preserve privacy. They identify the packaging process, not individual experiment authors. Historical reviewer statements about an unspecified model, absent license or pending hosting refer to the earlier snapshots. This file and [current license scope](docs/rights.md) supersede them. The AI systems are credited for their documented functions. No human validation or academic affiliation is inferred from repository ownership.

## Sequence

All research dates below are local Pacific time, 11 December 2026. Times give approximate order from this project's session entries, file metadata, protocol records and execution artifacts. Private session transcripts, identifiers and raw logs are excluded.

1. **15:01 onward** · [Initial design](experiments/study/protocol.md), unstable zero initialization, then [revised confirmation](experiments/study/confirmation.md) with fresh seeds.
2. **15:33 onward** · [Critique](experiments/forecast/review.md), [forecast lock](experiments/forecast/protocol.md), results, then [second critique](experiments/forecast/second-review.md) and [threshold exchange](experiments/forecast/second-protocol.md). Study 2 reused the first study's five revised detector pairs.
3. **15:52 onward, continued that evening** · [Native design](experiments/native/protocol.md) followed by [targeted follow-up](experiments/native/protocol2.md) informed by discovery outcomes. Original Qwen checkpoint reused.
4. **Around 20:30–21:00** · [First review](reviews/independent_review/REPLICATION.md), challenge lock at 20:41, held-out IMDB work and verdict. The reviewer reused original quantized models, data and software versions and obtained additional BF16 checkpoints and IMDB.
5. **21:11 onward** · [Investigator response](experiments/valence/REVIEW_RESPONSE.md), [additional critics](experiments/valence/ADVERSARIAL_REVIEWS.md), [final protocol](experiments/valence/PROTOCOL.md), calibration freeze before test scores, analysis and verdict. Reused the reviewer's tuned SmolLM2 BF16 and IMDB file plus the prior Qwen and Smol quantizations. Excluded earlier IMDB selections. Base Smol, LFM2, Granite, larger Qwen and the product corpus are separately identified in [sources](experiments/valence/sources.json).
6. **21:49–21:57** · [Final review protocol](reviews/final_independent_review/PROTOCOL_final_checks.md), fresh checks, [corrections](reviews/final_independent_review/FINAL_REVIEW.md) and [closure](reviews/final_independent_review/FINAL_VERDICT.md). The reviewer reused the same machine, models and source corpus.

12 December 2026 · Local release engineering and verification. Git history begins at consolidation. The local hashes identify committed bytes. They carry no trusted timestamp or evidence of external preregistration. Reviewers could inspect earlier results. “Independent” describes separately composed analysis or a separate AI reviewer within this project. There has been **no human academic peer review**.
