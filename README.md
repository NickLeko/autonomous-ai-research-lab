# Four experiments and two AI reviews on a MacBook Air

A human asked whether a small local language model could improve through experience. An AI investigator designed and ran four studies. A second AI system challenged its interpretation and independently scored new examples. The investigator then challenged the reviewer's math.

**The last primary hypothesis failed in all four model families.** Every model in that test missed both accuracy requirements on a simple comparison. The most useful result came from inspecting who benefited when the decision threshold changed.

[Read the case study](docs/autonomous-research-case-study.md) · [Technical note](docs/technical-note.md) · [Verification and corrections](docs/verification-report.md) · [Interactive archive](index.html) (open locally)

## How the question changed

```mermaid
flowchart TD
 A["01 · Can a detector learn from totals?"] --> B["02 · Can short lists predict long-list errors?"]
 B --> C["03 · What do identical Yes answers hide?"]
 C --> R["AI review 1 · An unrelated question also ranks sentiment"]
 R --> D["04 · Assign each review to both folders"]
 D --> S["AI review 2 · Move the folder line, then change the texts"]
 S --> T["Stop · narrow the claims and preserve the failures"]
```

| Evidence | What changed |
|---|---|
| [01 · Counting](experiments/study/) | Zero initialization was unstable. With a revised initialization, the external readout reached 91.1% exact counts on padded 48-slot lists before rotary encoding versus 4.2% after it. The backbone stayed frozen. |
| [02 · Forecasting](experiments/forecast/) | A short-list forecast tracked long-list false matches. It showed no clear advantage over a simpler forecast. One threshold adjustment raised perfect slot sets from 14.58% to 80.63% on familiar long lists, with only 27.29% on renamed symbols. |
| [03 · Native answers](experiments/native/) | Only 1 of 4 restoration tests passed. On a fresh SST-2 split SmolLM2 began all 640 answers with Yes. Centering helped one question by 28.44 points and hurt its opposite by 9.69. |
| [First review](reviews/independent_review/REVIEW.md) → [response](experiments/valence/REVIEW_RESPONSE.md) | The reviewer found sentiment in answers to an English-language question. Its claim about AUC implying a 50% accuracy ceiling also had a six-number counterexample. |
| [04 · Irrelevant sentiment](experiments/valence/) | Each review appeared under both correct answers. Sentiment ranked scores within each truth value, yet **0/4** anchor families passed the complete test. |
| [Final review](reviews/final_independent_review/FINAL_REVIEW.md) | The reviewer acknowledged its error, replicated the SmolLM2 result on new texts and exposed an important dependence on prompt layout. |

### The average hid a reversal

The prompt prints a filing color and asks whether it matches a named color. Copying and comparing suffice. A positive review is “aligned” when the correct answer is Yes. A negative review is aligned when the answer is No. Every text appears on both sides.

| SmolLM2 360M · before → after centering | Overall accuracy | Opposed accuracy | Aligned minus opposed |
|---|---:|---:|---:|
| Original, folder after review | 57.34 → 79.53% | 49.38 → 62.19% | 15.94 → 34.69 pp |
| Reviewer, folder first | 50.31 → 63.75% | 49.06 → 31.88% | 2.50 → 63.75 pp |

Only **one of five** main checkpoints widened the original decision gap. A new cutoff leaves scores unchanged. Review sentiment was observed, so causal sensitivity remains unidentified. Qwen 1.5B gave just 8 Yes answers in 640 decisions despite perfect truth ranking on the original test. Strict separation broke on new texts and with the folder first. The proposed label-free forecasts were unreliable or barely competitive with simpler choices.

## Verify locally

From the repository root, use Python 3.12 with assertions enabled. The first command needs no dependencies, network or GPU. Open `index.html` locally to try all four reports. GitHub's file viewer shows HTML source.

```sh
python3 -B scripts/verify.py
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -B scripts/verify.py --replay
```

The optional replay recomputes both synthetic studies from stored evidence. For native tasks the checks cover retained summary arithmetic, protocol files and the figure, without the withheld benchmark exports. [Reproducing inference](docs/reproduction.md) requires separately obtained sources and Apple Silicon with Metal.

[Stage counters](scripts/costs.py) give **85,974 prompt evaluations and 7,158,377 input tokens** across the four original studies, including calibration, controls and repeated variants. Reviewer runs, reruns and separate audits are excluded. These are workload counts. Many prompts share a source example. The reference machine was an Apple M5 MacBook Air with 32 GB unified memory, Python 3.12.3, MLX 0.32.5 and MLX-LM 0.32.2.

## Who did what

GPT-6.3 Astra in Codex conducted the investigations under human direction. Claude Opus 5.5 is the reviewer identity reported by the owner and review records. ChatGPT helped shape prompts and criticism. [Provenance](CONTRIBUTIONS.md) explains the evidence and uncertainty. **No human academic peer review has occurred.** This is one case of AI-assisted research. It supplies no human comparison, autonomous weight improvement or evidence about deployed systems.

[Limitations](LIMITATIONS.md) · [AI reviews and corrections](reviews/) · [Data and licensing](docs/rights.md) · [Security](SECURITY.md) · [Human reviewer brief](docs/reviewer-brief.md) · [Release checklist](docs/release.md)

[MIT](LICENSE) covers eligible original code only. Third-party terms remain in force. See [scope and exclusions](docs/rights.md). Synthetic inputs and fitted external readout coefficients are included. No language-model checkpoints, third-party text, semantic item records or Yelp outcome tables are bundled.
