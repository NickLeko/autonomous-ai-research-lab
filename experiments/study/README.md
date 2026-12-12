> Historical notes, adapted for this archive. [Current reproduction guide](../../docs/reproduction.md) · [Corrections](../../docs/verification-report.md)

# Learning from totals on a local M5

Start with [the interactive report](report.html). It works offline. The main evidence is in [the same-investigator confirmation](replication/metrics.csv). The first study, including its unstable results, is in [the original results](results/metrics.csv).

## Inspect without a GPU or model download

Run commands from the directory containing this file. Python 3.12 is recommended. Leave assertions enabled.

```bash
python3 -B verify.py
```

The command checks the original file hashes using their basenames, prompt and list separation, labels, all accuracy rows, each individual stream and aggregate slot totals.

To recompute paired bootstrap contrasts and metrics in a fresh folder with NumPy installed, run the following.

```bash
mkdir -p ../rescore
cp replication/predictions.csv ../rescore/
python3 -B analyze.py ../rescore
cmp replication/metrics.csv ../rescore/metrics.csv
cmp replication/contrasts.csv ../rescore/contrasts.csv
```

## Full reproduction

Use macOS on Apple Silicon with Metal access, Python 3.12, uv, curl, shasum and about 6 GB of free scratch space. This run used Python 3.12.3, NumPy 2.5.5, MLX 0.32.5 and MLX-LM 0.32.2. The dependency versions are pinned in requirements.txt. The original model is [Qwen2.5-0.5B-Instruct, MLX four-bit](https://huggingface.co/mlx-community/Qwen2.5-0.5B-Instruct-4bit/tree/a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3), revision a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3. The archive contains learned readouts and excludes the upstream checkpoint, environment and large activation files.

```bash
bash reproduce.sh ../rerun
```

Use an empty destination. The script provisions an isolated environment, downloads six public files, verifies SHA-256 checksums and regenerates all seven synthetic datasets for byte comparison. It performs inference from local files, fits both studies, regenerates the development grid and benchmarks a saved adapter. It never serves a network endpoint or sends prompts to a model service. Extraction uses batches of at most 32 and a 4 GiB MLX limit. Each extraction and fitting script checks a 900-second wall-time bound at work boundaries. Benchmark and development grids use fixed iteration counts. To undo a rerun, discard its new folder. No change to Ollama or the base checkpoint is required.

The protocol files and historical hash manifests were written before the respective evaluation runs. Their paths record the original outputs directory. They are local provenance records without a trusted timestamp. The second study is a fresh replication of a revised method within the same task family. Do not treat these released examples as unseen after using them to guide further development.

GPU kernels, system math libraries or changed batch shapes can alter low-precision measurements. Compare per-stream outcomes and report a divergence even if the means agree. This matters especially for zero initialization. The two fitting runs were repeated from cached activations and produced byte-identical predictions.csv and slots.csv files. I also compared regenerated datasets to all seven delivered files. The full download-to-run wrapper was syntax-checked and its component steps exercised separately.

## Try the learned detector

After reproduction, this example uses a single learned readout from the first fresh stream. Use one uppercase letter per slot and at most 96 slots. Performance is best near 24 A–H items with a minority target. The system prints the ordinary constrained answer, the learned count and the selected positions. The expected learned count here is 5.

```bash
../rerun/venv/bin/python local.py ../rerun/model replication F A A F B C D F G H A F E C E H E A F B A D E H F
```

## Evidence map

| File | Purpose |
|---|---|
| protocol.md, confirmation.md | Initial and revised commitments |
| data.py, confirm_data.py | Deterministic generators and count verifier |
| dev.jsonl, rep.jsonl | First training stream plus development cases, then four independent training streams |
| test.jsonl, stress.jsonl | First 600 sources × 7 variants and 300 × 9 challenge cases |
| fresh.jsonl, confirm.jsonl, challenge.jsonl | Five fresh streams and the two new evaluation sets |
| extract.py | Fixed model forward, query and answer states, pre- and post-rotation dot products, shifted-key control |
| heads.py, experiment.py | Detector, spectral initialization, baselines, cumulative fitting and scoring |
| results/development.csv, development.py | Development grid and its replay, including failed variants |
| results/, replication/ | First and second studies. Each includes predictions, weights, summaries and timing logs |
| analyze.py, diagnose.py | Case bootstrap and post-fit position diagnostics |
| local.py, replication/benchmark.json | Demo and throughput comparison |

Each CSV prediction row aligns with the corresponding JSONL row, main suite first and stress suite second. Join by split, id and variant. Related variants share an id. Model columns end in the number of training cases and the zero-based stream index, optionally followed by _soft. The five columns correspond to seeds 76123, 31081, 69873, 97421, 54690 initially and 40001, 40009, 40013, 40031, 40037 in the replication. Evaluation source seeds are 91358 and 801655. The generator also records the separate stress seeds. Scores and contrasts are fractions, while report tables show percentages. Mean absolute errors are in target occurrences.

- raw uses pre-rotation measurements and scores uses post-rotation measurements. Both use zero initialization in results and spectral initialization plus Adam in replication.
- coldraw and coldscores retain zero initialization in the second study. The spec prefix denotes spectral initialization alone. The _soft suffix means round the sum of probabilities. Unmarked detectors sum positive-logit decisions.
- direct restricts the first token to 1–6. free uses the first unrestricted token, with −1 for a nondigit. digits, q4 and end24 use ridge calibration on ten digit logits, the query token after block 4 or the assistant prefix after block 24. Penalties are 0.1, 0.01 and 0.1 times channel count respectively.
- shuffled permutes totals independently within training streams. broken shifts the 64 key coordinates by 17 before the dot product. Controls use the same fitting schedule as raw.
- heads.npz stores each fitted coefficient vector followed by its intercept. Predictions use one stream at a time. No test-time ensemble or verifier is used.
- The development grid includes exploratory use of a known balanced population prior and early checkpoints scaled with the full unlabeled training stream. Neither shortcut enters either formal study. Activation caching, tuning and selected diagnostic sweeps increase research cost beyond the timed main studies.
