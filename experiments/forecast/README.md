> Historical notes, adapted for this archive. [Current reproduction guide](../../docs/reproduction.md) · [Corrections](../../docs/verification-report.md)

# Forecasting false matches before the first long list

Open [report.html](report.html) in a browser. It is self-contained. The first figure lets you reindex the same intervention by assigned or physical distance. The second lets you move the cutoff without changing the order of any scores. All multipliers except 0 and 1 in that figure are exploratory.

These studies build on the preliminary local Qwen counting study. All five fixed post-rotation detectors and their five pre-rotation comparators are in detectors.npz. Training is intentionally outside the new studies. The archive includes every new synthetic input by symbol index, the rendering code, all decisions required for the forecast, centered slot scores and threshold changes for the second study, and the original execution logs. Original checkpoint files and the virtual environment are excluded.

## Quick offline verification

Run inside the folder containing this file. A recent Python and NumPy suffice. I used Python 3.12.3 and NumPy 2.5.5. Leave assertions enabled.

```bash
python3 -B replay.py
```

The command checks the protocol and forecast manifests, regenerates the six input sets, checks for identical lists across splits, independently checks labels and scoring, then reproduces both analyses in a temporary directory.

## Full inference reproduction

Use a Mac with Apple Silicon and access to Metal. Use an empty rerun folder. With uv, curl and shasum installed, run the following from the unpacked directory.

```bash
bash reproduce.sh ../forecast-rerun
```

The script uses a local virtual environment, the versions in requirements.txt and the public [Qwen2.5-0.5B-Instruct-4bit revision](https://huggingface.co/mlx-community/Qwen2.5-0.5B-Instruct-4bit/tree/a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3). It verifies six upstream files against model.sha256. Installation and checkpoint download require network access. Inference is offline and uses no hosted model or external server. Allow about 2 GB of scratch disk. Measurements run in batches of 16 with a 4 GiB MLX allocation limit, 512 MiB cache limit and wall-time guards. The total process footprint also includes CPU memory.

## Two protocols, two sets of evidence

| Files | Purpose |
|---|---|
| review.md, protocol.md, lock.sha256 | First adversarial AI critique, plan and frozen inputs/code |
| results/forecast.csv, results/forecast.sha256 | Forecast calculated before collecting long-list activations. Group +1 or −1 means predicted high or low after local trend removal |
| results/data/*.jsonl | Calibration, independent short and independent long sources for the first study |
| design.py, measure.py | Render inputs and measure contextual query and key projections. Only the external calculation sees counterfactual rotations |
| score.py, results/statistics.csv | Primary tests, controls, intervals and stress measures |
| results/by_detector.csv, results/positions.csv | Per-fit estimates and observed profiles by physical distance |
| results/metrics.csv, results/decision.json | Intervention performance and five prespecified pass conditions |
| results/synthetic.npz, results/means.npz | Simulated decisions and short-context mean projections |
| results/short_familiar.npz, results/long_*.npz | Ground truth and per-slot predictions by intervention and detector |
| second-review.md, second-protocol.md, second-lock.sha256 | Second critique and prospective plan, informed by the first results |
| exchange/*.jsonl, exchange/calibration.sha256, exchange/constants.json | New cases and locked short-context corrections |
| exchange.py, factorial.py | Fresh inference, scalar threshold exchange, paired bootstrap and controls |
| exchange/short_familiar.npz, exchange/long_*.npz | Centered logits for averaged, interpolated, permuted and ordinary positions, plus the per-list threshold difference and truth |
| exchange/metrics.csv, exchange/contrasts.csv, exchange/decision.json | Second study outcomes, paired uncertainty and checks |
| precision.py, results/precision.json, results/precision.npz | Post-protocol numerical audit using the model library's ordinary rotations |
| verify.py, audit.py, exchange/audit.csv | Independent checks and post-hoc, label-dependent upper bounds |
| *_cost.json in each results folder | Per-stage timing, prompts, input tokens and MLX memory peaks |

Each row’s symbols and target index into A–H, I–P or the eight words in design.py. Actual detector arrays reverse the input slots so the closest slot is first. Distance is 6 + column index, with a further 16 in the gap variant. Labels are recomputed from the indexed data. In the second calibration, truth is available for data integrity checks but the five threshold estimates depend only on paired score matrices. No test labels enter a deployed correction.

The five coefficient rows are in preliminary replication stream order 40001, 40009, 40013, 40031 and 40037. Each row has 336 weights followed by the intercept. They match scores_1152_0 through scores_1152_4 and raw_1152_0 through raw_1152_4 from the prior replication/heads.npz. MLX groups each seven consecutive query heads with one key head. The score array is ordered by layer, then head. The detector decisions have shape [480, slots, 5]. Fit −1 in the tables is an average of metric values over fits. It is never an ensemble prediction.

## Reading the statistics

For unrotated query q and key k, a distance d gives qᵀ R(−d) k / 8. The explicit angle of component pair j is −d times 1,000,000 raised to −j/32 for j from 0 through 31. Reassigning d affects this expression alone. Earlier layers' positional effects remain in q and k. The simpler forecast models the distance-varying component with the product of short-context mean vectors, retaining individual scores at fixed distance 18. It still uses short examples and known calibration matches to compute error rates.

FPR is false positives divided by negatives. FNR is misses divided by positives. Exact means correct total. Perfect means all slot decisions correct. Rates are fractions in CSV files. The first study reports FPR profiles by position. Its correlations remove separate within-block linear trends except raw_r. Bias of a forecast is forecast minus observation. The intervention uses a fixed within-block permutation. The reassigned column stays in physical order, and assigned_distance gives the index used to align it.

For the second study, AA and II use their own medians. With δ = w·(median(I) − median(A)), AI uses the centered AA scores minus δ, and IA uses II plus δ. The constant method uses the mean short-calibration δ for each detector. Donor uses a deranged list's δ, excluding itself. It is descriptive. The ceiling diagnostic asks whether any per-list threshold can perfectly separate positives and negatives. AUC is the within-list probability that a uniformly selected positive outranks a negative, with half credit for ties. Audit columns best_shared and best_per_list inspect evaluation labels, so neither is a prospective score.

The first study's mean curve subtraction and averaged rotations failed the repair rule. The second study rejected equivalence for the remaining score effect. Treat these failed predictions as part of the result. No thresholds were retuned on the second evaluation sets. The exploratory slider and audit are for sensitivity analysis only.

## Verification record

I ran reproduce.sh end to end against the existing local model and environment in a clean destination. All eight CSV files were byte-identical, including predictions aggregated by distance and both sets of bootstrap statistics. The saved numerical arrays in the NPZ files were also identical. See reproduction.json. This is computational reproducibility on the same hardware. The default network installation branch was not rerun. The second experiment uses fresh data to test a new question and is not a cross-model replication.
