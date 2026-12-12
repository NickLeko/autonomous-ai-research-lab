> **Historical AI review, 11 December 2026.** References to missing licenses, attribution gaps and private files describe the reviewed snapshot. [Current provenance](../../CONTRIBUTIONS.md) · [MIT scope and exclusions](../../docs/rights.md) · [Corrections](../../docs/verification-report.md)

# Reproduction and replication record

All work ran on the owner's Apple M5 MacBook Air (32 GB) on 2026-12-11. Astra's artifacts were treated as read-only. One exception is logged below: a stray `__pycache__` that my own import created in `outputs/native/`, which I deleted. Afterwards `shasum -c release.sha256` reported 0 failures.

I distinguish four levels of evidence, as the brief asks.

| Level | What was done | Outcome |
|---|---|---|
| 1. Reproducing existing calculations | Astra's `replay.py`, plus my own from-scratch recomputation from the raw JSONL with no Astra imports | Exact match |
| 2. Repeating inference on the same data | Astra's `reproduce.sh` in offline mode into a new directory, with my own isolated venv | 25/25 evidence files byte-identical |
| 3. Independent reimplementation | My own scorer (official chat template, unbatched, no padding), on Astra's SST-2 split, at 6-bit and at fp32 | Phenomenon reproduced; margins within 0.03 |
| 4. New data | IMDB test, balanced 96/64/320, under a locked protocol | Phenomenon replicated, larger effect |

## Environment

- Astra's original runtime is `work/venv`: Python 3.12.3, MLX 0.32.5, mlx-lm 0.32.2, NumPy 2.5.5. I used it only for `replay.py` and the counting-study verifiers.
- My isolated environment is `outputs/independent_review/.venv`, built with `uv venv --python 3.12` and `uv pip install -r ../native/requirements.txt pyarrow`. That gives the same pinned versions plus pyarrow 23.0.1, which was needed for data preparation because Astra's inference venv lacks it.
- Memory limit 4 GiB and cache limit 512 MiB in every inference script. Peak MLX allocation was 2.57 GB, for Qwen in fp32.

## Checkpoint and data identity

```
cd work/model        && shasum -a 256 -c ../../outputs/native/qwen.sha256   # all OK
cd work/native/smol  && shasum -a 256 -c ../../../outputs/native/smol.sha256 # all OK
cd work/native       && shasum -a 256 -c ../../outputs/native/data.sha256 yelp.sha256  # all OK
cd outputs/native    && shasum -a 256 -c release.sha256                      # 0 failures
```

- Qwen2.5-0.5B-Instruct is MLX 4-bit (group size 64) with tied embeddings. SmolLM2-360M-Instruct is MLX 6-bit with tied embeddings.
- The derived inference inputs (`data/cal.jsonl`, `test.jsonl`, `second/*.jsonl`) match `inputs.sha256` and `second-inputs.sha256`.
- Higher-precision checkpoints were downloaded from the main branches of `HuggingFaceTB/SmolLM2-360M-Instruct` and `Qwen/Qwen2.5-0.5B-Instruct` (bf16 safetensors) on 2026-12-11. Their hashes are in `external/checksums.sha256`. Their chat templates produce prompts byte-identical to the quantized versions' templates.

## Level 1: calculations

```
cd outputs/native && VECLIB_MAXIMUM_THREADS=2 OPENBLAS_NUM_THREADS=2 ../../work/venv/bin/python -B replay.py
# -> "Verified both protocol locks, forecast records, ranks, gains and all tables."
../independent_review/.venv/bin/python -I ../independent_review/scripts/recompute.py . > ../independent_review/results/recompute_focal.json
../independent_review/.venv/bin/python -I ../independent_review/scripts/recompute_study1.py
```

My from-scratch recomputation matches every focal number:

- Top tokens: 320/320 Yes on both questions.
- Accuracy: 50.00 → 78.44% on the positive question and 50.00 → 40.31% on the negative.
- Flips: 123 fixed / 32 broken and 73 fixed / 104 broken.
- AUC: raw .858 and .652. Oriented AUC on the negative question .348.
- Hindsight ceilings: 79.06% and 50.00%.
- Gain CIs: [+23.75, +33.13] and [−15.00, −4.38]. Difference +38.13 [+30.0, +46.6].
- Study-1 accuracies for all six arms × six cells. Qwen movie history: 64.53 → 90.94%.
- Forecast MAE: 7.58 points, against 13.23 for zero.

The breakpoints were checked by hand. For the positive question, 123(1−p) = 32p gives p = 123/155 = 79.4%. For the negative question, 73p = 104(1−p) gives p = 104/177 = 58.8%. At p = .8 the gains are −0.63 and +23.50.

My stratified bootstrap with calibration resampling, which is unconditional on the offset, gives a negative-question gain CI of [−15.0, −4.1]. That is essentially the same as the conditional interval. P(gain < 0) = 0.999.

## Level 2: repeat of the full pipeline on the same data

```
PYTHON_EXE=$PWD/outputs/independent_review/.venv/bin/python DATA_DIR=$PWD/work/native \
QWEN_DIR=$PWD/work/model SMOL_DIR=$PWD/work/native/smol \
bash outputs/native/reproduce.sh $PWD/outputs/independent_review/repeat_exact
```

The run took 3 min 22 s wall time. Both locks verified. Both manifests were reconstructed identically from the parquet files. Batch QA errors were 0.03125 or less. The script reported no "Numerical or serialization difference" lines, and I confirmed with `cmp` that the JSONL score files, metrics and methods tables are byte-identical. Decisions were identical: `{'broad_restoration': False, 'passing_primary': 1, ...}` and `{'sst2': {'signed': True, 'strict': True}, ...}`.

**What this shows:** deterministic repeatability on this machine and software stack. **What it does not show:** independent replication. Both the code and the data are Astra's.

Note: `repeat_exact/raw/` contains copies of the public source texts. Keep it private or delete it.

## Level 3: independent reimplementation

- Scorer: `scripts/infer_indep.py`.
- Runs: `scripts/run_stage.sh rep cal,test ""` and `scripts/run_stage.sh new cal,dev _caldev`.
- Check: `scripts/c1_equivalence.py`.

Differences from Astra's path:

- I use the official `apply_chat_template` where Astra builds ChatML strings by hand. They turned out byte-identical.
- I use the standard `model(...)` forward where Astra uses a custom `model.model` + `embed_tokens.as_linear` readout.
- I score one prompt per forward pass, with no right-padding and no length-sorted batches.

| | Max abs Yes−No difference vs Astra | Top-token agreement |
|---|---|---|
| smol6 (832 prompts) | 0.031 | 100% |
| qwen4 (832 prompts) | 0.094 | 100% |

With fp32 compute from the original bf16 weights, the SmolLM2 focal result persists:

- 320/320 Yes on both questions.
- Negative-question raw AUC .617 [.553, .678].
- Gains +25.6 [+20.6, +30.0] and −9.1 [−14.4, −3.4].

The minimum negative-question margin is 0.014 at fp32, against 0.047 at 6-bit. The literal all-Yes result therefore sits close to the boundary.

## Level 4: genuinely new data

The IMDB test split was run under `PROTOCOL_challenge.md`. Details are in EXPERIMENTS.md. SmolLM2 6-bit gave 320/320 Yes on both questions, gains of +39.7 [+36.2, +42.8] and −25.9 [−30.3, −21.2], and a negative-question raw AUC of .807. At fp32 the result was 319/318 Yes, +39.4 and −20.6.

## Earlier counting studies

```
cd outputs/study    && ../../work/venv/bin/python -B verify.py   # PASS (hashes, protocols, labels, per-seed accuracies, slot totals)
cd outputs/forecast && ../../work/venv/bin/python -B verify.py   # Passed (hashes, masks, 44 method rows, profiles, contrasts)
cd outputs/forecast && ../../work/venv/bin/python -B replay.py   # CSVs identical; independent data verified
```

These are Level 1 checks only. I did not re-extract activations or refit detectors for the counting studies. Their scientific conclusions are therefore **not** independently replicated by this review.

## Discrepancies found

None in the archived numbers. The only differences between my reimplementation and Astra's results are 0.03-logit-scale numerical differences. They move two near-threshold items in the D-rep negative arm.

## Disk use

`outputs/independent_review` is about 2.2 GB. Most of it is `external/` (1.7 GB of bf16 checkpoints, safe to delete after review) and `.venv` (0.5 GB).
