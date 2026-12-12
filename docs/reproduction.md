# Reproduce the evidence

Run from the repository root in Bash. Use fresh scratch directories **outside the checkout**. Keep them private. No hosted inference is needed. Read [source terms](rights.md) before any download. The bounded default is step 1. Step 4 is expensive and optional. None of these actions requires changing Ollama.

## 1 · Inspect without installing anything

```sh
python3 -B scripts/verify.py
python3 -B scripts/costs.py
```

Use CPython 3.12 without `-O`. The verifier checks the [release evidence inventory](../evidence.sha256), code parsing, local links, protocol components, the AUC counterexample, headline arithmetic, all synthetic counting accuracies and selected arithmetic in the five-checkpoint figure. Expect 85,974 prompts, 7,158,377 tokens, six unit tests, then a public-evidence pass. The [interactive landing page](../index.html) opens from disk. Historical references to other archives, release manifests and report generators describe the original tree. This guide supersedes those commands.

## 2 · Recalculate from retained predictions

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -B scripts/verify.py --replay
```

Only NumPy 2.5.5 is needed beyond Python. Package installation needs network access or a local wheel cache. The replay itself is offline. It regenerates both counting metrics and paired intervals, checks all ten detector vectors, regenerates the second study's synthetic inputs and recomputes its eight CSV tables. Compare [the two definitions of success](technical-note.md) before interpreting the results.

Only narrative summaries, aggregate figures, workload counters and whole-file digests remain for third-party text. Earlier references to packaged CSVs in historical materials describe private evidence. The public verifier cannot bootstrap missing items or independently establish original per-example scores. Where lawful, reconstruct those inputs in step 4. To recalculate study four from a private run, set `W` to the absolute path to its `private` folder and `PY` to a NumPy-equipped interpreter.

```sh
out=$(mktemp -d)
for task in analyze contrasts audit_extra; do
  "$PY" -B "experiments/valence/$task.py" "$W" "$out" || exit 1
done
"$PY" -B experiments/valence/verify.py "$W" "$out"
"$PY" -B experiments/valence/independent.py "$W"
```

## 3 · Smoke test one real forward

Full inference targets the original Apple M5 MacBook Air, 32 GB unified memory, macOS with Metal, Bash, curl, shasum, uv and Python 3.12.3. No cross-platform inference claim. A headless or sandboxed runtime can hide Metal. The original pins include NumPy 2.5.5, MLX and mlx-metal 0.32.5, MLX-LM 0.32.2, Transformers 5.27.1 and PyArrow 23.0.1 for data preparation. The two older studies omit PyArrow. The following setup uses a single isolated environment. A full study can also create its own if `PYTHON_EXE` is unset.

```sh
set -eu
unset PYTHONOPTIMIZE
run=$(mktemp -d)
export UV_CACHE_DIR="$run/cache" HF_HOME="$run/hf" PYTHONDONTWRITEBYTECODE=1
export VECLIB_MAXIMUM_THREADS=2 OPENBLAS_NUM_THREADS=2
uv venv --python 3.12.3 "$run/env"
export PYTHON_EXE="$run/env/bin/python"
uv pip install --python "$PYTHON_EXE" -r experiments/valence/requirements.txt
export QWEN_DIR="$run/qwen"
mkdir "$QWEN_DIR"
base=https://huggingface.co/mlx-community/Qwen2.5-0.5B-Instruct-4bit/resolve/a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3
while read -r digest file; do
  curl --proto '=https' --proto-redir '=https' --max-time 300 -fsSL "$base/$file" -o "$QWEN_DIR/$file"
done < experiments/study/model.sha256
root=$PWD
(cd "$QWEN_DIR" && shasum -a 256 -c "$root/experiments/study/model.sha256")
(cd experiments/study && "$PYTHON_EXE" -B local.py "$QWEN_DIR" replication F A A F B C D F G H A F E C E H E A F B A D E H F)
```

Reference output is direct 3 and adapted 5 at slots 3, 7, 11, 18 and 24. For cached weights use an existing absolute QWEN_DIR and skip mkdir and curl. A smoke pass demonstrates the example only.

## 4 · Reconstruct the program

Continue in the same shell. Allow tens of GB for a complete run. The first two guides estimate 6 GB and 2 GB scratch respectively. The fourth fetcher checks for more than 9 GiB free. These are planning figures. See [measured stage times and memory](verification-report.md). Use a new destination for each run. Retain separate output if numerical results differ.

```sh
bash experiments/study/reproduce.sh "$run/count"
MODEL_DIR="$QWEN_DIR" bash experiments/forecast/reproduce.sh "$run/forecast"
```

Study one installs its own pinned environment, regenerates seven synthetic files, extracts features, refits and compares predictions. Study two uses the archived external detectors and checks the checkpoint digest. Study one uses streams listed in its [README](../experiments/study/README.md). The [second generator](../experiments/forecast/design.py) and [exchange generator](../experiments/forecast/exchange.py) define the exact seeds and permutations.

**Native study.** The full factorial run depends on Yelp Polarity. Only if entitled to use each source, run the following. `AUTHORIZED_DATA=1` communicates your own determination to the wrapper and grants no rights. The [wrapper](../experiments/native/reproduce.sh) checks regenerated manifests against the original locks, verifies the prediction digest after calibration and compares complete outputs to 25 hashes. It never downloads Yelp. Before running the command, export either of the following settings.

- Set `YELP_PARQUET` to the absolute path of an authorized copy of the Yelp Polarity test Parquet (fancyzhx revision `bbf1c97a1f0cf005e5aded43839fd814654a1557`). The wrapper retrieves the three other inputs at pinned revisions.
- For cached data, set `DATA_DIR` to an absolute directory containing `sst2.parquet`, `news.parquet`, `rte.parquet` and `yelp.parquet`. For cached models set `SMOL_DIR` and `QWEN_DIR`.

Use `PREP_ONLY=1` with a different new destination to test input hashes first.

```sh
AUTHORIZED_DATA=1 bash experiments/native/reproduce.sh "$run/native"
cp -R experiments/native "$run/native-replay"
for d in results replication; do
  cp "$run/native/$d/"* "$run/native-replay/$d/"
done
(cd "$run/native-replay" && "$PYTHON_EXE" -B replay.py)
```

The exact private replay checks original forecast locks including score files. If same-machine byte identity fails, inspect reported differences before interpreting a failed hash. First sampling starts at 65311 by task, follow-up at 7129. Original evidence available without acquiring Yelp includes the reported SST-2 and news summary statistics. No aggregate-only substitute can reproduce the withheld factorial scores.

**Crossed folder study.** This can run separately from study three and both reviews. Check the [source manifest](../experiments/valence/sources.json) for the seven checkpoint revisions and two corpora. The wrapper fetches and verifies them or accepts `SOURCES_DIR` containing paths.json mapping the manifest keys to local files or model directories. `DATA_PYTHON` optionally separates PyArrow from MLX. Use `PREP_ONLY=1` for preparation only. Input selection uses 81050/81051 and excludes the 20261211 IMDB draw algorithmically. The [protocol](../experiments/valence/PROTOCOL.md) specifies resampling and labels.

```sh
bash experiments/valence/reproduce.sh "$run/valence"
```

**Reviewer challenges.** After the two native studies the [review wrapper](../scripts/review-rerun.sh) reconstructs the reviewers' original relative layout inside fresh scratch storage. Keep QWEN_DIR and SMOL_DIR consistent with the native run. It retrieves additional BF16 and IMDB files via the first reviewer's original main-branch fetch script and rejects drift against [archived hashes](../reviews/independent_review/sources.sha256). For cached files, set `REVIEW_CACHE` to a directory containing smol_bf16, qwen_bf16 and imdb. Never point it at a destination. This wrapper expects Bash and all dependencies in the supplied venv.

```sh
bash scripts/review-rerun.sh "$run/checks" "$run/native" "$run/valence" "$run/env"
```

The wrapper supports `PREP_ONLY=1`. The full route regenerates reviewer challenge scores, applies the original splits, reruns the audit of study four and checks V1 (same layout), V2 (field first) and V3 (fresh IMDB, seed 777001). It checks regenerated JSON against the archived whole-file digests. Output tables themselves stay private. Independent scripts write inside that scratch layout. Historical protocols are already known, so rerunning cannot duplicate the original information boundary, deliberations or unseen status.

The fourth-study wrapper checks the locked protocol and private products against comparison.sha256. The phase-one response contains an editorial link change and its CSV is withheld. The unchanged phase-one manifest describes the historical files. Only the audit script is byte-checked against that manifest. The full fourth-study verifier requires regenerated private scores and tables.

The fresh environment, complete network downloads and combined review inference wrapper have not been run end to end in this release pass. Cached preparation, independent calculations, public tests and one GPU forward were tested. Metal kernels, batch shape, low precision and ties can change decisions. File hashes detect changes and cannot explain them. Keep any run private and discard only your own scratch directories when finished.
