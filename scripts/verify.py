"""Offline entry point. Requires only Python 3.12 unless --replay is selected."""
import argparse
import ast
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import shutil

ROOT = Path(__file__).resolve().parents[1]


def run(folder, *args):
    subprocess.run([sys.executable, "-B", *args], cwd=ROOT / folder, check=True)


def main():
    if not __debug__:
        sys.exit("Enable Python assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay', action='store_true', help='also replay synthetic studies with NumPy')
    args = parser.parse_args()
    os.environ.update(PYTHONDONTWRITEBYTECODE='1', VECLIB_MAXIMUM_THREADS='2', OPENBLAS_NUM_THREADS='2')
    for record in (ROOT / 'evidence.sha256').read_text().splitlines():
        expected, name = record.split(None,1)
        path = ROOT / name
        assert path.resolve().is_relative_to(ROOT) and not path.is_symlink()
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, name
    for folder in ('scripts','tests','experiments','reviews'):
        for p in (ROOT / folder).rglob('*.py'):
            ast.parse(p.read_bytes(), filename=str(p))
    run('scripts','costs.py')
    run('.', '-m', 'unittest', 'discover', '-s', 'tests')
    run('experiments/study','verify.py')
    if args.replay:
        import numpy as np
        study = ROOT / 'experiments/study'
        with tempfile.TemporaryDirectory() as tmp:
            for name in ['results','replication']:
                out = Path(tmp) / name
                out.mkdir()
                shutil.copyfile(study / name / 'predictions.csv', out / 'predictions.csv')
                run(study, 'analyze.py', str(out))
                for artifact in ('metrics.csv','contrasts.csv'):
                    assert (out / artifact).read_bytes() == (study / name / artifact).read_bytes(), artifact
        with np.load(study/'replication/heads.npz') as fit, np.load(ROOT/'experiments/forecast/detectors.npz') as fixed:
            for k in ('raw','scores'):
                np.testing.assert_array_equal(fixed[k], np.stack([fit[f'{k}_1152_{i}'] for i in range(5)]))
        run('experiments/forecast','replay.py')
    print("PASS • distributed evidence only")


if __name__ == '__main__':
    main()
