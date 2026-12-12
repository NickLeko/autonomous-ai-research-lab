"""Fetch hash-pinned model and data files to a new scratch directory."""

import sys, json, subprocess, shutil
from pathlib import Path
from design import ROOT, sha


def main(w):
    w.mkdir()
    assert shutil.disk_usage(w).free > 9 * 1024**3
    paths = {}
    for name, meta in json.loads((ROOT / "sources.json").read_text()).items():
        paths[name] = name
        group = meta.get("files")
        if group:
            (w / name).mkdir()
        for file, digest in (group or {"": meta["hash"]}).items():
            dest = w / name / file if file else w / name
            url = meta["url"] + file
            assert url.startswith(
                ("https://huggingface.co/", "https://mcauleylab.ucsd.edu/")
            )
            print(name, file, flush=True)
            subprocess.run(
                [
                    "curl",
                    "--proto",
                    "=https",
                    "--proto-redir",
                    "=https",
                    "--retry",
                    "1",
                    "--max-time",
                    "360",
                    "--max-filesize",
                    "1800000000",
                    "-fsSL",
                    url,
                    "-o",
                    str(dest),
                ],
                check=True,
            )
            assert sha(dest) == digest, dest
    (w / "paths.json").write_text(json.dumps(paths))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
