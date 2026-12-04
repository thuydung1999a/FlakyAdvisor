#!/usr/bin/env python3
"""Build or verify the index of the FlakyLens project-grouped splits.

  build : python scripts/tools/split_index.py build  --splits-dir DIR
          writes data/splits/split_index.csv and data/splits/original_files_sha256.csv
  verify: python scripts/tools/split_index.py verify --splits-dir DIR
          checks that DIR holds test_set_1..4.csv and valid_set_1..4.csv identical to the files used in the paper

The split files themselves (with the test source code, column full_code) are not redistributed here;
obtain them from the FlakyLens artifact."""
import argparse, hashlib, os, sys
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "data", "splits")
NAMES = [f"{p}_set_{k}.csv" for p in ("test", "valid") for k in range(1, 5)]


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["build", "verify"])
    ap.add_argument("--splits-dir", required=True)
    a = ap.parse_args()
    paths = {n: os.path.join(a.splits_dir, n) for n in NAMES}
    missing = [n for n, p in paths.items() if not os.path.exists(p)]
    if missing:
        sys.exit(f"missing in {a.splits_dir}: {missing}")
    if a.action == "verify":
        ref = pd.read_csv(os.path.join(OUT, "original_files_sha256.csv"))
        bad = [r.file for r in ref.itertuples() if sha(paths[r.file]) != r.sha256]
        print("all 8 split files match" if not bad else f"MISMATCH: {bad}")
        sys.exit(1 if bad else 0)
    rows, hashes = [], []
    for n, p in paths.items():
        part, _, k = n[:-4].split("_")
        d = pd.read_csv(p)
        hashes.append({"file": n, "rows": len(d), "sha256": sha(p)})
        for r in d.itertuples():
            code = str(r.full_code)
            rows.append({"fold": int(k), "partition": part, "id": r.id, "project": r.project, "test_name": r.test_name,
                         "label": r.label, "category": int(r.category), "code_chars": len(code),
                         "code_sha256": hashlib.sha256(code.encode("utf-8")).hexdigest()})
    os.makedirs(OUT, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "split_index.csv"), index=False)
    pd.DataFrame(hashes).to_csv(os.path.join(OUT, "original_files_sha256.csv"), index=False)
    print(f"wrote {len(rows)} rows to data/splits/split_index.csv")


if __name__ == "__main__":
    main()
