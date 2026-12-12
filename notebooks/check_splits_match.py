#!/usr/bin/env python
# Ana Mkervalishvili
"""
Check that the split files I trained on are IDENTICAL to the official ones on the shared Drive.

I built mine by running Ana B.'s `python -m scaffoldgen.data`, which is deterministic, so they should match.
This proves it before the results are handed in (README rule: never use a private split).

Usage:
    python check_splits_match.py --drive /path/to/downloaded/CS553_Project/data/splits
"""
import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mine", default="/home/jovyan/scaffoldgen/splits")
    ap.add_argument("--drive", required=True, help="folder with the official split files from the shared Drive")
    a = ap.parse_args()

    bad = checked = 0
    for ds in ("bace", "bbbp", "molhiv"):
        for split in ("random", "scaffold"):
            for seed in (0, 1, 2):
                name = f"{ds}_{split}_seed{seed}.json"
                m, d = Path(a.mine) / name, Path(a.drive) / name
                if not m.exists() or not d.exists():
                    print(f"MISSING  {name}  (mine: {m.exists()}, drive: {d.exists()})")
                    bad += 1
                    continue
                rm, rd = json.loads(m.read_text()), json.loads(d.read_text())
                same = all(sorted(rm[k]) == sorted(rd[k]) for k in ("train", "valid", "test"))
                checked += 1
                if not same:
                    bad += 1
                print(f"{'OK     ' if same else 'DIFFERENT'}  {name}")
    print(f"\n{checked} files compared, {bad} problem(s).")
    print("ALL SPLITS MATCH THE OFFICIAL FILES." if bad == 0 else "DO NOT hand in results until this is resolved.")


if __name__ == "__main__":
    main()
