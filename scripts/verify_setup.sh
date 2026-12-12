# Ana Baramashvili
#!/usr/bin/env bash
# Day-one environment check. Run this before anything else.
#
# Works anywhere the team runs: VERNE, Colab, or a laptop. Everything is
# derived from CS553_PROJECT, the same variable harness.py and
# scaffoldgen.data read, so this checks the paths your code will really use
# rather than a machine-specific guess.
#
#   CS553_PROJECT=/content/drive/MyDrive/CS553_Project bash scripts/verify_setup.sh
set -u

REPO="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)"
PROJECT="${CS553_PROJECT:-$HOME/CS553_Project}"

# Pick an interpreter that actually runs. Plain Debian/Ubuntu has only
# python3, so hard-coding "python" made every check below report "not
# installed" on a machine where everything was fine. Windows has the opposite
# trap: a "python3" that is the Microsoft Store stub and exits without doing
# anything -- so each candidate is tested, not just looked up.
PY="${PYTHON:-}"
if [ -z "$PY" ]; then
  for candidate in python3 python; do
    if command -v "$candidate" >/dev/null 2>&1 && "$candidate" -c "import sys" >/dev/null 2>&1; then
      PY="$candidate"
      break
    fi
  done
fi
if [ -z "$PY" ]; then
  echo "No working python found on PATH (tried python3, python)."
  echo "Activate your environment first, or set PYTHON=/path/to/python."
  exit 1
fi

echo "=== paths ==="
echo "  repo            $REPO"
echo "  CS553_PROJECT   $PROJECT${CS553_PROJECT:+}"
if [ -z "${CS553_PROJECT:-}" ]; then
  echo "  NOTE: CS553_PROJECT is not set, so the default above is being used."
  echo "        Set it before 'import harness' or every path will be wrong."
fi
echo

echo "=== GPU ==="
nvidia-smi --query-gpu=name,memory.total --format=csv 2>/dev/null || echo "NO GPU VISIBLE"
echo

echo "=== python / torch ==="
echo "  interpreter     $(command -v "$PY")"
"$PY" -c "import sys; print('  python         ', sys.version.split()[0])"
"$PY" -c "import torch; print('  torch          ', torch.__version__, 'cuda', torch.cuda.is_available())" 2>&1 | tail -1
echo

echo "=== project libs ==="
for p in rdkit sklearn pandas numpy torch_geometric ogb transformers; do
  "$PY" -c "import $p" 2>/dev/null && echo "  OK   $p" || echo "  --   $p (not installed)"
done
echo

echo "=== shared data ==="
# Check the files the team actually shares, and do NOT download anything.
# The old version called PygGraphPropPredDataset with root=SCAFFOLDGEN_DATA,
# which downloads a second copy of OGB straight into the shared folder when
# the path is even slightly wrong -- the exact thing scaffoldgen.data now
# refuses to do.
CS553_PROJECT="$PROJECT" REPO="$REPO" "$PY" - <<'PY' 2>&1
import os
import sys

sys.path.insert(0, os.environ["REPO"])
try:
    from scaffoldgen import data as D
except Exception as exc:  # pragma: no cover - import problems are the point
    print(f"  cannot import scaffoldgen.data: {type(exc).__name__}: {exc}")
    raise SystemExit(1)

paths = D.configure()
for key, value in paths.items():
    print(f"  {'ok     ' if os.path.isdir(value) else 'MISSING'} {key:8s} {value}")

missing = 0
for ds in D.DATASETS:
    bits = []
    for label, path in (("mapping", D.mapping_path(ds)),
                        ("fingerprints", D.fingerprint_path(ds))):
        ok = os.path.exists(path)
        missing += 0 if ok else 1
        bits.append(f"{label}={'ok' if ok else 'MISSING'}")
    n_splits = sum(
        os.path.exists(D.split_path(ds, split, seed))
        for split in ("random", "scaffold") for seed in (0, 1, 2)
    )
    missing += 6 - n_splits
    bits.append(f"splits={n_splits}/6")
    print(f"  {ds:8s} " + "  ".join(bits))

print("  all shared data present" if missing == 0
      else f"  {missing} shared file(s) missing -- check CS553_PROJECT")
PY
echo

echo "=== harness output folders ==="
for d in results predictions analysis; do
  p="$PROJECT/$d"
  if [ -d "$p" ]; then
    echo "  ok      $d/ ($(ls "$p" 2>/dev/null | wc -l) files)"
  else
    echo "  MISSING $d/  -- harness creates it on first write"
  fi
done
echo

echo "=== disk space on the project volume ==="
df -h "$PROJECT" 2>/dev/null | tail -1 || echo "  cannot stat $PROJECT"
