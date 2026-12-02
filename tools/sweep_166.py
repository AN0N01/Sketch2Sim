#!/usr/bin/env python3
"""Run trace_wires.py with several flag sets; print per-run totals and (optionally) the nets of chosen photos.
Works on Windows, macOS and Linux. Run from the project root:

    python sweep_166.py
    python sweep_166.py --splits data/splits.csv                          # train circuits only
    python sweep_166.py --splits data/splits.csv --nets C4_D1_P1          # also print nets for matching photos
    python sweep_166.py --tracer tools/trace_wires.py --circuits 166 --splits data/splits.csv

Edit RUNS below to add or remove flag sets."""
import argparse, ast, collections, re, shlex, subprocess, sys
from pathlib import Path

RUNS = [
    "--ink-mode lab --bridge 4",                                # reference: 39/80 on the 10 dev circuits
    "--ink-mode lab --bridge 4 --ink-cap 0.02",                 # ink budget: raise the ink threshold if >2% of the photo is ink
    "--ink-mode lab --bridge 4 --ink-cap 0.03",
    "--ink-mode lab --bridge 4 --ink-cap 0.05",
    "--ink-mode maxlc --bridge 4 --ink-cap 0.03",
]

ap = argparse.ArgumentParser()
ap.add_argument("--tracer", default="tools/trace_wires.py")
ap.add_argument("--root", default="archive")
ap.add_argument("--curated", default="data/curated_v3.csv")
ap.add_argument("--netlists", default="data/netlists")
ap.add_argument("--circuits", nargs="+", default=None, help="default: circuits in --use-splits that have a reference (needs --splits)")
ap.add_argument("--use-splits", nargs="+", default=["train", "dev"], help="split tags to tune on (never test)")
ap.add_argument("--splits", default=None)
ap.add_argument("--only", nargs="+", type=int, default=None, help="run only these run numbers (0-based, as in RUNS)")
ap.add_argument("--fails", action="store_true", help="print one line per mismatching photo")
ap.add_argument("--allow-test", action="store_true", help="include [test] photos (do NOT tune on these)")
ap.add_argument("--nets", nargs="*", default=[], help="photo name fragments (e.g. D2_P1) whose traced/reference nets to print")
a = ap.parse_args()

if a.circuits is None:                                     # default: tune only on non-test circuits that HAVE a reference
    if not a.splits:
        ap.error("pass --splits data/splits.csv (to pick circuits by split) or give --circuits explicitly")
    import pandas as pd
    from pathlib import Path
    c = pd.read_csv(a.curated, keep_default_na=False)
    sp = pd.read_csv(a.splits, keep_default_na=False, dtype=str)
    m = dict(zip(sp["drafter"], sp["split"]))
    cand = sorted(c[c["drafter"].astype(str).map(m).isin(a.use_splits)]["circuit"].astype(str).unique(), key=int)
    nl = Path(a.netlists)
    have = [x for x in cand if (nl / f"circuit_{x}.json").exists() or any(nl.glob(f"circuit_{x}_*.json"))]
    lack = [x for x in cand if x not in have]
    print(f"splits used: {' '.join(a.use_splits)}")
    print("circuits with a reference:", " ".join(have) or "(none)")
    if lack:
        print("circuits WITHOUT a reference (skipped, wire them to use them):", " ".join(lack))
    if not have:
        ap.error("no circuit in those splits has a reference JSON in --netlists. Wire some train/dev circuits first, "
                 "or relabel an already-wired, already-inspected circuit as 'dev' in splits.csv")
    a.circuits = have

for i, flags in enumerate(RUNS):
    if a.only is not None and i not in a.only:
        continue
    cmd = [sys.executable, a.tracer, "--root", a.root, "--curated", a.curated, "--netlists", a.netlists,
           "--circuits", *a.circuits, "--out", f"data/trace_sweep_{i}", "--show"] + shlex.split(flags)
    if a.splits:
        cmd += ["--splits", a.splits] + ([] if a.allow_test else ["--skip-split", "test"])
    p = subprocess.run(cmd, capture_output=True, text=True)
    od = Path(f"data/trace_sweep_{i}"); od.mkdir(parents=True, exist_ok=True)
    (od / "flags.txt").write_text(flags + "\n")              # so each output folder says which settings made it
    print(f"\n== run {i}: {flags}")
    if p.returncode != 0:
        print("   FAILED (exit code", p.returncode, ")")
        print("   " + "\n   ".join((p.stderr or p.stdout).strip().splitlines()[-8:]))
        continue
    skips = collections.defaultdict(set); skipn = collections.Counter()
    pc = collections.defaultdict(lambda: [0, 0, 0, 0, 0])   # circuit -> [photos, ok, missing, recovered, ref nets]
    last = None
    n = ok = miss = extra = ntest = 0
    rec = tot = 0                                          # reference nets recovered exactly (multiset of net signatures)
    cur, show, trc = "", False, None
    for line in p.stdout.splitlines():
        if line.startswith("skip"):
            why = line.split(":", 1)[1].strip() if ":" in line else line
            mm = re.match(r"skip\s+(\S+)\s", line)
            skips[why].add(mm.group(1) if mm else "?"); skipn[why] += 1
        elif line.startswith(("MATCH", "MISMATCH")):
            n += 1; ok += line.startswith("MATCH")
            m = re.search(r"missing terminals (\d+), extra contacts (\d+)", line)
            if m: miss += int(m.group(1)); extra += int(m.group(2))
            ntest += bool(re.search(r"\[\s*test\s*\]", line))
            cm = re.search(r"circuit\s+(\S+)", line)
            last = cm.group(1) if cm else "?"
            pc[last][0] += 1; pc[last][1] += line.startswith("MATCH")
            if m: pc[last][2] += int(m.group(1))
            show = any(x in line for x in a.nets)
            if a.fails and line.startswith("MISMATCH") and not show:
                print("  ", line.strip())
            if show: print("  ", line.strip())
        elif "traced   :" in line:
            trc = line.split(":", 1)[1].strip()
            if show: print("     ", line.strip())
        elif "reference:" in line:
            if trc is not None:
                try:
                    T = collections.Counter(ast.literal_eval(trc)); R = collections.Counter(ast.literal_eval(line.split(":", 1)[1].strip()))
                    rec += sum((T & R).values()); tot += sum(R.values())
                    pc[last][3] += sum((T & R).values()); pc[last][4] += sum(R.values())
                except Exception:
                    pass
            if show: print("     ", line.strip())
            trc = None
        elif line.startswith("MATCH"):
            pass
    tot += 0
    print(f"   TOTAL: {ok}/{n} match | missing terminals {miss} | extra contacts {extra} (patch count, not a quality score)"
          f" | nets recovered in mismatches {rec}/{tot}")
    for why, cs in skips.items():
        print(f"   skipped {skipn[why]} photos (circuits {' '.join(sorted(cs, key=lambda x: (not x.isdigit(), x.zfill(6))))}): {why}")
    if pc:
        print("   per circuit [ok/photos, missing terminals, nets recovered]: " + " | ".join(
            f"{c}: {v[1]}/{v[0]}, {v[2]}, {v[3]}/{v[4]}" for c, v in sorted(pc.items(), key=lambda kv: (not kv[0].isdigit(), kv[0].zfill(6)))))
    if n == 0:
        print("   no photos were traced. The skip reasons above say why "
              "('no reference JSON' = that circuit has no hand-wired reference in --netlists).")
    if ntest:
        print(f"   WARNING: {ntest} rows are [test] photos. Do not tune on them.")
