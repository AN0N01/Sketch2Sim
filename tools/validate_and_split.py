#!/usr/bin/env python3
"""Validate the curated image list against manifest.csv and assign WHOLE drafters to splits.

  python validate_and_split.py --curated curated.xlsx --manifest manifest.csv \
      --targets resistor voltage.dc diode.light_emitting switch gnd --max-components 10

Curated columns expected: image, drafter, num_components, notes
Outputs (in --out-dir): validation_report.csv, curated_clean.csv, splits.csv
"""
import argparse, random, re
from pathlib import Path
import pandas as pd

FNAME_RE = re.compile(r"C-?(\d+)_D(-?\d+)_P(\d+)")


def load_table(path):
    p = str(path).lower()
    df = pd.read_excel(path) if p.endswith((".xlsx", ".xls")) else pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    return df


def norm_drafter(s):
    return pd.to_numeric(s).astype(int).astype(str)  # handles -1 stored as -1, -1.0 or text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--curated", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--targets", nargs="*", default=[], help="allowed component classes")
    ap.add_argument("--max-components", type=int, default=10)
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default=".")
    a = ap.parse_args()
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)

    cur = load_table(a.curated)
    cur["image"] = cur["image"].astype(str).str.strip()
    cur["drafter"] = norm_drafter(cur["drafter"])
    parsed = cur["image"].str.extract(FNAME_RE)
    cur["circuit"], cur["fname_drafter"], cur["picture"] = parsed[0], parsed[1], parsed[2]

    man = load_table(a.manifest)
    man["drafter"] = norm_drafter(man["drafter"])
    man["file"] = man["image"].map(lambda p: Path(str(p)).name)
    man = man.rename(columns={"image": "image_path", "n_components": "n_components_manifest",
                              "classes": "classes_manifest"})

    m = cur.merge(man[["drafter", "file", "image_path", "n_components_manifest",
                       "classes_manifest", "drafter_mismatch"]],
                  left_on=["drafter", "image"], right_on=["drafter", "file"],
                  how="left", indicator=True)

    # ---- checks ----
    issues = []
    def flag(mask, text):
        for i in m.index[mask]:
            issues.append({"image": m.at[i, "image"], "drafter": m.at[i, "drafter"], "issue": text})

    flag(m["_merge"] == "left_only", "not found in manifest (check drafter/filename)")
    found = m["_merge"] == "both"
    flag(cur.duplicated(["drafter", "image"], keep="first").values, "duplicate row")
    flag(found & (m["num_components"] != m["n_components_manifest"]),
         "num_components differs from annotation count")
    flag(found & (m["n_components_manifest"] > a.max_components), f"more than {a.max_components} components")
    flag(found & (m["n_components_manifest"] == 0), "no component annotations")
    if a.targets:
        allowed = set(a.targets)
        def off_target(s):
            return isinstance(s, str) and bool(s) and not set(s.split(";")) <= allowed
        flag(found & m["classes_manifest"].map(off_target), "has classes outside target list")
        flag(found & m["classes_manifest"].map(lambda s: not isinstance(s, str) or not s),
             "no classes found")

    # ---- diagnostics: explain the flags ----
    if a.targets:
        from collections import Counter
        offenders = Counter()
        for s in m.loc[found, "classes_manifest"].dropna():
            offenders.update(c for c in set(s.split(";")) if c and c not in allowed)
        print("\nOff-target classes (number of curated images containing each):")
        for c, n in offenders.most_common(15):
            print(f"  {c}: {n}")
    nf = m[m["_merge"] == "left_only"]
    if len(nf):
        where = man.groupby("file")["drafter"].apply(lambda s: sorted(set(s)))
        print("\nNot found (image, drafter in Excel, drafters that actually have that filename):")
        for _, r in nf.head(15).iterrows():
            print(" ", r["image"], r["drafter"], where.get(r["image"], "NOT IN DATASET"))
    mm = m[found & (m["num_components"] != m["n_components_manifest"])]
    if len(mm):
        print("\nCount mismatches (image, Excel count, annotation count):")
        for _, r in mm.head(10).iterrows():
            print(" ", r["image"], r["num_components"], r["n_components_manifest"])
    print()

    rep = pd.DataFrame(issues, columns=["image", "drafter", "issue"])
    rep.to_csv(out / "validation_report.csv", index=False)
    bad = set(zip(rep["drafter"], rep["image"]))
    clean = m[[(d, i) not in bad for d, i in zip(m["drafter"], m["image"])]].copy()

    print(f"curated rows: {len(cur)}   clean rows: {len(clean)}   rows with issues: {len(bad)}")
    if len(rep):
        print(rep["issue"].value_counts().to_string())
    print(f"drafter-vs-filename mismatches among clean rows: {int(clean['drafter_mismatch'].fillna(False).astype(bool).sum())}")
    print(f"distinct circuits (clean): {clean['circuit'].nunique()}   drafters: {clean['drafter'].nunique()}")
    per = clean.groupby("drafter").agg(images=("image", "count"), circuits=("circuit", "nunique"))
    print(per.to_string())

    # ---- whole-drafter split among curated drafters ----
    counts = per["images"].to_dict()
    drafters = sorted(counts)
    random.Random(a.seed).shuffle(drafters)
    total = sum(counts.values())
    test_t, val_t = a.test_frac * total, a.val_frac * total
    assign, n_test, n_val = {}, 0, 0
    for d in drafters:
        if n_test < test_t:
            assign[d], n_test = "test", n_test + counts[d]
        elif n_val < val_t:
            assign[d], n_val = "val", n_val + counts[d]
        else:
            assign[d] = "train"

    # every drafter in the dataset gets a split; drafters not in the curated set default to train
    rows = []
    for d in sorted(man["drafter"].unique(), key=int):
        rows.append({"drafter": d, "split": assign.get(d, "train"),
                     "curated_images": counts.get(d, 0), "in_curated_set": d in counts})
    sp = pd.DataFrame(rows)
    sp.to_csv(out / "splits.csv", index=False)
    clean["split"] = clean["drafter"].map(assign)
    clean[["image", "drafter", "circuit", "picture", "num_components", "split", "image_path", "notes"]] \
        .to_csv(out / "curated_clean.csv", index=False)

    print("\ncurated images per split:")
    print(clean["split"].value_counts().to_string())
    print(f"\nwrote {out}/validation_report.csv, curated_clean.csv, splits.csv")


if __name__ == "__main__":
    main()
