#!/usr/bin/env python3
"""Failure analysis tables for the report.

  python tools/failure_table.py --pipeline data/final_pipeline/pipeline_results.csv ^
      --trace data/final_trace/trace_results.csv --dev-seen 166 --out data/report

Inputs
  --pipeline  pipeline_results.csv from eval_pipeline.py (detector -> tracer, no ground-truth boxes)
  --trace     trace_results.csv from trace_wires.py (ground-truth boxes: the tracer's upper bound)      [optional]
  --dev-seen  circuits that were inspected during development (e.g. 166); they are starred and left out of the 'clean' row

Outputs in --out
  failure_table.md       tables 1-4 below, ready to paste into the report
  per_circuit.csv, detection_by_class.csv, confusions.csv
  failure_causes.csv     one row per failed photo with an automatic hint and an empty 'cause' column. Fill it in by looking at the
                         overlays (a minute per photo), rerun, and table 4 counts the causes. Existing causes are kept on rerun.

Table 1  per circuit: pipeline ok / lost at detection / lost at tracing, and ground-truth-box tracing ok
Table 2  detection by class (count-based per photo: correct, missed, spurious, recall, precision)
Table 3  likely confusions (a missed part paired with a spurious part of another class in the same photo; heuristic)
Table 4  causes of failure, from your labels in failure_causes.csv
"""
import argparse, collections
from pathlib import Path
import pandas as pd

CAUSES = ("detector: missed part | detector: wrong class | detector: spurious part | tracing: ruled/grid paper merged nets | "
          "tracing: faint or broken stroke | tracing: text touching wire | tracing: crossing or junction | tracing: shadow | "
          "tracing: terminal on wrong blob | tracing: symbol connects away from its box ends | other")


def parse_counts(s):
    out = collections.Counter()
    for item in str(s).split(";"):
        if ":" in item:
            k, v = item.rsplit(":", 1)
            out[k.strip()] += int(v)
    return out


def _cell(v):
    if isinstance(v, float):
        if v != v:
            return ""
        return str(int(v)) if v.is_integer() else f"{v:.2f}"
    return str(v)


def md(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(_cell(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pipeline", required=True)
    ap.add_argument("--trace")
    ap.add_argument("--dev-seen", nargs="*", default=[], help="circuits inspected during development (starred, excluded from 'clean')")
    ap.add_argument("--split", default=None, help="keep only rows with this split tag (e.g. test)")
    ap.add_argument("--out", default="data/report")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    seen = set(map(str, a.dev_seen))

    P = pd.read_csv(a.pipeline, keep_default_na=False, dtype={"circuit": str})
    T = pd.read_csv(a.trace, keep_default_na=False, dtype={"circuit": str}) if a.trace else None
    if a.split:
        P = P[P["split"] == a.split]
        if T is not None:
            T = T[T["split"] == a.split]
    tag = lambda c: f"{c}*" if str(c) in seen else str(c)

    # ---- table 1: per circuit
    rows = []
    for c, g in P.groupby("circuit", sort=False):
        r = {"circuit": tag(c), "photos": len(g), "pipeline ok": int((g.stage == "ok").sum()),
             "lost at detection": int((g.stage == "detection").sum()), "lost at tracing": int((g.stage == "tracing").sum())}
        if T is not None:
            t = T[T.circuit == c]
            r["GT-box tracing ok"] = f"{int(t['match'].astype(str).str.lower().eq('true').sum())}/{len(t)}" if len(t) else "-"
            r["median ink %"] = float(pd.to_numeric(t["ink_pct"]).median()) if len(t) else float("nan")
        rows.append(r)
    per = pd.DataFrame(rows)

    def total(label, mask):
        g = P[mask]
        r = {"circuit": label, "photos": len(g), "pipeline ok": int((g.stage == "ok").sum()),
             "lost at detection": int((g.stage == "detection").sum()), "lost at tracing": int((g.stage == "tracing").sum())}
        if T is not None:
            tm = T.circuit.isin(set(g.circuit))
            if seen:
                tm = tm & (~T.circuit.isin(seen)) if "clean" in label else tm
            t = T[tm]
            r["GT-box tracing ok"] = f"{int(t['match'].astype(str).str.lower().eq('true').sum())}/{len(t)}"
            r["median ink %"] = float(pd.to_numeric(t["ink_pct"]).median()) if len(t) else float("nan")
        return r
    extra = [total("all", P.circuit.notna())]
    if seen:
        extra.append(total("clean (excl. *)", ~P.circuit.isin(seen)))
    per = pd.concat([per, pd.DataFrame(extra)], ignore_index=True)
    per.to_csv(out / "per_circuit.csv", index=False)

    # ---- table 2 & 3: detection by class, confusions
    cls = collections.defaultdict(lambda: collections.Counter())
    conf = collections.Counter()
    for _, r in P.iterrows():
        det, exp = parse_counts(r["detected"]), parse_counts(r["expected"])
        miss, spur = collections.Counter(), collections.Counter()
        for k in set(det) | set(exp):
            cls[k]["expected"] += exp[k]; cls[k]["detected"] += det[k]
            cls[k]["correct"] += min(det[k], exp[k])
            if exp[k] > det[k]: miss[k] = exp[k] - det[k]
            if det[k] > exp[k]: spur[k] = det[k] - exp[k]
        for k in list(miss):
            for j in list(spur):
                n = min(miss[k], spur[j])
                if n > 0:
                    conf[(k, j)] += n; miss[k] -= n; spur[j] -= n
        for k, n in miss.items():
            if n: conf[(k, "(not detected)")] += n
        for j, n in spur.items():
            if n: conf[("(nothing there)", j)] += n
    drows = []
    for k, c in sorted(cls.items()):
        drows.append({"class": k, "expected": c["expected"], "correct": c["correct"], "missed": c["expected"] - c["correct"],
                      "spurious": c["detected"] - c["correct"],
                      "recall": c["correct"] / c["expected"] if c["expected"] else float("nan"),
                      "precision": c["correct"] / c["detected"] if c["detected"] else float("nan")})
    D = pd.DataFrame(drows); D.to_csv(out / "detection_by_class.csv", index=False)
    C = pd.DataFrame([{"expected": k[0], "detected as": k[1], "count": n} for k, n in conf.most_common()])
    C.to_csv(out / "confusions.csv", index=False)

    # ---- causes template (kept across reruns)
    cf = out / "failure_causes.csv"
    old = pd.read_csv(cf, keep_default_na=False, dtype=str) if cf.exists() else pd.DataFrame(columns=["run", "image", "circuit", "stage", "auto_hint", "cause", "notes"])
    known = {(r.run, r.image) for r in old.itertuples()}
    new = []
    for _, r in P[P.stage != "ok"].iterrows():
        if ("pipeline", r["image"]) in known: continue
        if r["stage"] == "detection":
            det, exp = parse_counts(r["detected"]), parse_counts(r["expected"])
            bits = [f"missed {k}:{exp[k]-det[k]}" for k in exp if exp[k] > det[k]] + [f"extra {k}:{det[k]-exp[k]}" for k in det if det[k] > exp[k]]
            hint = "; ".join(bits)
        else:
            hint = f"terminals missing {r['missing_terminals']}, extra contacts {r['extra_contacts']}"
        new.append({"run": "pipeline", "image": r["image"], "circuit": r["circuit"], "stage": r["stage"], "auto_hint": hint, "cause": "", "notes": ""})
    if T is not None:
        for _, r in T[T["match"].astype(str).str.lower() != "true"].iterrows():
            if ("oracle", r["image"]) in known: continue
            ink = float(r["ink_pct"]); hint = f"ink {ink}%" + (" (over-inked)" if ink > 15 else "")
            if int(r["missing_terminals"]) > 0: hint += f", terminals missing {r['missing_terminals']}"
            new.append({"run": "oracle", "image": r["image"], "circuit": r["circuit"], "stage": "tracing", "auto_hint": hint, "cause": "", "notes": ""})
    allc = pd.concat([old, pd.DataFrame(new)], ignore_index=True) if new else old
    allc.to_csv(cf, index=False)
    lab = allc[allc["cause"].str.strip() != ""]
    if len(lab):
        K = lab.groupby(["cause", "run"]).size().unstack(fill_value=0).reset_index()
        K["total"] = K.drop(columns="cause").sum(axis=1)
        K = K.sort_values("total", ascending=False)
    else:
        K = None

    # ---- write markdown
    parts = ["## Table 1. Outcome per circuit\n", md(per), "\n`*` = inspected during development, left out of the clean row. "
             "'GT-box tracing' uses the dataset's boxes (the tracer's upper bound); 'pipeline' uses the detector.\n",
             "\n## Table 2. Detection by class (count-based per photo)\n", md(D),
             "\nCounts are compared per photo, not per box, so this approximates precision and recall; mAP comes from the detector's own evaluation.\n",
             "\n## Table 3. Likely confusions (heuristic: a missed part paired with a spurious one in the same photo)\n", md(C) if len(C) else "(none)",
             "\n\n## Table 4. Causes of failure (from failure_causes.csv)\n"]
    if K is None:
        parts.append(f"No causes labelled yet. Open `{cf}`, look at the overlay for each row, and fill the `cause` column. Suggested labels: {CAUSES}.")
    else:
        parts.append(md(K))
        unl = int((allc["cause"].str.strip() == "").sum())
        if unl: parts.append(f"\n{unl} failures are still unlabelled.")
    text = "\n".join(parts)
    (out / "failure_table.md").write_text(text, encoding="utf-8")
    print(text)
    print(f"\nwrote {out}/failure_table.md, per_circuit.csv, detection_by_class.csv, confusions.csv, failure_causes.csv")


if __name__ == "__main__":
    main()
