#!/usr/bin/env python3
"""End-to-end evaluation: photo -> YOLO detector -> wire tracer -> netlist graph, scored against your reference.

  python tools/eval_pipeline.py --model models/baseline_v2.pt --root archive --curated data/curated_v3.csv \
      --netlists data/netlists --circuits 363 364 367 371 --out data/pipeline --splits data/splits.csv

Unlike trace_wires.py, NO ground-truth boxes are used: components come from the detector. The dataset XML is only
used to find the image file (and, with --oracle-aux, to blank out text / measurement symbols, which the detector
does not find; leave that flag off for the honest number).

Every photo gets a failure stage:
  ok         the traced netlist matches the reference
  detection  the detected set of parts differs from the reference (missed, extra, or wrong-class parts)
  tracing    the parts are right but the connections are wrong
For the comparison, battery and DC source count as one 'source', LED and diode as one 'diode', lamp as 'resistor'
(they are interchangeable in the netlist). Polarity is not compared. strict_types_ok reports exact class agreement.
Outputs: <out>/pipeline_results.csv, <out>/overlays/*.png.  Needs cghd_tools, draft_netlists, trace_wires in the same folder.
"""
import argparse, collections
from pathlib import Path
import numpy as np
import pandas as pd
from cghd_tools import parse_xml, image_for
from draft_netlists import xml_path
import trace_wires as tw

CANON = {"voltage.battery": "source", "voltage.dc": "source", "diode.light_emitting": "diode", "diode": "diode", "lamp": "resistor"}


def canon(t):
    return CANON.get(t, t)


def get_detections(model, rgb, conf, path=None):
    r = model.predict(rgb[:, :, ::-1].copy(), imgsz=1024, conf=conf, iou=0.5, agnostic_nms=True, verbose=False)[0]
    out = []
    for b, c, s in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int), r.boxes.conf.cpu().numpy()):
        out.append({"name": model.names[int(c)], "xmin": float(b[0]), "ymin": float(b[1]),
                    "xmax": float(b[2]), "ymax": float(b[3]), "conf": float(s)})
    return out


def graphs(results, ref):
    types_t = {i: canon(r["type"]) for i, r in enumerate(results)}
    terms_t = {i: r["terms"] for i, r in enumerate(results)}
    types_r = {c["id"]: canon(c["type"]) for c in ref["components"]}
    terms_r = {c["id"]: [str(n) for n in c["nodes"]] for c in ref["components"]}
    return tw.build_graph(types_t, terms_t), tw.build_graph(types_r, terms_r), types_t, types_r


def fmt(counter):
    return ";".join(f"{k}:{v}" for k, v in sorted(counter.items()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="path to best.pt, or 'none' (only for testing with a patched detector)")
    ap.add_argument("--root", required=True)
    ap.add_argument("--curated", required=True)
    ap.add_argument("--netlists", default="data/netlists")
    ap.add_argument("--circuits", nargs="+", required=True)
    ap.add_argument("--out", default="data/pipeline")
    ap.add_argument("--splits")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--oracle-aux", action="store_true", help="cheat: blank GT text/probe boxes (diagnosis only)")
    ap.add_argument("--mode", choices=["flat", "adaptive"], default="flat")
    ap.add_argument("--thr", type=float, default=0.75)
    ap.add_argument("--bg", type=int, default=31)
    ap.add_argument("--weak", type=float, default=0.0)
    ap.add_argument("--caps", default="resistor")
    ap.add_argument("--bridge", type=int, default=0)
    ap.add_argument("--ring", type=int, default=10)
    ap.add_argument("--pad", type=int, default=3)
    ap.add_argument("--block", type=int, default=41)
    ap.add_argument("--c", type=float, default=15)
    ap.add_argument("--skip-split", default=None, help="skip photos whose split tag equals this (use --skip-split test while tuning)")
    ap.add_argument("--max-side", type=int, default=1600)
    ap.add_argument("--open", type=int, default=0, help="drop strokes thinner than this many px (try 3 or 5)")
    ap.add_argument("--text-mode", choices=["hybrid", "inside", "box"], default="hybrid")
    ap.add_argument("--text-frac", type=float, default=0.6)
    ap.add_argument("--speck", type=float, default=0.2)
    ap.add_argument("--reach", type=int, default=0, help="widen an empty end cap up to this many px (try 60)")
    ap.add_argument("--ink-mode", choices=["gray", "chroma", "lab", "maxlc"], default="gray")
    ap.add_argument("--ink-thr", type=float, default=None)
    ap.add_argument("--ink-cap", type=float, default=0.0)
    ap.add_argument("--dmin", type=float, default=0.0, help="shadow guard: min gray-level contrast (try 30)")
    ap.add_argument("--dark-frac", type=float, default=0.0, help="shadow guard: ignore regions darker than this fraction of the page (try 0.5)")
    tw.apply_config(ap)
    a = ap.parse_args()

    model = None
    if a.model != "none":
        from ultralytics import YOLO
        model = YOLO(a.model)
    cur = pd.read_csv(a.curated, keep_default_na=False)
    cur = cur[cur["circuit"].astype(str).isin(a.circuits)]
    split = {}
    if a.splits:
        sp = pd.read_csv(a.splits, keep_default_na=False, dtype=str)
        split = dict(zip(sp["drafter"], sp["split"]))
    out = Path(a.out)
    (out / "overlays").mkdir(parents=True, exist_ok=True)
    tw.save_used_config(a, out)

    rows = []
    for _, r in cur.iterrows():
        img_name, drafter, circuit = r["image"], str(r["drafter"]), str(r["circuit"])
        tag = split.get(drafter, "?")
        if a.skip_split and tag == a.skip_split:
            continue
        ref, ref_name = tw.pick_reference(a.netlists, circuit, img_name)
        if ref is None:
            print(f"skip {circuit} {img_name}: {ref_name}"); continue
        xp = xml_path(a.root, drafter, img_name)
        if not xp.exists():
            print(f"skip {img_name}: XML not found (needed only to locate the image)"); continue
        fname, _, objs = parse_xml(xp)
        path = image_for(xp, fname)
        rgb, gray, s = tw.load_image(path, a.max_side, a.ink_mode, a.ink_thr, a.ink_cap)
        dets = get_detections(model, rgb, a.conf, path)
        aux = []
        if a.oracle_aux:
            aux = [{**o, "xmin": o["xmin"] * s, "ymin": o["ymin"] * s, "xmax": o["xmax"] * s, "ymax": o["ymax"] * s}
                   for o in objs if o["name"] == "text" or o["name"].split(".")[0] in ("probe", "explanatory")]
        results, blob, nb, wires = tw.trace(gray, dets, aux, 1.0, a.block, a.c, a.pad, a.ring, bridge=a.bridge,
                                            mode=a.mode, thr=a.thr, bg=a.bg, weak=a.weak, cap_types=tuple(a.caps.split(",")),
                                            opening=a.open, text_mode=a.text_mode, speck=a.speck, reach=a.reach, dmin=a.dmin, dark_frac=a.dark_frac, text_frac=a.text_frac)
        G1, G2, types_t, types_r = graphs(results, ref)
        det_c, exp_c = collections.Counter(types_t.values()), collections.Counter(types_r.values())
        strict_det = collections.Counter(d["name"] for d in dets)
        strict_exp = collections.Counter(c["type"] for c in ref["components"])
        if det_c != exp_c:
            stage = "detection"
        elif not tw.same(G1, G2):
            stage = "tracing"
        else:
            stage = "ok"
        header = f"{stage.upper()}  circuit {circuit} {img_name} [{tag}]"
        tw.overlay(rgb, blob, nb, results, header, out / "overlays" / f"{Path(img_name).stem}_{drafter}.png")
        rows.append({"image": img_name, "drafter": drafter, "circuit": circuit, "split": tag, "stage": stage,
                     "strict_types_ok": strict_det == strict_exp, "detected": fmt(det_c), "expected": fmt(exp_c),
                     "missing_terminals": sum(x["missing"] for x in results), "extra_contacts": sum(x["extra"] for x in results)})
        note = "" if stage == "ok" else (f"   detected {fmt(det_c)}  expected {fmt(exp_c)}" if stage == "detection" else
                                         f"   missing terminals {rows[-1]['missing_terminals']}, extra contacts {rows[-1]['extra_contacts']}")
        print(f"{stage:9s} [{tag:>5s}] circuit {circuit:>4s} {img_name}{note}")

    if not rows:
        print("nothing evaluated"); return
    df = pd.DataFrame(rows)
    df.to_csv(out / "pipeline_results.csv", index=False)
    print("\nper circuit (ok / photos; detection failures; tracing failures):")
    for (circ, tg), g in df.groupby(["circuit", "split"]):
        print(f"  circuit {circ:>4s} [{tg:>5s}]  {int((g.stage == 'ok').sum())}/{len(g)}   "
              f"detection {int((g.stage == 'detection').sum())}   tracing {int((g.stage == 'tracing').sum())}")
    n = len(df)
    print(f"\noverall: {int((df.stage == 'ok').sum())}/{n} photos give the reference netlist "
          f"({int((df.stage == 'detection').sum())} lost at detection, {int((df.stage == 'tracing').sum())} at tracing)")
    print(f"strict class agreement of detected parts: {int(df.strict_types_ok.sum())}/{n}")
    if a.oracle_aux:
        print("NOTE: --oracle-aux was used (ground-truth text/probe boxes blanked). Do not report this as the pipeline number.")
    if (df["split"] == "test").any():
        print("NOTE: rows tagged [test] are test circuits. Evaluate them once with frozen settings.")


if __name__ == "__main__":
    main()
