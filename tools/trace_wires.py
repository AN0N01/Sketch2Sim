#!/usr/bin/env python3
"""Wire tracer v1 (classical). Uses GROUND-TRUTH component boxes from the CGHD XMLs, finds which component
terminals share a wire, and compares the resulting netlist graph with your hand-wired reference.

  python tools/trace_wires.py --root archive --curated data/curated_v3.csv --netlists data/netlists \
      --circuits 166 --out data/trace --splits data/splits.csv

How it works
  1. Photo -> grayscale -> divide by the estimated paper brightness -> ink = clearly darker than the paper
     (ruled-paper lines are only slightly darker, so they drop out). --mode adaptive keeps the old local-contrast method.
  2. Component boxes (and text boxes) are blanked out of the ink mask. What remains is wire.
  3. Connected blobs of wire = candidate nodes (strokes that touch are one node: junction dots, corners ...).
  4. Resistors (see --caps) are examined only in two end caps at the ends of their long axis, one terminal per end.
     All other parts, and ground symbols, use a ring around the box and keep the two patches farthest apart.
  5. The traced netlist is compared with the reference as a graph (components typed, nets as nodes,
     ground symbols merged), so component ids do not need to match. Polarity (+/-, a/k) is NOT compared in v1.

v2 changes (--text-mode and --speck are ON by default; pass `--text-mode box --speck 0` to reproduce v1 exactly):
  --text-mode hybrid (default)  a text/probe box removes ink components with >= --text-frac (0.6) of their pixels inside it, so
                                handwriting that bleeds past the box goes but a wire under a label or an ammeter circle stays
                                ('inside' = only fully-inside ink; 'box' = v1, blank the rectangle, which cuts wires)
  --speck 0.2 (default)         ring rule ignores contact patches whose wire blob is < 0.2 x the biggest candidate blob
                                (stray specks no longer win the 'farthest pair' choice)
  --reach N                     if an end cap is empty, widen it outward up to N px (try 60)
  --config FILE.json            frozen settings (see config/frozen.json); command-line options override it
  --ink-cap F                   ink budget: raise the ink threshold until at most this fraction of the photo is ink (0.02-0.05)
  --ink-mode chroma|lab|maxlc   colour-aware ink detection (see ink_image); gray = v1. --ink-thr T sets its strength threshold.
  --dmin D / --dark-frac F      shadow guards: absolute-contrast floor / ignore regions much darker than the page (try 30 / 0.5)
  --open K                      morphological opening with a KxK kernel before blob filtering: drops strokes thinner than K px
                                (ruled-paper lines). Try 3, then 5. Off by default

Known limits (report them as failure categories): wires crossing WITHOUT a dot are merged (touching ink),
ruled or grid paper joins everything, broken strokes split a wire, text touching a wire.
Outputs: <out>/overlays/*.png (blobs coloured, boxes, contacts), <out>/trace_results.csv.
Needs cghd_tools.py and draft_netlists.py in the same folder, plus: pip install networkx opencv-python
"""
import argparse, collections, itertools, json, math
from pathlib import Path
import cv2
import networkx as nx
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from cghd_tools import parse_xml, image_for
from draft_netlists import is_component, key_for, xml_path


INK_T = {"chroma": 6.0, "lab": 12.0, "maxlc": 18.0}          # default strength at which a pixel counts as ink


def ink_image(rgb, mode="gray", T=None, cap=0.0):
    """Single-channel 'paper = 255, ink = dark' image that the rest of the tracer thresholds as before.
    gray   : plain luminance (v1)
    chroma : how far the pixel's COLOUR is from the local paper colour (Lab a,b). Finds pale coloured pens on ruled paper
             (ruled lines are neutral grey, so they do not respond)
    lab    : full Lab distance from the local paper colour (luminance + colour). Finds faint grey pencil, but also ruled lines
    maxlc  : max(luminance drop, 2 x colour shift)
    With the default --thr 0.75 a pixel is ink when its strength exceeds T (--ink-thr; defaults 6 / 12 / 18)."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if mode == "gray":
        return gray
    lab8 = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    small = cv2.resize(lab8, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    med = cv2.resize(cv2.medianBlur(small, 21), (lab8.shape[1], lab8.shape[0]), interpolation=cv2.INTER_LINEAR)
    lab, pap = lab8.astype(np.float32), med.astype(np.float32)   # local paper colour: strokes are thin, so a big median is paper
    dL = np.maximum(pap[..., 0] - lab[..., 0], 0)                # only darker-than-paper counts
    chroma = np.hypot(pap[..., 1] - lab[..., 1], pap[..., 2] - lab[..., 2])
    S = {"chroma": chroma, "lab": np.hypot(dL, chroma), "maxlc": np.maximum(dL, 2 * chroma)}[mode]
    T = T or INK_T[mode]
    if cap and cap > 0:                                          # ink budget: if too much of the photo counts as ink (ruled paper,
        T0 = T                                                   # shadow, dark background) raise the bar until it fits
        while float((S > T).mean()) > cap and T < 8 * T0:
            T *= 1.15
    return (255 * (1 - np.clip(S / (4 * T), 0, 1))).astype(np.uint8)


def load_image(path, max_side=1600, ink_mode="gray", ink_thr=None, ink_cap=0.0):
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    W, H = im.size
    s = min(1.0, max_side / max(W, H))
    if s < 1:
        im = im.resize((round(W * s), round(H * s)), Image.LANCZOS)
    rgb = np.array(im)
    return rgb, ink_image(rgb, ink_mode, ink_thr, ink_cap), s


TRACER_KEYS = ["mode", "thr", "bg", "weak", "caps", "bridge", "ring", "pad", "block", "c", "max_side", "open", "text_mode",
               "text_frac", "speck", "reach", "dmin", "dark_frac", "ink_mode", "ink_thr", "ink_cap"]


def apply_config(ap):
    """--config FILE.json sets the defaults of every option it names (keys = option names with '-' as '_').
    Anything given on the command line still wins. Keys starting with '_' are comments."""
    import sys
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config")
    known, _ = pre.parse_known_args(sys.argv[1:])
    ap.add_argument("--config", default=None, help="JSON file of frozen settings (see config/frozen.json)")
    if known.config:
        cfg = {k: v for k, v in json.loads(Path(known.config).read_text()).items() if not k.startswith("_")}
        bad = sorted(set(cfg) - {act.dest for act in ap._actions})
        if bad:
            ap.error(f"unknown key(s) in {known.config}: {bad}")
        ap.set_defaults(**cfg)


def save_used_config(a, out):
    """Write the tracer settings that were actually used next to the results (for the report / reproducibility)."""
    cfg = {k: getattr(a, k) for k in TRACER_KEYS if hasattr(a, k)}
    cfg["_config_file"] = getattr(a, "config", None)
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / "used_config.json").write_text(json.dumps(cfg, indent=2))


def ink_mask(gray, block=41, c=15, min_area=25, bridge=0, mode="flat", thr=0.75, bg=31, weak=0.0, opening=0, dmin=0.0, dark_frac=0.0):
    g = cv2.GaussianBlur(gray, (5, 5), 0)
    if mode == "flat":
        # divide out the paper: blank paper -> ~1.0, ruled lines -> ~0.9, pen strokes -> well below thr
        paper = cv2.morphologyEx(g, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (bg, bg)))
        norm = g.astype(np.float32) / np.maximum(paper.astype(np.float32), 1.0)
        # shadow guards (both off by default). Pen strokes are dark in ABSOLUTE terms too; in a deep shadow the ratio
        # g/paper is dominated by sensor noise, so noise looks like ink.
        #   dmin      : ink must be at least this many gray levels darker than the paper estimate (try 30)
        #   dark_frac : ignore regions whose paper estimate is below this fraction of the page's bright level (try 0.5)
        ok_dark = np.ones(g.shape, bool)
        if dark_frac > 0:
            ok_dark = paper.astype(np.float32) >= dark_frac * float(np.percentile(paper, 95))
        ok_th = ok_dark
        if dmin > 0:
            ok_th = ok_dark & ((paper.astype(np.float32) - g.astype(np.float32)) >= dmin)
        th = ((norm < thr) & ok_th).astype(np.uint8) * 255
        if weak > 0:
            # hysteresis: also keep fainter pixels (norm < thr + weak), but only where they touch clearly dark ink.
            # Repairs thin / dashed strokes without picking up isolated faint ruled lines.
            wk = ((norm < thr + weak) & ok_dark).astype(np.uint8)
            nw, wl = cv2.connectedComponents(wk, connectivity=8)
            has = np.zeros(nw, bool)
            has[np.unique(wl[th > 0])] = True
            has[0] = False
            th = has[wl].astype(np.uint8) * 255
    else:
        th = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block, c)
    if opening and opening > 1:                            # drop strokes thinner than `opening` px (ruled lines)
        th = cv2.morphologyEx(th, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (opening, opening)))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(th, connectivity=8)
    good = stats[:, cv2.CC_STAT_AREA] >= min_area
    good[0] = False
    ink = (good[lab].astype(np.uint8)) * 255
    k = 3 + 2 * bridge                                     # bridge > 0 closes small gaps in strokes
    return cv2.dilate(ink, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))


def _rect(H, W, x0, y0, x1, y1):
    m = np.zeros((H, W), np.uint8)
    cv2.rectangle(m, (int(x0), int(y0)), (int(x1), int(y1)), 255, -1)
    return m


def _patches(wires, blob, region, min_contact, barea=None):
    contact = ((wires > 0) & (region > 0)).astype(np.uint8)
    n, lab, stats, cent = cv2.connectedComponentsWithStats(contact, connectivity=8)
    out = []
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_contact:
            ys, xs = np.nonzero(lab == i)
            b = int(blob[ys[0], xs[0]])
            out.append({"blob": b, "c": (float(cent[i][0]), float(cent[i][1])),
                        "area": int(stats[i, cv2.CC_STAT_AREA]),
                        "barea": int(barea[b]) if barea is not None else 0})
    return out


def trace(gray, comps, texts, scale, block=41, c=15, pad=3, ring=10, min_contact=6, bridge=0, tol=0.35,
          mode="flat", thr=0.75, bg=31, weak=0.0, cap_types=("resistor",),
          opening=0, text_mode="hybrid", speck=0.2, reach=0, dmin=0.0, dark_frac=0.0, text_frac=0.6):
    ink = ink_mask(gray, block, c, bridge=bridge, mode=mode, thr=thr, bg=bg, weak=weak, opening=opening, dmin=dmin, dark_frac=dark_frac)
    H, W = ink.shape

    def sbox(o):
        return (max(0, int(round(o["xmin"] * scale))), max(0, int(round(o["ymin"] * scale))),
                min(W - 1, int(round(o["xmax"] * scale))), min(H - 1, int(round(o["ymax"] * scale))))

    boxes = [sbox(o) for o in comps]
    mask = np.zeros((H, W), np.uint8)
    for x0, y0, x1, y1 in boxes:
        cv2.rectangle(mask, (x0 - pad, y0 - pad), (x1 + pad, y1 + pad), 255, -1)
    wires = ink.copy()
    if text_mode == "box":                                 # v1: blank the whole rectangle (can cut a wire under a label)
        for o in texts:
            x0, y0, x1, y1 = sbox(o)
            cv2.rectangle(mask, (x0 - 4, y0 - 4), (x1 + 4, y1 + 4), 255, -1)
    elif text_mode == "hybrid":                            # remove ink components that are mostly (>= text_frac of their
        nt, lt, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)   # pixels) inside a text box. Handwriting that
        for o in texts:                                    # bleeds past the box goes; a long wire under a label stays
            x0, y0, x1, y1 = sbox(o)
            m = 6
            ya, yb, xa, xb = max(0, y0 - m), min(H, y1 + m + 1), max(0, x0 - m), min(W, x1 + m + 1)
            ids, cnt = np.unique(lt[ya:yb, xa:xb], return_counts=True)
            for i, c_in in zip(ids, cnt):
                if i > 0 and c_in >= text_frac * st[i, cv2.CC_STAT_AREA]:
                    wires[lt == i] = 0
    else:                                                  # remove only ink components lying entirely inside a text box;
        nt, lt, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)   # anything longer (a wire) is kept
        for o in texts:
            x0, y0, x1, y1 = sbox(o)
            m = 6
            for i in range(1, nt):
                cx, cy, cw, ch = st[i, :4]
                if cx >= x0 - m and cy >= y0 - m and cx + cw <= x1 + m and cy + ch <= y1 + m:
                    wires[lt == i] = 0
    wires[mask > 0] = 0
    n_blobs, blob = cv2.connectedComponents(wires, connectivity=8)
    barea = np.bincount(blob.ravel(), minlength=n_blobs)
    barea[0] = 0

    results, unique = [], 0
    for o, (x0, y0, x1, y1) in zip(comps, boxes):
        w, h = x1 - x0, y1 - y0
        need = 1 if o["name"] == "gnd" else 2
        use_caps = "all" in cap_types or o["name"].split(".")[0] in cap_types
        elongated = use_caps and need == 2 and max(w, h) >= 1.25 * max(1, min(w, h))
        patches, extra, terms = [], 0, []
        if elongated:
            # terminals live at the two SHORT ends of the box: look only in two end caps, so wires that merely
            # run alongside the part (neighbours in crowded drawings) are not mistaken for terminals
            if w >= h:
                t = int(tol * h)
                def cap_rects(R):
                    return [(x0 - pad - R, y0 - t, x0 - pad, y1 + t), (x1 + pad, y0 - t, x1 + pad + R, y1 + t)]
            else:
                t = int(tol * w)
                def cap_rects(R):
                    return [(x0 - t, y0 - pad - R, x1 + t, y0 - pad), (x0 - t, y1 + pad, x1 + t, y1 + pad + R)]
            radii = [ring] + [r for r in (30, 60, 90) if ring < r <= reach]
            for k in range(2):
                ps = []
                for R in radii:                            # widen an empty cap outward (only if --reach was given)
                    ps = _patches(wires, blob, _rect(H, W, *cap_rects(R)[k]), min_contact, barea)
                    if ps:
                        break
                extra += max(0, len(ps) - 1)
                if ps:
                    best = max(ps, key=lambda p: p["area"])
                    patches.append(best); terms.append(best["blob"])
                else:
                    unique -= 1; terms.append(unique)
        else:
            outer = _rect(H, W, x0 - pad - ring, y0 - pad - ring, x1 + pad + ring, y1 + pad + ring)
            inner = _rect(H, W, x0 - pad, y0 - pad, x1 + pad, y1 + pad)
            ps = _patches(wires, blob, cv2.bitwise_and(outer, cv2.bitwise_not(inner)), min_contact, barea)
            extra = max(0, len(ps) - need)
            if len(ps) > need:
                if speck > 0:                              # ignore stray specks: real leads belong to big wire blobs
                    big = max(p["barea"] for p in ps)
                    keep = [p for p in ps if p["barea"] >= speck * big]
                    ps = keep if len(keep) >= need else ps
            if len(ps) > need:
                if need == 1:
                    ps = [max(ps, key=lambda p: p["area"])]
                else:
                    ps = list(max(itertools.combinations(ps, 2),
                                  key=lambda pr: (math.dist(pr[0]["c"], pr[1]["c"]), pr[0]["area"] + pr[1]["area"])))
            axis = 0 if w >= h else 1
            ps.sort(key=lambda p: p["c"][axis])
            patches, terms = ps, [p["blob"] for p in ps]
            while len(terms) < need:
                unique -= 1; terms.append(unique)
        results.append({"type": o["name"], "box": (x0, y0, x1, y1), "terms": terms, "patches": patches,
                        "extra": extra, "missing": sum(1 for t in terms if t < 0)})
    return results, blob, n_blobs, wires


def build_graph(types, terms):
    """types: comp -> type; terms: comp -> list of net keys. Ground symbols are merged into one ground net."""
    ground = {"0"}
    for c, t in types.items():
        if t == "gnd":
            ground.update(terms[c])
    G = nx.Graph()
    for c, t in types.items():
        if t == "gnd":
            continue
        G.add_node(("c", c), label=t)
        for net in terms[c]:
            nk = "GND" if net in ground else ("n", net)
            G.add_node(nk, label="ground" if nk == "GND" else "net")
            w = G.get_edge_data(("c", c), nk, {"w": 0})["w"]
            G.add_edge(("c", c), nk, w=w + 1)
    return G


def reference_graph(ref):
    types = {c["id"]: c["type"] for c in ref["components"]}
    terms = {c["id"]: [str(n) for n in c["nodes"]] for c in ref["components"]}
    return build_graph(types, terms)


def traced_graph(results):
    types = {i: r["type"] for i, r in enumerate(results)}
    terms = {i: r["terms"] for i, r in enumerate(results)}
    return build_graph(types, terms)


def same(G1, G2):
    return nx.is_isomorphic(G1, G2, node_match=lambda a, b: a["label"] == b["label"],
                            edge_match=lambda a, b: a["w"] == b["w"])


def signature(G):
    sig = []
    for n, d in G.nodes(data=True):
        if d["label"] != "net" and d["label"] != "ground":
            continue
        sig.append(("ground " if d["label"] == "ground" else "net ") + "+".join(sorted(G.nodes[m]["label"] for m in G[n])))
    return sorted(sig)


def overlay(rgb, blob, n_blobs, results, header, path):
    rng = np.random.RandomState(1)
    colors = rng.randint(60, 255, (max(n_blobs, 1), 3)).astype(np.uint8)
    colors[0] = 0
    out = rgb.copy()
    m = blob > 0
    out[m] = (0.3 * rgb[m] + 0.7 * colors[blob][m]).astype(np.uint8)
    for i, r in enumerate(results):
        x0, y0, x1, y1 = r["box"]
        cv2.rectangle(out, (x0, y0), (x1, y1), (220, 0, 0), 2)
        cv2.putText(out, f"{i}:{r['type'].split('.')[-1][:6]}", (x0, max(14, y0 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 0, 0), 2)
        for p in r["patches"]:
            cv2.circle(out, (int(p["c"][0]), int(p["c"][1])), 6, (0, 0, 0), 2)
    cv2.putText(out, header, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    Image.fromarray(out).save(path)


def pick_reference(netlists, circuit, image):
    for name in (f"circuit_{key_for(circuit, image, True)}.json", f"circuit_{circuit}.json"):
        p = Path(netlists) / name
        if p.exists():
            ref = json.loads(p.read_text())
            if any(n is None for c in ref["components"] for n in c["nodes"]):
                return None, f"{p.name} not fully wired"
            return ref, p.name
    return None, "no reference JSON"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--curated", required=True)
    ap.add_argument("--netlists", default="data/netlists")
    ap.add_argument("--circuits", nargs="+", required=True)
    ap.add_argument("--out", default="data/trace")
    ap.add_argument("--splits", help="splits.csv, only used to tag test circuits")
    ap.add_argument("--mode", choices=["flat", "adaptive"], default="flat",
                    help="flat = divide out the paper (handles ruled paper); adaptive = local contrast")
    ap.add_argument("--thr", type=float, default=0.75, help="flat mode: ink = darker than thr x paper (lower = only dark strokes)")
    ap.add_argument("--weak", type=float, default=0.0,
                    help="flat mode: hysteresis margin; keep pixels up to thr+weak if they touch dark ink (try 0.05 to 0.1)")
    ap.add_argument("--caps", default="resistor",
                    help="part types that use the end-cap rule (comma list, 'all', or 'none'). Others use a ring")
    ap.add_argument("--bg", type=int, default=31, help="flat mode: paper-estimate window, larger than the stroke width")
    ap.add_argument("--block", type=int, default=41, help="adaptive mode only")
    ap.add_argument("--c", type=float, default=15, help="adaptive mode only")
    ap.add_argument("--ring", type=int, default=10)
    ap.add_argument("--pad", type=int, default=3)
    ap.add_argument("--max-side", type=int, default=1600)
    ap.add_argument("--bridge", type=int, default=0, help="close gaps in strokes up to about 2*bridge pixels (try 4 to 8)")
    ap.add_argument("--open", type=int, default=0, help="drop strokes thinner than this many px before tracing (try 3 or 5)")
    ap.add_argument("--text-mode", choices=["hybrid", "inside", "box"], default="hybrid",
                    help="hybrid = remove ink components mostly inside text/probe boxes (default); inside = only fully inside; box = v1 rectangle blanking")
    ap.add_argument("--text-frac", type=float, default=0.6, help="hybrid: fraction of a component that must lie inside a text box to count as text")
    ap.add_argument("--speck", type=float, default=0.2, help="ring rule: ignore patches on blobs smaller than this fraction of the biggest (0 = off)")
    ap.add_argument("--reach", type=int, default=0, help="widen an empty end cap outward up to this many px (try 60; 0 = off)")
    ap.add_argument("--ink-mode", choices=["gray", "chroma", "lab", "maxlc"], default="gray",
                    help="what counts as ink: gray = luminance (v1); chroma = colour shift from the paper (pale coloured pens, ruled paper); "
                         "lab / maxlc = luminance + colour (faint grey pencil on plain paper)")
    ap.add_argument("--ink-thr", type=float, default=None, help="ink strength threshold for the non-gray modes (defaults 6 / 12 / 18)")
    ap.add_argument("--ink-cap", type=float, default=0.0,
                    help="ink budget for the non-gray modes: if more than this fraction of the photo counts as ink, raise the threshold "
                         "until it fits (try 0.02 to 0.05; 0 = off). Targets ruled paper / shadow / dark backgrounds")
    ap.add_argument("--dmin", type=float, default=0.0, help="shadow guard: ink must be >= this many gray levels darker than the paper (try 30)")
    ap.add_argument("--dark-frac", type=float, default=0.0, help="shadow guard: ignore regions with paper brightness < this fraction of the page's bright level (try 0.5)")
    ap.add_argument("--skip-split", default=None, help="skip photos whose split tag equals this (use --skip-split test while tuning)")
    ap.add_argument("--show", action="store_true", help="on a mismatch, print traced vs reference nets")
    apply_config(ap)
    a = ap.parse_args()

    cur = pd.read_csv(a.curated, keep_default_na=False)
    cur = cur[cur["circuit"].astype(str).isin(a.circuits)]
    split = {}
    if a.splits:
        sp = pd.read_csv(a.splits, keep_default_na=False, dtype=str)
        split = dict(zip(sp["drafter"], sp["split"]))
    out = Path(a.out)
    (out / "overlays").mkdir(parents=True, exist_ok=True)
    save_used_config(a, out)
    rows = []
    for _, r in cur.iterrows():
        img_name, drafter, circuit = r["image"], str(r["drafter"]), str(r["circuit"])
        tag = split.get(drafter, "?")
        if a.skip_split and tag == a.skip_split:
            continue
        ref, ref_name = pick_reference(a.netlists, circuit, img_name)
        if ref is None:
            print(f"skip {circuit} {img_name}: {ref_name}")
            continue
        xp = xml_path(a.root, drafter, img_name)
        if not xp.exists():
            print(f"skip {img_name}: XML not found"); continue
        fname, _, objs = parse_xml(xp)
        rgb, gray, s = load_image(image_for(xp, fname), a.max_side, a.ink_mode, a.ink_thr, a.ink_cap)
        comps = [o for o in objs if is_component(o["name"])]
        # text and measurement symbols (ammeter/voltmeter circles, explanatory boxes) are blanked out like components:
        # their ink must not short-circuit the wires they touch
        texts = [o for o in objs if o["name"] == "text" or o["name"].split(".")[0] in ("probe", "explanatory")]
        results, blob, nb, wires = trace(gray, comps, texts, s, a.block, a.c, a.pad, a.ring, bridge=a.bridge,
                                         mode=a.mode, thr=a.thr, bg=a.bg, weak=a.weak,
                                         cap_types=tuple(a.caps.split(',')), opening=a.open, text_mode=a.text_mode,
                                         speck=a.speck, reach=a.reach, dmin=a.dmin, dark_frac=a.dark_frac, text_frac=a.text_frac)
        G1, G2 = traced_graph(results), reference_graph(ref)
        ok = same(G1, G2)
        header = f"{'MATCH' if ok else 'MISMATCH'}  circuit {circuit} {img_name} [{tag}]"
        stem = f"{Path(img_name).stem}_{drafter}"
        overlay(rgb, blob, nb, results, header, out / "overlays" / f"{stem}.png")
        dbg = cv2.cvtColor(255 - wires, cv2.COLOR_GRAY2RGB)             # what the tracer sees as wire (black = wire)
        for x0, y0, x1, y1 in (r_["box"] for r_ in results):
            cv2.rectangle(dbg, (x0, y0), (x1, y1), (220, 0, 0), 2)
        Image.fromarray(dbg).save(out / "overlays" / f"{stem}_ink.png")
        rows.append({"image": img_name, "drafter": drafter, "circuit": circuit, "split": tag, "reference": ref_name,
                     "match": ok, "n_components": len(comps), "traced_nets": sum(1 for n in G1 if n != "GND" and G1.nodes[n]["label"] == "net"),
                     "ref_nets": sum(1 for n in G2 if n != "GND" and G2.nodes[n]["label"] == "net"),
                     "extra_contacts": sum(x["extra"] for x in results), "missing_terminals": sum(x["missing"] for x in results),
                     "n_crossover_boxes": sum(1 for o in objs if o["name"] == "crossover"),
                     "ink_pct": round(100 * float((wires > 0).mean()), 2), "n_blobs": int(nb - 1)})
        print(f"{'MATCH   ' if ok else 'MISMATCH'} [{tag:>5s}] circuit {circuit:>4s} {img_name}"
              + ("" if ok else f"   missing terminals {rows[-1]['missing_terminals']}, extra contacts {rows[-1]['extra_contacts']}, "
                                                f"wire ink {rows[-1]['ink_pct']}%, blobs {rows[-1]['n_blobs']}"))
        if not ok and a.show:
            print("      traced   :", signature(G1))
            print("      reference:", signature(G2))
    if not rows:
        print("nothing traced"); return
    df = pd.DataFrame(rows)
    df.to_csv(out / "trace_results.csv", index=False)
    print("\nper circuit (matches / photos):")
    for (circ, tg), g in df.groupby(["circuit", "split"]):
        print(f"  circuit {circ:>4s} [{tg:>5s}]  {int(g['match'].sum())}/{len(g)}")
    print(f"overall: {int(df['match'].sum())}/{len(df)} photos give the reference netlist")
    if (df["split"] == "test").any():
        print("NOTE: rows tagged [test] are test circuits. Look, but do not tune parameters on them.")


if __name__ == "__main__":
    main()
