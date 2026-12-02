"""Logic behind the Sketch2Sim demo (no Streamlit in here, so it can be tested on its own).

photo -> detector -> tracer (frozen config) -> editable netlist -> circuit_solver -> annotated image
"""
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

import trace_wires as tw
from circuit_solver import parse_value, solve

KIND_LABEL = {"R": "resistor", "V": "source", "D": "diode/LED", "S": "switch", "G": "ground", "X": "ignore"}
LABEL_KIND = {v: k for k, v in KIND_LABEL.items()}
DEFAULT_VALUE = {"R": "1k", "V": "5", "D": "2.0", "S": "closed", "G": "", "X": ""}
UNIT = {"R": "Ω", "V": "V", "D": "V (forward drop)", "S": "", "G": "", "X": ""}

CFG_DEFAULTS = dict(ink_mode="lab", ink_thr=None, ink_cap=0.0, mode="flat", thr=0.75, bg=31, weak=0.0, dmin=0.0, dark_frac=0.0,
                    open=0, bridge=4, caps="resistor", ring=10, pad=3, reach=0, speck=0.2, text_mode="hybrid", text_frac=0.6,
                    block=41, c=15, max_side=1600)


def load_config(path):
    cfg = dict(CFG_DEFAULTS)
    if path and Path(path).exists():
        cfg.update({k: v for k, v in json.loads(Path(path).read_text()).items() if not k.startswith("_")})
    return cfg


def load_model(path):
    from ultralytics import YOLO
    return YOLO(path)


def kind_of(cls):
    if cls == "gnd" or cls.startswith("gnd") or cls == "ground":
        return "G"
    if cls.startswith("voltage"):
        return "V"
    if cls.startswith("diode"):
        return "D"
    if cls.startswith("switch"):
        return "S"
    if cls in ("resistor", "lamp"):
        return "R"
    return "X"


def detect(model, rgb, conf=0.25):
    r = model.predict(rgb[:, :, ::-1].copy(), imgsz=1024, conf=conf, iou=0.5, agnostic_nms=True, verbose=False)[0]
    out = []
    for b, c, s in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int), r.boxes.conf.cpu().numpy()):
        out.append({"name": model.names[int(c)], "xmin": float(b[0]), "ymin": float(b[1]),
                    "xmax": float(b[2]), "ymax": float(b[3]), "conf": float(s)})
    return out


def run_pipeline(img, model, cfg, conf=0.25):
    """img: PIL image. Returns (rgb, results, blob). Same steps and settings as eval_pipeline.py (no ground-truth boxes, no text boxes)."""
    im = ImageOps.exif_transpose(img).convert("RGB")
    W, H = im.size
    s = min(1.0, cfg["max_side"] / max(W, H))
    if s < 1:
        im = im.resize((round(W * s), round(H * s)), Image.LANCZOS)
    rgb = np.array(im)
    gray = tw.ink_image(rgb, cfg["ink_mode"], cfg["ink_thr"], cfg["ink_cap"])
    dets = detect(model, rgb, conf)
    results, blob, nb, wires = tw.trace(
        gray, dets, [], 1.0, block=cfg["block"], c=cfg["c"], pad=cfg["pad"], ring=cfg["ring"], bridge=cfg["bridge"],
        mode=cfg["mode"], thr=cfg["thr"], bg=cfg["bg"], weak=cfg["weak"], cap_types=tuple(cfg["caps"].split(",")),
        opening=cfg["open"], text_mode=cfg["text_mode"], speck=cfg["speck"], reach=cfg["reach"],
        dmin=cfg["dmin"], dark_frac=cfg["dark_frac"], text_frac=cfg["text_frac"])
    return rgb, results, blob


def build_tables(results):
    """Traced results -> two editable tables. parts: one row per detected part; terms: one row per terminal with its node number."""
    blob_node, nxt = {}, 1
    for r in results:
        if r["type"] == "gnd" or kind_of(r["type"]) == "G":
            for t in r["terms"]:
                if t >= 0:
                    blob_node[t] = 0                               # a ground symbol ties its net to node 0
    prow, trow = [], []
    for i, r in enumerate(results):
        k = kind_of(r["type"])
        prow.append({"id": i, "detected as": r["type"], "type": KIND_LABEL[k], "value": DEFAULT_VALUE[k],
                     "swap +/- (or anode/cathode)": False, "use": k != "X"})
        pi = 0
        for j, t in enumerate(r["terms"]):
            pos = None
            if t >= 0:
                pos = r["patches"][pi]["c"]; pi += 1
                if t not in blob_node:
                    blob_node[t] = nxt; nxt += 1
                node = blob_node[t]
            else:
                node = nxt; nxt += 1                               # terminal with no wire found: its own floating node
            trow.append({"part": i, "terminal": j + 1, "node": int(node),
                         "x": float(pos[0]) if pos is not None else float("nan"),
                         "y": float(pos[1]) if pos is not None else float("nan"),
                         "wire found": t >= 0})
    return pd.DataFrame(prow), pd.DataFrame(trow)


ADDABLE = ["resistor", "source", "diode/LED", "switch"]


def add_part(parts_df, terms_df, label, value, n1, n2):
    """Add a part the detector missed. n1 = node of the + end / anode / end 1, n2 = node of the - end / cathode / end 2.
    The part has no box or terminal position in the photo, so it is listed in the tables but not drawn."""
    k = LABEL_KIND[label]
    pid = int(parts_df["id"].max()) + 1 if len(parts_df) else 0
    prow = {"id": pid, "detected as": "added by hand", "type": label, "value": str(value).strip() or DEFAULT_VALUE[k],
            "swap +/- (or anode/cathode)": False, "use": True}
    trows = [{"part": pid, "terminal": j + 1, "node": int(n), "x": float("nan"), "y": float("nan"), "wire found": True}
             for j, n in enumerate((n1, n2))]
    parts_out = pd.concat([parts_df, pd.DataFrame([prow])], ignore_index=True)
    terms_out = pd.concat([terms_df, pd.DataFrame(trows)], ignore_index=True)
    terms_out["node"] = terms_out["node"].astype(int)
    return parts_out, terms_out


def simulate(parts_df, terms_df):
    """Edited tables -> solver result. Returns (result dict or None, list of problems, mapping name -> part id)."""
    problems, parts, names, ground = [], [], {}, set()
    count = {"R": 0, "V": 0, "D": 0, "S": 0}
    for _, p in parts_df.iterrows():
        if not p["use"]:
            continue
        k = LABEL_KIND[p["type"]]
        t = terms_df[terms_df["part"] == p["id"]].sort_values("terminal")
        if k == "G":
            ground.update(int(n) for n in t["node"])
            continue
        if k == "X":
            continue
        if len(t) < 2:
            problems.append(f"Part {p['id']} ({p['type']}) has only {len(t)} terminal; it is skipped.")
            continue
        n1, n2 = int(t.iloc[0]["node"]), int(t.iloc[1]["node"])
        if p["swap +/- (or anode/cathode)"]:
            n1, n2 = n2, n1
        count[k] += 1
        name = f"{k}{count[k]}"
        if k == "S":
            val = "open" if str(p["value"]).strip().lower().startswith("o") else "closed"
        else:
            val = parse_value(p["value"])
            if val is None:
                problems.append(f"{name} (part {p['id']}): could not read the value '{p['value']}'.")
                val = {"R": None, "V": 0.0, "D": 2.0}[k]
        parts.append({"name": name, "kind": k, "n1": n1, "n2": n2, "value": val})
        names[name] = int(p["id"])
    if not parts:
        return None, problems + ["No simulatable parts (resistor, source, LED or switch) are selected."], names
    try:
        res = solve(parts, ground_nodes=ground)
    except ValueError as e:
        return None, problems + [str(e)], names
    res["inputs"] = parts
    return res, problems + res["warnings"], names


# Below these, a value is solver leakage (GMIN), not a real reading: show it as 0.
SI_FLOOR = {"A": 1e-9, "V": 1e-6, "W": 1e-9}


def si(x, unit):
    ax = abs(x)
    if ax == 0 or ax < SI_FLOOR.get(unit, 0.0):
        return f"0 {unit}"
    for lim, f, pre in ((1, 1, ""), (1e-3, 1e3, "m"), (1e-6, 1e6, "µ"), (1e-9, 1e9, "n")):
        if ax >= lim:
            return f"{x * f:.3g} {pre}{unit}"
    return f"{x:.2e} {unit}"


def _put(img, text, org, scale, color, bg=(255, 255, 255)):
    (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    x, y = int(org[0]), int(org[1])
    cv2.rectangle(img, (x - 2, y - h - 3), (x + w + 2, y + base), bg, -1)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)


_PALETTE = [(230, 25, 75), (60, 180, 75), (0, 130, 200), (245, 130, 48), (145, 30, 180), (70, 240, 240), (240, 50, 230),
            (128, 128, 0), (0, 128, 128), (170, 110, 40)]


def annotate(rgb, results, parts_df, terms_df, blob=None, sim=None, names=None, show_wires=False):
    out = rgb.copy()
    H, W = out.shape[:2]
    sc = max(0.45, W / 1800)
    if show_wires and blob is not None:
        rng = np.random.RandomState(1)
        colors = rng.randint(60, 255, (int(blob.max()) + 1, 3)).astype(np.uint8)
        m = blob > 0
        out[m] = (0.5 * out[m] + 0.5 * colors[blob][m]).astype(np.uint8)
    pid_name = {v: k for k, v in (names or {}).items()}
    pres = {p["name"]: p for p in (sim["parts"] if sim else [])}
    for i, r in enumerate(results):
        x0, y0, x1, y1 = r["box"]
        used = bool(parts_df.loc[parts_df["id"] == i, "use"].iloc[0])
        cv2.rectangle(out, (x0, y0), (x1, y1), (200, 0, 0) if used else (150, 150, 150), 2)
        lab = f"{i}:{parts_df.loc[parts_df['id'] == i, 'type'].iloc[0]}"
        _put(out, lab, (x0, max(18, y0 - 6)), sc * 0.8, (200, 0, 0))
        nm = pid_name.get(i)
        if nm and nm in pres:
            p = pres[nm]
            txt = (f"{si(p['v'], 'V')}  {si(p['delivered'], 'A')} out" if p["kind"] == "V"
                   else f"{si(abs(p['v']), 'V')}  {si(abs(p['i']), 'A')}" + ("  (off)" if p.get("state") == "off" else ""))
            _put(out, txt, (x0, min(H - 6, y1 + int(22 * sc * 1.6))), sc * 0.8, (0, 90, 0))
    labelled = set()
    for _, t in terms_df.iterrows():
        if t["x"] != t["x"]:
            continue
        n = int(t["node"])
        col = (0, 0, 0) if n == 0 else _PALETTE[n % len(_PALETTE)]
        cv2.circle(out, (int(t["x"]), int(t["y"])), int(7 * sc * 1.4), col, -1)
        cv2.circle(out, (int(t["x"]), int(t["y"])), int(7 * sc * 1.4), (255, 255, 255), 1)
        if sim and n in labelled:                                   # with results, name each node once
            continue
        labelled.add(n)
        label = f"n{n}" if not sim else f"n{n}: {si(sim['node_v'].get(n, float('nan')), 'V')}"
        _put(out, label, (int(t["x"]) + 8, int(t["y"]) - 8), sc * 0.7, col)
    return out


def spice_netlist(sim_parts_input):
    """Plain-text netlist (LTspice/PySpice-compatible) of what the demo simulated, for cross-checking."""
    lines = ["* Sketch2Sim netlist", ".model LED D(IS=1e-18 N=2)"]
    for p in sim_parts_input:
        if p["kind"] == "R":
            lines.append(f"{p['name']} {p['n1']} {p['n2']} {p['value']:g}")
        elif p["kind"] == "V":
            lines.append(f"{p['name']} {p['n1']} {p['n2']} DC {p['value']:g}")
        elif p["kind"] == "D":
            lines.append(f"{p['name']} {p['n1']} {p['n2']} LED")
        elif p["kind"] == "S" and str(p["value"]).startswith("c"):
            lines.append(f"V{p['name']} {p['n1']} {p['n2']} DC 0")
    lines += [".op", ".end"]
    return "\n".join(lines)
