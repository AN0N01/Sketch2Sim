#!/usr/bin/env python3
"""Draft reference-netlist JSONs (components only) plus overlay images, then check them against all photos.

  python tools/draft_netlists.py draft --root archive --curated data/curated_v3.csv --out data/netlists
  python tools/draft_netlists.py check --root archive --curated data/curated_v3.csv --out data/netlists

Options for draft:
  --circuits 302 371   only these circuit ids
  --per-drawing        one JSON per drawing (circuit_302_D1.json, circuit_302_D2.json), using the D in the filename
  --force              overwrite existing JSONs (default: existing files are SKIPPED so your filled-in nodes are safe)
check uses circuit_<id>_D<n>.json for an image if it exists, otherwise circuit_<id>.json.

draft : one JSON + one overlay PNG per circuit, built from the first photo of that circuit.
        Component ids (R1, V1, LED1 ...) are printed on the overlay so you can fill in the "nodes".
check : compares component-type counts in EVERY photo's XML against the circuit's JSON.
Needs cghd_tools.py in the same folder.
"""
import argparse, collections, json, math, re
from pathlib import Path
import pandas as pd
from PIL import Image, ImageDraw, ImageFont, ImageOps
from cghd_tools import parse_xml, image_for, NON_COMPONENT

PREFIX = {"resistor": "R", "voltage.battery": "VB", "voltage.dc": "VD", "diode.light_emitting": "LED",
          "diode": "D", "lamp": "LAMP", "switch": "SW", "gnd": "GND"}
IGNORE = NON_COMPONENT | {"probe"}
DRAW_RE = re.compile(r"_D(-?\d+)_")
CONVENTION = ("Node '0' is ground. Terminal order: battery/DC source = [positive, negative]; "
              "LED/diode = [anode, cathode]; resistor/lamp/switch = either order. "
              "gnd has one terminal and is prefilled with node '0'. Fill nulls with names like 'n1','n2'.")


def is_component(name):
    return name.split(".")[0] not in IGNORE


def xml_path(root, drafter, image):
    return Path(root) / f"drafter_{drafter}" / "annotations" / (Path(image).stem + ".xml")


def key_for(circuit, image, per_drawing):
    m = DRAW_RE.search(str(image))
    return f"{circuit}_D{m.group(1)}" if (per_drawing and m) else str(circuit)


def get_font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def cmd_draft(a):
    cur = pd.read_csv(a.curated)
    if a.circuits:
        cur = cur[cur["circuit"].astype(str).isin(a.circuits)]
    cur["key"] = [key_for(c, i, a.per_drawing) for c, i in zip(cur["circuit"], cur["image"])]
    out = Path(a.out); (out / "overlays").mkdir(parents=True, exist_ok=True)
    for key, g in cur.groupby("key"):
        jf = out / f"circuit_{key}.json"
        existing = json.loads(jf.read_text()) if (jf.exists() and not a.force) else None
        if existing:   # keep the JSON (and your nodes) untouched; only redraw the overlay from it
            drafter, image, circuit = existing["drafter"], existing["reference_image"], existing["circuit_id"]
        else:
            row = g.sort_values("image").iloc[0]
            drafter, image, circuit = row["drafter"], row["image"], g.iloc[0]["circuit"]
        xp = xml_path(a.root, drafter, image)
        if not xp.exists():
            print(f"circuit {key}: XML not found at {xp}"); continue
        fname, _, objs = parse_xml(xp)
        im = Image.open(image_for(xp, fname))
        if not a.raw_orientation:
            im = ImageOps.exif_transpose(im)   # boxes were drawn on the upright photo
        im = im.convert("RGB")
        W, H = im.size
        s = min(1.0, 1600 / max(W, H))
        im = im.resize((int(W * s), int(H * s)))
        d, font = ImageDraw.Draw(im), get_font(28)
        for o in objs:
            if o["name"] == "junction":
                d.rectangle([o["xmin"] * s, o["ymin"] * s, o["xmax"] * s, o["ymax"] * s], outline=(255, 140, 0), width=2)

        if existing:
            items = existing["components"]
        else:
            comps = sorted([o for o in objs if is_component(o["name"])], key=lambda o: (o["ymin"], o["xmin"]))
            texts = [o for o in objs if o["name"] == "text" and o["text"]]
            count, items = collections.Counter(), []
            for o in comps:
                p = PREFIX.get(o["name"], "X"); count[p] += 1
                cx, cy = (o["xmin"] + o["xmax"]) / 2, (o["ymin"] + o["ymax"]) / 2
                reach, near = 2 * max(o["xmax"] - o["xmin"], o["ymax"] - o["ymin"]), None
                for t in texts:
                    dist = math.hypot((t["xmin"] + t["xmax"]) / 2 - cx, (t["ymin"] + t["ymax"]) / 2 - cy)
                    if dist < reach:
                        reach, near = dist, t["text"]
                items.append({"id": f"{p}{count[p]}", "type": o["name"],
                              "nodes": ["0"] if o["name"] == "gnd" else [None, None],
                              "value": None, "nearby_text": near, "rotation": o["rotation"],
                              "bbox": [o["xmin"], o["ymin"], o["xmax"], o["ymax"]]})
            ref = {"circuit_id": str(circuit), "drafter": str(drafter), "drawing": key, "reference_image": image,
                   "convention": CONVENTION, "components": items, "notes": ""}
            jf.write_text(json.dumps(ref, indent=2))

        for it in items:
            x0, y0, x1, y1 = it["bbox"]
            d.rectangle([x0 * s, y0 * s, x1 * s, y1 * s], outline=(220, 0, 0), width=3)
            d.text((x0 * s, max(0, y0 * s - 32)), it["id"], fill=(220, 0, 0), font=font)
        im.save(out / "overlays" / f"circuit_{key}.png")
        print(f"circuit {key}: " + ("JSON kept, overlay redrawn" if existing else f"{len(items)} components -> circuit_{key}.json") + f" (from {image})")


def cmd_check(a):
    cur = pd.read_csv(a.curated)
    out, bad, total, cache, missing = Path(a.out), 0, 0, {}, set()
    for _, r in cur.iterrows():
        circuit, img = r["circuit"], r["image"]
        jf = out / f"circuit_{key_for(circuit, img, True)}.json"
        if not jf.exists():
            jf = out / f"circuit_{circuit}.json"
        if not jf.exists():
            missing.add(circuit); continue
        total += 1
        if jf not in cache:
            cache[jf] = collections.Counter(c["type"] for c in json.loads(jf.read_text())["components"])
        ref = cache[jf]
        xp = xml_path(a.root, r["drafter"], img)
        if not xp.exists():
            print(f"  missing XML: {xp}"); bad += 1; continue
        _, _, objs = parse_xml(xp)
        got = collections.Counter(o["name"] for o in objs if is_component(o["name"]))
        if got != ref:
            bad += 1
            print(f"  circuit {circuit} {img} [{jf.name}]: JSON {dict(ref)} vs XML {dict(got)}")
    if missing:
        print(f"\nno JSON yet for circuits: {sorted(missing, key=str)}")
    print(f"\nchecked {total} images, {bad} mismatches")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["draft", "check"])
    p.add_argument("--root", required=True)
    p.add_argument("--curated", required=True)
    p.add_argument("--out", default="data/netlists")
    p.add_argument("--circuits", nargs="*")
    p.add_argument("--per-drawing", action="store_true")
    p.add_argument("--force", action="store_true")
    p.add_argument("--raw-orientation", action="store_true", help="draw on raw pixels, ignoring EXIF rotation")
    a = p.parse_args()
    {"draft": cmd_draft, "check": cmd_check}[a.cmd](a)
