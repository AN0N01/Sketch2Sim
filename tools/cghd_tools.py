#!/usr/bin/env python3
"""CGHD annotation tools.

  python cghd_tools.py inspect path/to/file.xml
  python cghd_tools.py survey  path/to/cghd_root --out manifest.csv
  python cghd_tools.py yolo    path/to/cghd_root --keep resistor voltage.dc ... --out yolo_labels

Assumed layout: <root>/drafter_<ID>/annotations/*.xml and <root>/drafter_<ID>/images/*.jpg
Drafter is taken from the FOLDER name, not the filename (they can disagree).
Real image size is read from the image file, not from the XML <size> tag (it is unreliable).
"""
import argparse, collections, csv, re
import xml.etree.ElementTree as ET
from pathlib import Path
from PIL import Image

NON_COMPONENT = {"junction", "text", "crossover", "terminal", "explanatory", "unknown"}
FNAME_RE = re.compile(r"C-?(\d+)_D(-?\d+)_P(\d+)")


def parse_xml(xml_path):
    root = ET.parse(xml_path).getroot()
    objs = []
    for o in root.iter("object"):
        bb = o.find("bndbox")
        rot = bb.findtext("rotation")
        objs.append({
            "name": o.findtext("name"),
            "xmin": float(bb.findtext("xmin")), "ymin": float(bb.findtext("ymin")),
            "xmax": float(bb.findtext("xmax")), "ymax": float(bb.findtext("ymax")),
            "rotation": float(rot) if rot is not None else None,
            # tag name for text labels is unconfirmed: check both places
            "text": o.findtext("text") or bb.findtext("text"),
        })
    size = root.find("size")
    hdr = (int(size.findtext("width")), int(size.findtext("height"))) if size is not None else None
    return root.findtext("filename"), hdr, objs


def image_for(xml_path, filename):
    return xml_path.parent.parent / "images" / filename


def frame_info(img_path, objs):
    """Return (raw_size, exif_orientation, upright_size, frame).
    frame says which size the boxes fit: 'upright', 'raw', 'ambiguous', or 'n/a' (orientation does not swap width/height).
    Loaders such as OpenCV/Ultralytics apply EXIF orientation, so labels must be normalized by the UPRIGHT size."""
    im = Image.open(img_path)
    W, H = im.size
    o = im.getexif().get(0x0112, 1)
    UW, UH = (H, W) if o in (5, 6, 7, 8) else (W, H)
    mx = max((b["xmax"] for b in objs), default=0)
    my = max((b["ymax"] for b in objs), default=0)
    fit_raw, fit_up = (mx <= W and my <= H), (mx <= UW and my <= UH)
    if o not in (5, 6, 7, 8):
        frame = "n/a"
    elif fit_up and not fit_raw:
        frame = "upright"
    elif fit_raw and not fit_up:
        frame = "raw"
    else:
        frame = "ambiguous"
    return (W, H), o, (UW, UH), frame


def cmd_inspect(a):
    xml = Path(a.path)
    fname, hdr, objs = parse_xml(xml)
    print(f"file: {fname}   header size: {hdr}")
    img = image_for(xml, fname)
    if img.exists():
        raw, o, up, frame = frame_info(img, objs)
        print(f"raw size: {raw}  EXIF orientation: {o}  upright size: {up}  boxes fit: {frame}")
    else:
        print(f"(image not found at {img})")
    print("class counts:", dict(collections.Counter(o["name"] for o in objs)))
    print("with rotation:", sum(o["rotation"] is not None for o in objs))
    print("with text:", sum(bool(o["text"]) for o in objs))
    print("max x/y:", max(o["xmax"] for o in objs), max(o["ymax"] for o in objs))


def cmd_survey(a):
    root = Path(a.path)
    rows, class_totals, text_files = [], collections.Counter(), 0
    for xml in sorted(root.glob("drafter_*/annotations/*.xml")):
        fname, hdr, objs = parse_xml(xml)
        names = [o["name"] for o in objs]
        class_totals.update(names)
        text_files += any(o["text"] for o in objs)
        drafter_folder = xml.parent.parent.name.replace("drafter_", "")
        m = FNAME_RE.search(fname or "")
        circ, d_fname, pic = m.groups() if m else ("", "", "")
        comps = [n for n in names if n.split(".")[0] not in NON_COMPONENT]
        img = image_for(xml, fname)
        real = Image.open(img).size if img.exists() else None
        bad_hdr = bool(real and hdr and hdr != real)
        fi = frame_info(img, objs) if img.exists() else None
        rows.append({
            "image": str(img.relative_to(root)) if img.exists() else "MISSING",
            "drafter": drafter_folder, "drafter_in_filename": d_fname,
            "drafter_mismatch": d_fname != "" and d_fname != drafter_folder,
            "circuit": circ, "picture": pic,
            "n_components": len(comps), "classes": ";".join(sorted(set(comps))),
            "exif_orientation": fi[1] if fi else "", "annotation_frame": fi[3] if fi else "missing",
            "header_size_wrong": bad_hdr,
        })
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader(); w.writerows(rows)
    print(f"{len(rows)} images -> {a.out}")
    print(f"files with any text annotation: {text_files}")
    print(f"drafter mismatches: {sum(r['drafter_mismatch'] for r in rows)}")
    print(f"wrong <size> header: {sum(r['header_size_wrong'] for r in rows)}")
    print("EXIF orientation values:", dict(collections.Counter(r["exif_orientation"] for r in rows)))
    print("boxes fit (for width/height-swapping orientations):", dict(collections.Counter(r["annotation_frame"] for r in rows)))
    print("top classes:", class_totals.most_common(25))


def cmd_yolo(a):
    root, out = Path(a.path), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cls = {n: i for i, n in enumerate(a.keep)}
    (out / "classes.txt").write_text("\n".join(a.keep) + "\n")
    n, skipped = 0, 0
    for xml in sorted(root.glob("drafter_*/annotations/*.xml")):
        fname, _, objs = parse_xml(xml)
        img = image_for(xml, fname)
        if not img.exists():
            continue
        _, _, (W, H), frame = frame_info(img, objs)
        if frame == "raw":      # boxes live in the unrotated frame but loaders would rotate the image: skip, don't corrupt
            skipped += 1
            continue
        lines = []
        for o in objs:
            if o["name"] not in cls:
                continue
            x0, x1 = sorted((max(0, o["xmin"]), min(W, o["xmax"])))
            y0, y1 = sorted((max(0, o["ymin"]), min(H, o["ymax"])))
            if x1 <= x0 or y1 <= y0:
                continue
            lines.append(f"{cls[o['name']]} {(x0+x1)/2/W:.6f} {(y0+y1)/2/H:.6f} "
                         f"{(x1-x0)/W:.6f} {(y1-y0)/H:.6f}")
        drafter = xml.parent.parent.name
        (out / f"{drafter}__{Path(fname).stem}.txt").write_text("\n".join(lines) + "\n")
        n += 1
    print(f"wrote {n} label files to {out}; skipped {skipped} images whose boxes are in the raw (unrotated) frame")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("inspect"); s.add_argument("path"); s.set_defaults(f=cmd_inspect)
    s = sub.add_parser("survey"); s.add_argument("path"); s.add_argument("--out", default="manifest.csv"); s.set_defaults(f=cmd_survey)
    s = sub.add_parser("yolo"); s.add_argument("path"); s.add_argument("--keep", nargs="+", required=True)
    s.add_argument("--out", default="yolo_labels"); s.set_defaults(f=cmd_yolo)
    a = p.parse_args(); a.f(a)
