#!/usr/bin/env python3
"""Draw YOLO labels on dataset images to check alignment, prioritising photos with unusual EXIF orientation.

  python tools/preview_labels.py --yolo data/yolo --out data/yolo_preview --n 8 --special 12
"""
import argparse, random, re
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageOps


def load_names(yaml_path):
    names, on = {}, False
    for line in Path(yaml_path).read_text().splitlines():
        if line.startswith("names:"):
            on = True; continue
        m = re.match(r"\s+(\d+):\s*(.+)$", line)
        if on and m:
            names[int(m.group(1))] = m.group(2).strip()
    return names


def font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yolo", default="data/yolo")
    ap.add_argument("--out", default="data/yolo_preview")
    ap.add_argument("--n", type=int, default=8, help="random images per split")
    ap.add_argument("--special", type=int, default=12, help="images per split with EXIF orientation other than 1")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    yolo, out = Path(a.yolo), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    names, rng = load_names(yolo / "data.yaml"), random.Random(a.seed)

    for split in ("train", "val", "test"):
        imgs = sorted(p for p in (yolo / "images" / split).glob("*.*"))
        orient = {p: Image.open(p).getexif().get(0x0112, 1) for p in imgs}
        special = [p for p in imgs if orient[p] != 1]
        rest = [p for p in imgs if orient[p] == 1]
        pick = rng.sample(special, min(a.special, len(special))) + rng.sample(rest, min(a.n, len(rest)))
        for p in pick:
            im = ImageOps.exif_transpose(Image.open(p)).convert("RGB")   # same view the loader uses
            s = min(1.0, 1400 / max(im.size)); im = im.resize((int(im.width * s), int(im.height * s)))
            W, H = im.size
            d, f = ImageDraw.Draw(im), font(22)
            lab = yolo / "labels" / split / (p.stem + ".txt")
            for line in lab.read_text().split("\n"):
                if not line.strip():
                    continue
                c, xc, yc, w, h = line.split(); xc, yc, w, h = (float(v) for v in (xc, yc, w, h))
                box = [(xc - w / 2) * W, (yc - h / 2) * H, (xc + w / 2) * W, (yc + h / 2) * H]
                d.rectangle(box, outline=(220, 0, 0), width=2)
                d.text((box[0], max(0, box[1] - 24)), names.get(int(c), c), fill=(220, 0, 0), font=f)
            im.save(out / f"{split}__orient{orient[p]}__{p.stem}.jpg")
        print(f"{split}: {len(pick)} previews ({min(a.special, len(special))} with unusual orientation; {len(special)} such images in split)")
    print(f"wrote previews to {out}")


if __name__ == "__main__":
    main()
