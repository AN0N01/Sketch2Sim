#!/usr/bin/env python3
"""Pack data/yolo into a compact zip for Colab.

  python tools/pack_for_colab.py --yolo data/yolo --out data/yolo_colab.zip --max-side 1280

For each image: apply EXIF rotation (so the pixels are upright), downscale so the longest side <= --max-side,
strip EXIF, save as JPEG. Labels are normalized (0-1), so they stay valid after resizing.
data.yaml is rewritten with path: /content/yolo (where the Colab notebook unzips it).
"""
import argparse, shutil, re
from pathlib import Path
from PIL import Image, ImageOps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yolo", default="data/yolo")
    ap.add_argument("--out", default="data/yolo_colab.zip")
    ap.add_argument("--max-side", type=int, default=1280)
    ap.add_argument("--quality", type=int, default=90)
    ap.add_argument("--colab-path", default="/content/yolo")
    a = ap.parse_args()

    src, zip_out = Path(a.yolo), Path(a.out)
    tmp = zip_out.parent / "_colab_tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    dst = tmp / "yolo"
    n, before, after = 0, 0, 0
    for split in ("train", "val", "test"):
        (dst / "images" / split).mkdir(parents=True)
        (dst / "labels" / split).mkdir(parents=True)
        for p in sorted((src / "images" / split).glob("*.*")):
            im = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
            if max(im.size) > a.max_side:
                s = a.max_side / max(im.size)
                im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
            im.save(dst / "images" / split / f"{p.stem}.jpg", quality=a.quality)
            shutil.copy2(src / "labels" / split / f"{p.stem}.txt", dst / "labels" / split / f"{p.stem}.txt")
            before += p.stat().st_size
            after += (dst / "images" / split / f"{p.stem}.jpg").stat().st_size
            n += 1

    yaml = (src / "data.yaml").read_text()
    yaml = re.sub(r"^path:.*$", f"path: {a.colab_path}", yaml, flags=re.M)
    (dst / "data.yaml").write_text(yaml)

    base = str(zip_out.with_suffix(""))
    shutil.make_archive(base, "zip", root_dir=tmp, base_dir="yolo")
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"{n} images: {before/1e6:.0f} MB -> {after/1e6:.0f} MB (images only)")
    print(f"wrote {zip_out} ({zip_out.stat().st_size/1e6:.0f} MB)")


if __name__ == "__main__":
    main()
