"""Download CamVid (SegNet-Tutorial mirror, 701 images at 480x360, 11 classes) into data/camvid.

    python scripts/download_camvid.py --root data/camvid

Source: https://github.com/alexgkendall/SegNet-Tutorial (CamVid folder).  CamVid is released for
research use by the University of Cambridge (Brostow et al., 2008/2009) - cite it if you use it.
"""
import argparse
import io
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = "https://github.com/alexgkendall/SegNet-Tutorial/archive/refs/heads/master.zip"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default="data/camvid")
    p.add_argument("--url", default=URL)
    a = p.parse_args()
    root = Path(a.root)
    if (root / "train").exists() and any((root / "train").glob("*.png")):
        print(f"CamVid already present at {root}")
        return
    root.mkdir(parents=True, exist_ok=True)
    print(f"downloading {a.url} ...")
    buf = io.BytesIO()
    with urllib.request.urlopen(a.url) as r:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            buf.write(chunk)
            done += len(chunk)
            sys.stdout.write(f"\r  {done / 2**20:.1f} MB" + (f" / {total / 2**20:.1f} MB" if total else ""))
            sys.stdout.flush()
    print("\nextracting CamVid ...")
    with zipfile.ZipFile(buf) as z:
        members = [m for m in z.namelist() if "/CamVid/" in m and m.endswith(".png")]
        for m in members:
            rel = Path(m.split("/CamVid/", 1)[1])
            dest = root / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            with z.open(m) as src, open(dest, "wb") as dst:
                shutil.copyfileobj(src, dst)
    counts = {s: len(list((root / s).glob("*.png"))) for s in ("train", "val", "test") if (root / s).exists()}
    print(f"done: {counts} -> {root}")


if __name__ == "__main__":
    main()
