"""Download and extract the MineRL Navigate dataset from Zenodo."""

import argparse
import urllib.request
import zipfile
from pathlib import Path

URL = "https://zenodo.org/api/records/12659939/files/MineRLNavigate-v0.zip/content"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    zp = out / "MineRLNavigate-v0.zip"
    if args.force or not zp.exists():
        def hook(n, bs, total):
            if total > 0:
                done = min(n * bs, total) / 1e9
                print(f"\r{done:6.3f}/{total / 1e9:6.3f} GB", end="", flush=True)

        urllib.request.urlretrieve(URL, zp, reporthook=hook)
        print()

    with zipfile.ZipFile(zp) as z:
        z.extractall(out / "extracted")
    print(f"extracted to {out / 'extracted'}")


if __name__ == "__main__":
    main()
