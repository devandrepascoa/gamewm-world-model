#!/bin/bash
# Build the compact Mac pilot bundle (subset + metadata + banks + manifest) and optional ckpt tar.
# Usage: ./scripts/make_mac_bundle.sh [OUT_DIR]
set -euo pipefail
G="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${1:-/tmp}"
cd "$G"
python3 - "$G" "$OUT" <<'PY'
import sys, pathlib, shutil, tarfile
G, OUT = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
root = G / "data/supertux_l1_48"
W = OUT / "mac_bundle"
if W.exists(): shutil.rmtree(W)
W.mkdir(parents=True)
def pick(d, n):
    files = sorted((root / "shards" / d).glob("*.npy"))
    if not files: return []
    step = max(1, len(files) // n)
    return files[::step][:n]
for f in pick("train", 8):
    for sub, split in (("shards","train"),("valid","train"),("valid","val"),
                       ("actions","train"),("actions","val")):
        src = root / sub / split / f.name
        if src.exists():
            dst = W / "data/supertux_l1_48" / sub / split / f.name
            dst.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(src, dst)
for f in pick("test", 4):
    for sub, split in (("shards","test"),("valid","test"),("actions","test")):
        src = root / sub / split / f.name
        if src.exists():
            dst = W / "data/supertux_l1_48" / sub / split / f.name
            dst.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(src, dst)
# dataset root metadata required by WindowDataset (event weighting / manifest / dedup novelty)
for name in ("event_frames.json", "manifest.json"):
    src = root / name
    if src.exists(): shutil.copy2(src, W / "data/supertux_l1_48" / name)
if (root / "novelty").exists():
    shutil.copytree(root / "novelty", W / "data/supertux_l1_48" / "novelty")
# engine banks
(W / "data/engine_bank").mkdir(parents=True, exist_ok=True)
for f in (G / "data/engine_bank").glob("*.npz"):
    if f.name in ("l1_branch_bank.npz", "l1_branch_bank_v10_distinct.npz"):
        shutil.copy2(f, W / "data/engine_bank" / f.name)
(W / "reports").mkdir(parents=True, exist_ok=True)
shutil.copy2(G / "reports/clips_val_15.json", W / "reports/clips_val_15.json")
out_tar = OUT / "gamewm_mac_kit.tar"
with tarfile.open(out_tar, "w") as t:
    for p in sorted(W.rglob("*")):
        t.add(p, arcname=p.relative_to(W))
st = out_tar.stat()
import hashlib
h = hashlib.sha256()
with open(out_tar, "rb") as f:
    for chunk in iter(lambda: f.read(1 << 20), b""):
        h.update(chunk)
(OUT / "gamewm_mac_kit.sha256").write_text(h.hexdigest() + "\n")
print("wrote", out_tar, st.st_size, "bytes sha256", h.hexdigest())
PY
