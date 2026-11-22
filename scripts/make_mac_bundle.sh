#!/bin/bash
# Build the compact Mac pilot kit (validation-eligible subset + metadata + banks + manifest).
# Usage: ./scripts/make_mac_bundle.sh [OUT_DIR]
set -euo pipefail
G="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${1:-/tmp}"
cd "$G"
python3 - "$G" "$OUT" <<'PY'
import sys, pathlib, shutil, tarfile, hashlib
import numpy as np
G, OUT = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
root = G / "data/supertux_l1_48"
W = OUT / "mac_bundle"
if W.exists(): shutil.rmtree(W)
W.mkdir(parents=True)
NEED = 116  # 5.8 s span incl. context: C=16 + 25 chunks * 4

def span_ok(mask_path, need):
    if not mask_path.is_file(): return False
    try:
        m = np.load(mask_path)
    except Exception:
        return False
    if len(m) < need: return False
    run = 0
    for v in m:
        run = run + 1 if v else 0
        if run >= need: return True
    return False

def first_start(mask_path, need):
    m = np.load(mask_path)
    run = 0
    for i, v in enumerate(m):
        run = run + 1 if v else 0
        if run >= need: return i - need + 1
    return None

def select(split, eval_split, n, need=NEED):
    files = sorted((root / "shards" / split).glob("*.npy"))
    good = [f for f in files if span_ok(root / "valid" / eval_split / f.name, need)]
    pick = good[::max(1, len(good) // n)][:n] if good else []
    if len(pick) < max(2, n // 2):  # relax if too few
        rest = [f for f in files if f not in pick]
        pick += rest[::max(1, len(rest) // (n - len(pick)))][: n - len(pick)]
    return pick, good

def copy_run(f, split, subs):
    for sub, sp in subs:
        src = root / sub / sp / f.name
        if not src.exists(): continue
        dst = W / "data/supertux_l1_48" / sub / sp / f.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)

train, train_good = select("train", "val", 12)
test, test_good = select("test", "test", 8)
for f in train:
    copy_run(f, "train", (("shards","train"),("valid","train"),("valid","val"),
                          ("actions","train"),("actions","val")))
for f in test:
    copy_run(f, "test", (("shards","test"),("valid","test"),("actions","test")))
# dataset metadata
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
# Mac-specific frozen drift manifest (span 76 = C16 + 15*4)
(W / "reports").mkdir(parents=True, exist_ok=True)
clips = []
for f in sorted(train, key=lambda p: p.name):
    st = first_start(root / "valid" / "val" / f.name, 76)
    if st is None: continue
    clips.append({"file": str(pathlib.Path("data/supertux_l1_48/shards/train") / f.name),
                  "start": int(st), "run": f.stem})
mac_manifest = {"need": 76, "split": "val", "clips": clips}
(W / "reports/clips_val_15_mac.json").write_text(__import__("json").dumps(mac_manifest, indent=1))
shutil.copy2(G / "reports/clips_val_15.json", W / "reports/clips_val_15.json")
# single kit tarball
tar = OUT / "gamewm_mac_kit.tar"
with tarfile.open(tar, "w") as t:
    for p in sorted(W.rglob("*")):
        if p.is_file(): t.add(p, arcname=p.relative_to(W))
h = hashlib.sha256()
with open(tar, "rb") as f:
    for chunk in iter(lambda: f.read(1 << 20), b""): h.update(chunk)
(OUT / "gamewm_mac_kit.sha256").write_text(h.hexdigest() + "\n")
print("train runs", len(train), "with >=116 val-valid:", len(train_good))
print("test runs", len(test), "with >=116 test-valid:", len(test_good))
print("mac drift clips:", len(clips))
print("wrote", tar, tar.stat().st_size, "sha256", h.hexdigest())
PY
