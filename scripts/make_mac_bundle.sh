#!/bin/bash
# Build the compact Mac pilot kit (validation-eligible subset incl. 10 s-span runs + metadata + banks).
# Usage: ./scripts/make_mac_bundle.sh [OUT_DIR]
set -euo pipefail
G="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${1:-/tmp}"
cd "$G"
python3 - "$G" "$OUT" <<'PY'
import sys, pathlib, shutil, tarfile, hashlib, json
import numpy as np
G, OUT = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
root = G / "data/supertux_l1_48"
W = OUT / "mac_bundle"
if W.exists(): shutil.rmtree(W)
W.mkdir(parents=True)
NEED5, NEED10 = 116, 216  # 5 s span (25 chunks) / 10 s span (50 chunks); incl. C=16

def span(mask_path):
    if not mask_path.is_file(): return 0
    try: m = np.load(mask_path).astype(bool)
    except Exception: return 0
    b = np.diff(np.r_[False, m, False].astype(int))
    a = np.flatnonzero(b == 1); z = np.flatnonzero(b == -1)
    return int(max(z - a, default=0))

def first_start(mask_path, need):
    m = np.load(mask_path).astype(bool)
    run = 0
    for i, v in enumerate(m):
        run = run + 1 if v else 0
        if run >= need: return i - need + 1
    return None

def select(split, eval_split, n5, n10):
    files = sorted((root / "shards" / split).glob("*.npy"))
    spans = {f: span(root / "valid" / eval_split / f.name) for f in files}
    e5 = [f for f in files if spans[f] >= NEED5]
    e10 = [f for f in files if spans[f] >= NEED10]
    p5 = e5[::max(1, len(e5) // n5)][:n5] if e5 else []
    p10 = e10[::max(1, len(e10) // n10)][:n10] if e10 else []
    chosen = list(dict.fromkeys(p5 + p10))
    return chosen, len(e5), len(e10), spans

def copy_run(f, split, subs):
    for sub, sp in subs:
        src = root / sub / sp / f.name
        if not src.exists(): continue
        dst = W / "data/supertux_l1_48" / sub / sp / f.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)

train, t5, t10, train_spans = select("train", "val", 12, 8)
test, s5, s10, test_spans = select("test", "test", 8, 4)
for f in train:
    copy_run(f, "train", (("shards","train"),("valid","train"),("valid","val"),
                          ("actions","train"),("actions","val")))
for f in test:
    copy_run(f, "test", (("shards","test"),("valid","test"),("actions","test")))
for name in ("event_frames.json", "manifest.json"):
    src = root / name
    if src.exists(): shutil.copy2(src, W / "data/supertux_l1_48" / name)
if (root / "novelty").exists():
    shutil.copytree(root / "novelty", W / "data/supertux_l1_48" / "novelty")
(W / "data/engine_bank").mkdir(parents=True, exist_ok=True)
for f in (G / "data/engine_bank").glob("*.npz"):
    if f.name in ("l1_branch_bank.npz", "l1_branch_bank_v10_distinct.npz"):
        shutil.copy2(f, W / "data/engine_bank" / f.name)
(W / "reports").mkdir(parents=True, exist_ok=True)
def manifest(need, tag, split_files, mask_split):
    clips = []
    for f in split_files:
        st = first_start(root / "valid" / mask_split / f.name, need)
        if st is None: continue
        clips.append({"file": str(pathlib.Path("data/supertux_l1_48/shards/" +
                       ("train" if mask_split == "val" else "test")) / f.name),
                      "start": int(st), "run": f.stem})
    out = {"need": need, "split": "val", "clips": clips}
    (W / "reports" / f"clips_{tag}_mac.json").write_text(json.dumps(out, indent=1))
    return len(clips)
c5 = manifest(76, "val_15", train, "val")
c10 = manifest(216, "val_50", train, "val")
c5t = manifest(76, "test_15", test, "test")
shutil.copy2(G / "reports/clips_val_15.json", W / "reports/clips_val_15.json")
tar = OUT / "gamewm_mac_kit.tar"
with tarfile.open(tar, "w") as t:
    for p in sorted(W.rglob("*")):
        if p.is_file(): t.add(p, arcname=p.relative_to(W))
h = hashlib.sha256()
with open(tar, "rb") as f:
    for chunk in iter(lambda: f.read(1 << 20), b""): h.update(chunk)
(OUT / "gamewm_mac_kit.sha256").write_text(h.hexdigest() + "\n")
print(f"train runs {len(train)} (5s-eligible {t5}, 10s-eligible {t10})")
print(f"test runs {len(test)} (5s-eligible {s5}, 10s-eligible {s10})")
print(f"mac clips: 5s(val)={c5} 10s(val)={c10} 5s(test)={c5t}")
print("wrote", tar, tar.stat().st_size, "sha256", h.hexdigest())
PY
