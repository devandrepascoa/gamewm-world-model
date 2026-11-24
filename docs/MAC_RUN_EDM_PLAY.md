# Run the world model in `edm_play` on macOS

Checkpoint: `edm96_world/ckpt_0040000.pt` (step 40,000; val 34.456 / test 34.771).
Seed clip: `runs_l1_run_006`, frame 56 (Tux sprinting right at 325 px/s).
All commands are copy-paste, no `#` comments.

## 1. Clone the branch

```zsh
mkdir -p ~/IdeaProjects
cd ~/IdeaProjects
git clone -b m5/run-edm-play-40k git@github.com:devandrepascoa/gamewm-world-model.git
cd gamewm-world-model
```

## 2. Download the checkpoint and the seed clip (presigned, valid 7 days)

```zsh
mkdir -p data/ckpt
curl -L -o data/ckpt/ckpt_0040000.pt "https://4c52a530606031af4f6ca06e32ca1ec5.r2.cloudflarestorage.com/gamewm-mac/inference/ckpt_0040000.pt?X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Credential=8eb3cfb62490eeb96ec6bd6e6ed2a22a%2F20261124%2Fauto%2Fs3%2Faws4_request&X-Amz-Date=20261124T230543Z&X-Amz-Expires=604800&X-Amz-SignedHeaders=host&X-Amz-Signature=9fe8da87452bd5d20cd23d4f1137116f5bae0c9f367f0f8d1dffe1db5e11040b"
```

```zsh
mkdir -p data/supertux_l1_96_16/shards/train data/supertux_l1_96_16/actions/train
curl -L -o data/supertux_l1_96_16/shards/train/runs_l1_run_006.npy "https://4c52a530606031af4f6ca06e32ca1ec5.r2.cloudflarestorage.com/gamewm-mac/inference/data/supertux_l1_96_16/shards/train/runs_l1_run_006.npy?X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Credential=8eb3cfb62490eeb96ec6bd6e6ed2a22a%2F20261124%2Fauto%2Fs3%2Faws4_request&X-Amz-Date=20261124T230543Z&X-Amz-Expires=604800&X-Amz-SignedHeaders=host&X-Amz-Signature=6de475b9b9518e2604ed11cacca301a1dc5923069951d55a754a639c8041e154"
```

```zsh
curl -L -o data/supertux_l1_96_16/actions/train/runs_l1_run_006.npy "https://4c52a530606031af4f6ca06e32ca1ec5.r2.cloudflarestorage.com/gamewm-mac/inference/data/supertux_l1_96_16/actions/train/runs_l1_run_006.npy?X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Credential=8eb3cfb62490eeb96ec6bd6e6ed2a22a%2F20261124%2Fauto%2Fs3%2Faws4_request&X-Amz-Date=20261124T230544Z&X-Amz-Expires=604800&X-Amz-SignedHeaders=host&X-Amz-Signature=f4d5b05f96e4817b7937b776e6386bab3b11bab17498ff63d1c8f9aaf6b15451"
```

## 3. Check the downloads

```zsh
ls -lh data/ckpt/ckpt_0040000.pt data/supertux_l1_96_16/shards/train/runs_l1_run_006.npy data/supertux_l1_96_16/actions/train/runs_l1_run_006.npy
```

```zsh
shasum -a 256 data/ckpt/ckpt_0040000.pt
```

## 4. Python environment

```zsh
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install "numpy" "pyyaml" "tqdm" "torch" "opencv-python" "pygame>=2.5"
```

## 5. Verify the model and MPS

```zsh
GAMEWM_ROOT=$PWD PYTHONPATH=$PWD/src .venv/bin/python -c "import torch, gamewm; print('torch', torch.__version__, 'mps', torch.backends.mps.is_available()); print('repo ok')"
```

## 6. Run the demo (interactive window)

```zsh
cd ~/IdeaProjects/gamewm-world-model
GAMEWM_ROOT=$PWD PYTHONPATH=$PWD/src .venv/bin/python -m gamewm.scripts.edm_play --ckpt data/ckpt/ckpt_0040000.pt --steps 3 --scale 6 --clip-file data/supertux_l1_96_16/shards/train/runs_l1_run_006.npy --start 56 --device mps
```

## 7. Same run headless (writes an mp4, no window)

```zsh
cd ~/IdeaProjects/gamewm-world-model
GAMEWM_ROOT=$PWD PYTHONPATH=$PWD/src .venv/bin/python -m gamewm.scripts.edm_play --ckpt data/ckpt/ckpt_0040000.pt --steps 3 --scale 4 --clip-file data/supertux_l1_96_16/shards/train/runs_l1_run_006.npy --start 56 --device mps --headless --seconds 6 --out ~/Desktop/edm96_ckpt40k.mp4
```

## 8. Open the video

```zsh
open ~/Desktop/edm96_ckpt40k.mp4
```

## 9. Standstill start (the seed where LEFT works)

```zsh
cd ~/IdeaProjects/gamewm-world-model
GAMEWM_ROOT=$PWD PYTHONPATH=$PWD/src .venv/bin/python -m gamewm.scripts.edm_play --ckpt data/ckpt/ckpt_0040000.pt --steps 3 --scale 6 --clip-file data/supertux_l1_96_16/shards/train/runs_l1_run_006.npy --start 271 --device mps
```

## 10. Refresh the presigned links when they expire (run on the server, not the Mac)

```zsh
rclone link r2:gamewm-mac/inference/ckpt_0040000.pt --expire 168h
```

```zsh
rclone link r2:gamewm-mac/inference/data/supertux_l1_96_16/shards/train/runs_l1_run_006.npy --expire 168h
```

```zsh
rclone link r2:gamewm-mac/inference/data/supertux_l1_96_16/actions/train/runs_l1_run_006.npy --expire 168h
```

## Controls

`←`/`→` LEFT/RIGHT, `space` JUMP, `a` ACTION, `↑`/`↓` unused bits, `r` reset to the seed, `q` or `Esc` quit.

## What to expect

RIGHT/LEFT move the world; RIGHT is the direction this checkpoint learned best (measured: pan separation 0.08 → 0.52 px/frame after coverage training, retained from 30k to 40k). LEFT from a sprint is still weak — the world keeps moving right while Tux runs left, so he leaves the frame after 2–3 s. LEFT from a standstill is the case that works (use step 9).
