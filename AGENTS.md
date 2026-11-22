# AGENTS.md — environment capabilities & credentials

This file describes what the agent can use in this workspace. Anything here is
available to every future session; do not re-discover it.

## Machines

| Machine | Access | Notes |
|---|---|---|
| `pascoaserver` (this host) | local shell | workspace: `/home/pascoaserver/Documents/deepseek-harness/default-workspace`; main DSH server |
| `andrepascoa-NH5x-7xDPx` ("pascoa laptop") | `ssh laptop` (user `andrepascoa`) / `ssh laptop-root` (root) via Cloudflare tunnel `laptop.pascoa.org` | **RTX 3060 Laptop, 6 GB VRAM** (CUDA), 30 GB RAM, temperature-sensitive; runs all training; lid-close suspend masked |

Laptop conventions: long jobs **must** be detached (`/home/andrepascoa/Documents/deepseek-harness/default-workspace/gamewm/scripts/detach.sh <log> <cmd>`), never foreground; dashboard on `:7860`; gamewm repo at
`/home/andrepascoa/Documents/deepseek-harness/default-workspace/gamewm` (private GitHub
`devandrepascoa/gamewm-world-model`).

## Cloudflare CLI & API (full permissions)

- `wrangler` available on server (`npx wrangler@latest`) and installed globally on the laptop (`wrangler`, v4).
- API credentials (chmod 600, do not print/commit):
  **`~/.config/cloudflare/tokens.env`**
  - `CLOUDFLARE_API_TOKEN`, `CLOUDFLARE_ACCOUNT_ID`
  - validated with `wrangler whoami`: accounts **andre@pascoa.org** (`4c52a5…`) and **paulo@pascoa.org** (`38e3a5…`)
  - full account permissions incl. **API token creation** (`/user/tokens`, `/accounts/.../tokens`), R2 bucket admin, DNS, Workers, tunnels.
- **R2 S3 credentials** (Access Key ID / Secret / endpoint / bucket / public URL):
  **`~/.config/cloudflare/r2.env`**
  - bucket `gamewm-mac`, account `4c52a530606031af4f6ca06e32ca1ec5`, endpoint
    `https://4c52a530606031af4f6ca06e32ca1ec5.r2.cloudflarestorage.com`
  - **bucket is private** (public dev URL disabled): share large files with **presigned URLs**
    (`rclone link r2:<bucket>/<key> --expire 168h`). Default: chat only. User-approved exception:
    the Mac kit URL + sha256 ARE committed in `gamewm/docs/M5_PRO_PLAN.md` (with expiry note).
  - on the laptop this is also wired as rclone remote **`r2:`** (config `~/.config/rclone/rclone.conf`)
  - **wrangler limitations**: `wrangler r2 object put` refuses files > 300 MiB → for larger
    files use **rclone against the S3 API** (multipart): `rclone copy <file> r2:<bucket>/ --s3-chunk-size 64M --s3-upload-concurrency 8 --transfers 2 --stats 20s --stats-one-line -v`
  - other rclone remote: `gdrive:` (Google Drive, used for fallback transfers)

## Credentials policy

- Secrets live only in `~/.config/cloudflare/*.env` (server) and mirrored to the laptop
  `~/.config/cloudflare/` / rclone config. Never commit them, never echo values.
- Use `set -a; . ~/.config/cloudflare/r2.env; set +a` (or `tokens.env`) to load.
- S3 keys were provided by the user on 2026-11-22 for the `gamewm-mac` transfer; rotate if leaked.

## Useful file links

- R2/S3 credentials: `~/.config/cloudflare/r2.env`
- Cloudflare API tokens: `~/.config/cloudflare/tokens.env`
- rclone config (laptop): `~/.config/rclone/rclone.conf` (remote `r2`)
- gamewm repo (laptop): `~/Documents/deepseek-harness/default-workspace/gamewm`
- M5 Pro plan: `gamewm/docs/M5_PRO_PLAN.md`; status: `gamewm/docs/STATUS.md`
- Codex review session (same session for all reviews): `01a200a8-009d-7280-a9ed-dbb5baf3858b`

## Goals (binding)

`docs/goals/` holds the versioned, binding project goal. **The active goal is the
highest-numbered file in that folder** (latest by name, e.g. `2026-11-22_04_action-first-gating.md`).

- Read the active goal file before planning any run/evaluation. Requirements in it (render, certified
  action gates, 3–5 s stability thresholds, mandatory long run, scope exclusions, checkpoint lineage,
  measurement rules) are acceptance criteria, not suggestions.
- When goals change, ADD a new file to `docs/goals/` (never rewrite/delete past goals) with date,
  status, what changed and why, and the full current goal text.
- Record the change in `docs/investigations/11_goal_history.md` and reference the active goal version
  in current investigations/experiments.
- Docs-only; no codex review needed for goal documents, but they must stay consistent with reality.

## Investigation log (mandatory)

`docs/investigations/` is the scientific chain of thought of this project: hypotheses,
experiments, results, decisions, failures, metrics ledger, and current state. It must be kept
**current** — another model must be able to resume from the repository alone.

- Update it whenever you finish a significant experiment, make a decision, discover a bug/failure,
  or change the current plan. Append to the relevant file and refresh
  `docs/investigations/10_current_state_and_next.md` + `08_metrics_ledger.md` with new numbers.
- Record the *why* (hypothesis, evidence, alternative rejected), not just the *what*.
- Never leave a claim in the repo that is withdrawn; mark withdrawn numbers as withdrawn.
- Keep `docs/investigations/README.md` reading order accurate.
- Docs-only changes do not require the codex review loop; code/config changes do.

## Copy-paste command blocks

The user's interactive shell is **zsh with comments disabled** — inline `#` comments in a
copy-paste block are passed as arguments (e.g. `wc: #: open: No such file`) and break commands.
Therefore: **never put `#` comments inside copy-paste command blocks** given to the user. Put all
explanations in prose around the block, keep blocks clean and directly runnable, and prefer one
command per line. Heredocs (`<<'PY'`) are fine; inline comments are not.

## Standing rules

0. **Detached jobs survive the conversation.** Stopping/interrupting a turn only kills the
   foreground `ssh`/command; anything launched with `scripts/detach.sh` (training, dashboard,
   pipelines, uploads) keeps running on the laptop. Before relaunching, **verify** with
   `ssh laptop 'pgrep -af "<job>"'` / log tails — do not assume a job died.
1. GPU or nothing for gamewm training/evals (CUDA or Apple MPS; CPU raises).
2. Every gamewm code/config change goes through the codex review loop until approved.
   User instruction 2026-11-22 (latest): ALL reviews use **gpt-6.2-sol, reasoning medium**
   in the standing session (`codex exec resume 01a200a8-009d-7280-a9ed-dbb5baf3858b
   -c model=gpt-6.2-sol -c model_reasoning_effort=medium - < prompt.txt`). Do not spawn
   gpt-6.2-astra sessions (quota churn).
3. Long-running work: detached (`setsid nohup`) on the laptop; report logs/paths, never block.
4. Never expose public quick tunnels; use named Cloudflare tunnels / R2 for transfers.

## Mac (M5 Pro) offline pilot — manual, no remote access

- User's work machine: **MacBook Pro M5 Pro, 48 GB unified memory**, macOS + PyTorch **MPS**.
  It is **not reachable** by the agent; the user runs commands manually and pushes results.
- Repo clone on the Mac: `~/IdeaProjects/gamewm-world-model` (private GitHub repo).
- Plan + runbook (codex-approved): `gamewm/docs/M5_PRO_PLAN.md`.
  GPU-only policy applies: `python -c "import gamewm.platform as p; print(p.get_device())"` must print `mps`.
- **Data transfer Mac ⇄ cloud:** use R2 bucket `gamewm-mac` (S3 creds above).
  Large files: upload from the laptop with the rclone `r2:` remote (multipart, no 300 MiB cap),
  then share a **presigned link** (`rclone link r2:gamewm-mac/<key> --expire 168h`). Default is
  chat only; the committed Mac-kit URL below is the user-approved exception.
- **Single published key:** `gamewm_mac_kit.tar` (~297 MB: 20 train + 12 test validation-eligible
  runs, required dataset metadata, engine bank, 5 s and 10 s Mac clip manifests). Its presigned
  URL + sha256 are committed in `gamewm/docs/M5_PRO_PLAN.md` §2 (user-approved exception;
  expires 2026-11-29, regenerate with `rclone link r2:gamewm-mac/gamewm_mac_kit.tar --expire 168h`).
  **No checkpoint is shipped for the from-scratch Mac pilot.**
- Mac results are committed by the user to branch `m5/<date>` (`results/` + `reports/`); the
  run is a 1–3 h wall-clock pilot (day-long later), reported against G1 render / G2 action bank /
  G3 stability with the 5 s floor, 10 s target, 30 s ideal horizon ladder.
