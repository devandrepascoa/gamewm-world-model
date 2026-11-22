# Goals — versioned, active goal lives in the newest file

This folder records the **binding objectives and constraints** for the project. When goals change,
add a NEW file; do not rewrite history.

## Convention

- File name: `YYYY-MM-DD_NN_short-slug.md` (NN increments per day).
- **The active goal is the highest-numbered file in this folder** (latest by name). Everything else
  is superseded but kept for the record.
- Every new goal file must state: date/time, status (ACTIVE / SUPERSEDED by …), what changed vs the
  previous goal and why, and the full goal text (requirements + hard constraints + measurement
  rules) so it is self-contained.
- Investigations must reference goal changes: `docs/investigations/11_goal_history.md` indexes
  them, and time-stamped experiment notes should say which goal version they were run under.
- The goal text is not optional flavour: requirements (render/action/stability), mandatory runs,
  scope exclusions (Mac), checkpoint lineage rules and measurement rules are binding acceptance
  criteria.

## Index

| file | status | summary |
|---|---|---|
| `2026-11-22_01_initial.md` | superseded | three acceptance goals (render, action gates, 3–5 s stability), 3060 training constraints |
| `2026-11-22_02_mac-out-of-scope.md` | superseded | hard constraint: assume the Mac/M5 pilot does not exist; 3060-only decisions |
| `2026-11-22_03_mandatory-long-run.md` | superseded | mandatory ≥6–10 h training run is a required deliverable (multi-day if slope positive) |
| `2026-11-22_04_action-first-gating.md` | **ACTIVE** | jump + walking must visibly work before the mandatory long run / scaling; certified action gate is a hard launch gate for the long run |

Active goal: `2026-11-22_04_action-first-gating.md`.
