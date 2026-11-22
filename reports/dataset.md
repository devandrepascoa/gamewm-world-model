# SuperTux dataset

- resolution: **128x96**, 20 fps
- levels: **206** (175 train / 31 test)
- frames: **376,627** (~313.9 minutes of gameplay)
- bot-finished levels: **3/206**
- problems: **0**

## Per world

| world | levels | frames | finished |
|---|---|---|---|
| bonus1 | 22 | 40,926 | 1 |
| bonus2 | 28 | 52,087 | 1 |
| bonus3 | 42 | 81,312 | 0 |
| bonus4 | 27 | 45,484 | 0 |
| christmas2016 | 3 | 4,435 | 0 |
| community2016 | 18 | 34,264 | 0 |
| halloween2014 | 5 | 9,367 | 0 |
| misc | 1 | 2,087 | 0 |
| revenge_in_redmond | 6 | 13,128 | 0 |
| world1 | 27 | 48,123 | 1 |
| world2 | 27 | 45,414 | 0 |

## Notes

- Shards: `shards/<split>/<level>.npy`, uint8 `(T, H, W, 3)`.
- Actions: `actions/<split>/<level>.npy`, int64 `(T,)`; bit 0 left, 1 right,
  2 jump, 3 action(run), 4 down, 5 up.
- Split is by level (deterministic sorted tail), never by frame.
