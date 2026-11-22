# Inverse-dynamics probe

pairs: train 45000, test 12000 (gap=1 frames)

| key | train acc | test acc | majority baseline |
|---|---|---|---|
| LEFT | 0.864 | 0.931 | 0.918 |
| RIGHT | 0.823 | 0.853 | 0.639 |
| JUMP | 0.767 | 0.802 | 0.503 |
| ACTION | 0.829 | 0.776 | 0.776 |
| DOWN | 0.909 | 0.889 | 0.889 |
| UP | 0.956 | 0.971 | 0.971 |

mean test acc: 0.870
