# Control gate (model-level branches)

- checkpoint `data/ckpt/l1_x0_pilot2/best.pt` | split val | 50 states | 5 chunks | 1 sampler step
- LEFT/RIGHT accuracy: **6.00%** (95% CI 0.00-0.14)
- JUMP/NOOP accuracy: **24.00%** (95% CI 0.12-0.36)

Gates (>=80%): {"left_right_ge_0.8": false, "jump_ge_0.8": false}

Note: model-level branches; engine same-state branch test pending.
