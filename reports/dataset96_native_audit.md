# Native 96x64/16Hz dataset audit

{
 "inventory_matches": true,
 "alignment_ok": true,
 "clean_train_intervals_ge_100k": true,
 "every_id_ge_500_clean": true,
 "jump_ge_5k_each_pool": true,
 "reversal_ge_5k_each_pool": true,
 "val_masks_present": true,
 "val_isolation_ok": true,
 "valid_fraction_sane": true
}

## train
- runs 849 frames 945413 valid 83.7%
- clean 668675 mixed 146402 (18.0%)
- clean per ID {'0': 19210, '1': 140651, '2': 12396, '3': 164422, '4': 2139, '5': 13280, '6': 2582, '7': 10282, '8': 14614, '9': 163557, '10': 18481, '11': 107061} missing []
- jump clean 18943 reversal clean 2365 | unmixed jump 22390 reversal 2922
- per-pool event windows (L=5/6/7): L5=jump 46367/rev 5376/span 5450/win 310150 L6=jump 51448/rev 5502/span 5602/win 249143 L7=jump 55824/rev 5372/span 5485/win 196724
- val-isolation overlap frames 0
- horizons {'1s': 836, '3s': 827, '5s': 825, '30s': 333} val-mask runs 490

## test
- runs 109 frames 87396 valid 29.1%
- clean 22803 mixed 8101 (26.2%)
- clean per ID {'0': 611, '1': 3131, '2': 120, '3': 3583, '5': 769, '7': 752, '8': 206, '9': 7794, '10': 530, '11': 5307} missing ['4', '6']
- jump clean 604 reversal clean 203 | unmixed jump 2032 reversal 229
- per-pool event windows (L=5/6/7): L5=jump 1755/rev 596/span 596/win 13545 L6=jump 2058/rev 665/span 665/win 11668 L7=jump 2333/rev 709/span 709/win 9893
- val-isolation overlap frames 0
- horizons {'1s': 91, '3s': 68, '5s': 49, '30s': 11} val-mask runs 0

## alignment
{
 "checked": 958,
 "frames_ok": 958,
 "deltas_ok": 958,
 "max_abs_delta_dev": 0
}
**launch_blocked = False**