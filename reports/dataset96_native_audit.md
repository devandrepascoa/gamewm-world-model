# Native 96x64/16Hz dataset audit

{
 "inventory_matches": true,
 "alignment_ok": true,
 "clean_train_intervals_ge_100k": true,
 "every_id_ge_500_clean": true,
 "jump_ge_5k_each_pool": true,
 "reversal_ge_5k_each_pool": true,
 "val_masks_present": true
}

## train
- runs 852 frames 950582 valid 100.0%
- clean 804014 mixed 146568 (15.4%)
- clean per ID {'0': 26078, '1': 149944, '2': 15850, '3': 175697, '4': 2718, '5': 15991, '6': 3338, '7': 12767, '8': 19495, '9': 213491, '10': 24502, '11': 144143} missing []
- jump clean 22542 reversal clean 2926 | unmixed jump 22542 reversal 2926
- per-pool event windows (L=5/6/7): L5=jump 56272/rev 6449/span 6550/win 393738 L6=jump 62316/rev 6498/span 6632/win 322478 L7=jump 67320/rev 6228/span 6377/win 262162
- horizons {'1s': 852, '3s': 852, '5s': 852, '30s': 804} val-mask runs 852

## test
- runs 109 frames 87396 valid 100.0%
- clean 79372 mixed 8024 (9.2%)
- clean per ID {'0': 3626, '1': 9285, '2': 126, '3': 9913, '5': 1338, '7': 1115, '8': 794, '9': 30760, '10': 1536, '11': 20879} missing ['4', '6']
- jump clean 2032 reversal clean 229 | unmixed jump 2032 reversal 229
- per-pool event windows (L=5/6/7): L5=jump 6106/rev 674/span 676/win 52980 L6=jump 7173/rev 751/span 754/win 47170 L7=jump 8168/rev 803/span 806/win 41777
- horizons {'1s': 109, '3s': 109, '5s': 109, '30s': 83} val-mask runs 109

## alignment
{
 "checked": 961,
 "frames_ok": 961,
 "deltas_ok": 961,
 "max_abs_delta_dev": 0
}
**launch_blocked = False**