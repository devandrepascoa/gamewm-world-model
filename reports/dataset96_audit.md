# 96x64/16Hz dataset L0 audit (v8 rule)

i(k)=floor((4k+1)/3); labels [lo,hi); validity [lo,hi]

## train
- inventory 851 (ok=True) | valid intervals 800801 | clean 756966 (94.5%)
- L0-clean horizons {'1s': 758, '3s': 618, '5s': 152, '30s': 5} | validity-only horizons {'1s': 837, '3s': 829, '5s': 821, '30s': 344}
- clean per ID {'0': 22930, '1': 174633, '2': 15363, '3': 174500, '4': 3238, '5': 42285, '6': 2214, '7': 27345, '8': 22052, '9': 146621, '10': 27597, '11': 98188} | missing []
- events by clip length {'5': {'jump': 244197, 'reversal': 41148, 'windows': 575774}, '6': {'jump': 290963, 'reversal': 48080, 'windows': 535720}, '7': {'jump': 336276, 'reversal': 54172, 'windows': 508038}}
- content sha dc4367b67abd2b30e7736cf6dd79e37190cf72e29fb505082a6c144f8258e2c0

## val
- inventory 851 (ok=True) | valid intervals 66534 | clean 62576 (94.1%)
- L0-clean horizons {'1s': 401, '3s': 42, '5s': 2, '30s': 0} | validity-only horizons {'1s': 463, '3s': 273, '5s': 142, '30s': 0}
- clean per ID {'0': 2013, '1': 3544, '2': 2245, '3': 4291, '4': 456, '5': 3051, '6': 330, '7': 2595, '8': 3488, '9': 15107, '10': 5655, '11': 19801} | missing []
- events by clip length {'5': {'jump': 19070, 'reversal': 3734, 'windows': 43322}, '6': {'jump': 22050, 'reversal': 4239, 'windows': 39160}, '7': {'jump': 24721, 'reversal': 4657, 'windows': 36062}}
- content sha 82813f25620798a7703e928c07de3d13cb05efef8dcb7cca34a050f428f177d9

## test
- inventory 109 (ok=True) | valid intervals 27993 | clean 26021 (93.0%)
- L0-clean horizons {'1s': 61, '3s': 33, '5s': 4, '30s': 0} | validity-only horizons {'1s': 94, '3s': 71, '5s': 53, '30s': 14}
- clean per ID {'0': 1793, '1': 4038, '2': 795, '3': 4085, '5': 1745, '7': 2133, '8': 610, '9': 4822, '10': 1439, '11': 4561} | missing ['4', '6']
- events by clip length {'5': {'jump': 6838, 'reversal': 1896, 'windows': 18045}, '6': {'jump': 8037, 'reversal': 2244, 'windows': 16241}, '7': {'jump': 9354, 'reversal': 2571, 'windows': 15370}}
- content sha 9b810e143123c93a5ff2b4c8c7ba461241ea0fb748886b21efe5ac08e715b0ca

## Launch gate
{
 "inventory_matches_pinned": true,
 "clean_train_intervals_ge_100k": true,
 "every_id_ge_500_clean": true,
 "clip5_jump_ge_5k": true,
 "clip5_reversal_ge_5k": true,
 "clip6_jump_ge_5k": true,
 "clip6_reversal_ge_5k": true,
 "clip7_jump_ge_5k": true,
 "clip7_reversal_ge_5k": true
}
- **launch_blocked = False**