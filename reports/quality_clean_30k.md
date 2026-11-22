# Quality evaluation

- ckpt `data/ckpt/l1_clean60k_keep30k/ckpt_0030000.pt` | 12 clips | span 116 frames (5.8s)
- h1-h4 PSNR 26.37 | SSIM 0.905 | LPIPS 0.035 | grad-ratio 0.850 | edge-L1 0.0251
- moving-region grad-ratio 0.7333843930075833 | edge-L1 0.08137244689795704 | coverage 0.4955471994148361

- 1.0s: free 19.86 dB / repeat 17.98 dB / reset 23.00 dB | free/reset 2.06
- 3.0s: free 18.36 dB / repeat 17.23 dB / reset 26.80 dB | free/reset 6.97
- 5.0s: free 17.51 dB / repeat 16.39 dB / reset 21.11 dB | free/reset 2.29
