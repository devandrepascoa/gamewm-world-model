# Quality evaluation

- ckpt `data/ckpt/l1_clean60k/last.pt` | 12 clips | span 116 frames (5.8s)
- h1-h4 PSNR 26.92 | SSIM 0.916 | LPIPS 0.030 | grad-ratio 0.868 | edge-L1 0.0237
- moving-region grad-ratio 0.7591119934411009 | edge-L1 0.07668123373554812 | coverage 0.4955471994148361

- 1.0s: free 19.98 dB / repeat 17.98 dB / reset 23.25 dB | free/reset 2.12
- 3.0s: free 18.17 dB / repeat 17.23 dB / reset 27.36 dB | free/reset 8.30
- 5.0s: free 17.30 dB / repeat 16.39 dB / reset 21.27 dB | free/reset 2.49
