# Quality evaluation

- ckpt `data/ckpt/l1_clean60k/last.pt` | 12 clips | span 116 frames (5.8s)
- h1-h4 PSNR 26.55 | SSIM 0.909 | LPIPS 0.033 | grad-ratio 0.858 | edge-L1 0.0245
- moving-region grad-ratio 0.7430100968208585 | edge-L1 0.07925368472933769 | coverage 0.4955471994148361

- 1.0s: free 19.97 dB / repeat 17.98 dB / reset 23.12 dB | free/reset 2.07
- 3.0s: free 18.36 dB / repeat 17.23 dB / reset 26.99 dB | free/reset 7.29
- 5.0s: free 17.67 dB / repeat 16.39 dB / reset 21.17 dB | free/reset 2.24
