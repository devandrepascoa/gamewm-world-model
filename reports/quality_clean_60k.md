# Quality evaluation

- ckpt `data/ckpt/l1_clean60k/final.pt` | 12 clips | span 116 frames (5.8s)
- h1-h4 PSNR 27.23 | SSIM 0.922 | LPIPS 0.027 | grad-ratio 0.873 | edge-L1 0.0231
- moving-region grad-ratio 0.7694177618324232 | edge-L1 0.07474425435066223 | coverage 0.4955471994148361

- 1.0s: free 20.09 dB / repeat 17.98 dB / reset 23.45 dB | free/reset 2.17
- 3.0s: free 17.96 dB / repeat 17.23 dB / reset 27.47 dB | free/reset 8.93
- 5.0s: free 17.52 dB / repeat 16.39 dB / reset 21.46 dB | free/reset 2.48
