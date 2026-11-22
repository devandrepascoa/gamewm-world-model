# Quality evaluation

- ckpt `data/ckpt/l1_clean60k/last.pt` | 12 clips | span 116 frames (5.8s)
- h1-h4 PSNR 25.71 | SSIM 0.887 | LPIPS 0.042 | grad-ratio 0.794 | edge-L1 0.0279
- moving-region grad-ratio 0.6675999434095838 | edge-L1 0.09120508428249095 | coverage 0.4955471994148361

- 1.0s: free 19.78 dB / repeat 17.98 dB / reset 22.75 dB | free/reset 1.98
- 3.0s: free 18.04 dB / repeat 17.23 dB / reset 26.54 dB | free/reset 7.08
- 5.0s: free 17.83 dB / repeat 16.39 dB / reset 20.84 dB | free/reset 2.00
