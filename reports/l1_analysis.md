# Level-1 dynamics analysis

- frames analysed: 784,997
- action entropy H(a): 3.718 bits
- conditional entropy H(a|state): 2.860 bits
- mutual information I(a;state): 0.858 bits (higher = less deterministic policy)
- linear predictability: R2(dvx)=0.232, R2(dvy)=0.071
- reverse frames: 13.7%

## Transitions (per 1k frames)
- direction switches: 22.3
- walk<->run switches: 60.0
- ground->air: 24.0
- air->ground: 21.5

## Leakage: test (x,ground) cells also in train: 99.7%
