# Submitted May 2026 reference material

This directory preserves the seven graphics used in the May 2026 submission
and the full-resolution numerical fields that could be recovered reliably.
They provide a fixed reference for validation while the manuscript is revised.

The two data bundles contain:

- `submitted_hybrid_kappa_0p1.npz`: the 200 by 200 mean-based hybrid field at
  `kappa=0.1`;
- `submitted_hybrid_ftle_kappa_2p5.npz`: the corresponding hybrid and FTLE
  fields at `kappa=2.5`.

The second bundle reproduces the submitted rounded comparison statistics:
Spearman correlation 0.53, Cohen's d 1.12, and 71% median-split agreement. The
original full result files had SHA-256 hashes
`7627bced9701c8f9a609880f630173dbffc64c051fc8852a2fd0fd89c4399318`,
`6e08c4556cf7c2497e06af2e8141f457200ca7e04ee56c15c5daac0eb70efce9`,
and `56018292ce9af21a96e60427f3952e51bd91a9168dbb75724c215b59e4ff1411`.
Only the scientific arrays needed for the figures and checks were copied into
these compact bundles.

The numerical arrays for Figure 1 and the two classical portraits were not
recovered. Their submitted graphics are retained here as the only exact run
record. The current publication configs implement the equations written in the
manuscript and correct the restart, score-selection, and duplicate-grid issues
described in `docs/REPRODUCIBILITY.md`; they are therefore not expected to
reproduce every submitted pixel.

## File checksums

| File | SHA-256 |
|---|---|
| `data/submitted_hybrid_kappa_0p1.npz` | `c7acbac58e3b2c0551063c2ecb321a4eb50958ddc12068afdd881b8af02dd48a` |
| `data/submitted_hybrid_ftle_kappa_2p5.npz` | `68f3347072f1aa408e2891a08edf60078d61909bb31091e2254eb05596afadd8` |
| `figures/figure_1_global.pdf` | `33847fe3a550d7f4c07d36cb65eed6a6472864fe3c6dadd50b224892cc1c93e5` |
| `figures/figure_2a_classical_kappa_0p1.png` | `ac4fa4f27f1ec39ade0e89f353b63fc849fcbe2385f318be96ec68701c0c6f31` |
| `figures/figure_2b_hybrid_kappa_0p1.pdf` | `2b8b52de8c49201b40dd0fab0c2740bcf009789f9bda044df0efe5c1d7a68683` |
| `figures/figure_2c_classical_kappa_2p5.png` | `51f317345633e7d89f749f093159726dcf1069cdbc301cbce2b1371f0968384c` |
| `figures/figure_2d_hybrid_kappa_2p5.pdf` | `0a25569599f7f3dd001abf5a25b533d851668e41e9aff1b1a64a1ecb8268440e` |
| `figures/figure_3_ftle_comparison.png` | `0d53b8b51e8185cc32fa00fb419daaa8d4b7f54be10f4b9e4fdc6d34bd4720f1` |
| `figures/figure_4_hybrid_distributions.png` | `c0a41c089a494dbff666a685ccd8ddb4e9d3500e052078565b2ce6b64c4ed20c` |
