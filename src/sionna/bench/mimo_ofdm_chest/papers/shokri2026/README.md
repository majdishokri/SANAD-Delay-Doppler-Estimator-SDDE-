# SDDE-GC — Shokri (2026)

Source: Majdi Ahmad Shokri, *SDDE: Training-Free Joint Delay–Doppler–Spatial Channel Estimation for High-Mobility MIMO-OFDM With Supplementary Measured-Pilot Evaluation*, December 2026 preprint manuscript. [Source and evidence](https://github.com/majdishokri/SANAD-Delay-Doppler-Estimator-SDDE-).

The estimator uses fractional joint delay/Doppler pursuit, damped approximate variable-projection refinement and spatial shrinkage, followed by residual processing and a robust fallback. SDDE-GC is the graph-pursuit and conditional-half-step implementation evaluated in the publication-closure test. The core implementation is preserved from that run; the integration class fixes the original configuration, including a normalized Doppler window of 0.102. Graph capture is enabled on CUDA only; CPU uses the conditional eager path. The independent guarded-receiver experiment is not incorporated.

## Supported system geometry

3GPP UMi, single-polarized 4×4 receive UPA, orthogonal full uniform comb pilots with two equal-energy common pilot epochs, 624 FFT bins, four streams; compatible geometries must satisfy the estimator's explicit checks. Not an arbitrary-grid, arbitrary-array or uncompensated high-Doppler estimator. No trained weights, fitted statistics, tuning or data downloads are required.

## Benchmark

From the installed Sionna Bench repository containing this directory:

```bash
python -m sionna.bench.mimo_ofdm_chest.papers.shokri2026.run_benchmark --smoke --device cpu
python -m sionna.bench.mimo_ofdm_chest.papers.shokri2026.run_benchmark --device cuda:0
```

The shared evaluator and result store run the canonical benchmark; smoke output is kept separate. The manuscript's paired six-condition experiments and independent GPU profiling use a distinct archived protocol, not official leaderboard results. The default CUDA implementation was evaluated in single precision; double precision is not claimed to reproduce the reported numbers.

Only the four files in this directory are intended for an upstream contribution. Upstream publication remains subject to maintainer review and contributor DCO sign-off.
