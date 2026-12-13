# SDDE — final Q1-style technical reviewer audit
13 December 2026 | Final revision following completed Colab publication-closure experiment

## 1. Editorial recommendation

**Ready for author submission as a scoped terrestrial MIMO-OFDM channel-estimation paper with supplementary measured-pilot evaluation.** This is an internal simulated stringent peer review, not an actual editorial decision, independent lab replication or guarantee of Q1 acceptance. The closure gates for completeness, recorded parity, comparator inclusion and independent numerical reduction passed. No additional GPU run is required to support the bounded claims in this revision.

The defensible contribution is the integrated fractional delay–Doppler pursuit, approximate variable projection, spatial structure and residual estimation, accelerated execution and transparent paired accuracy–resource evaluation. Not a new general fixed-point theorem, a real-time commercial modem or demonstrated independent satellite receiver. Target journal page limits, author declarations, and permanent evidence deposition remain author actions.

## 2. Integrity and scope

The original publication_closure_evidence_gpu_3b9ff84e954b.zip was retrieved and preserved unmodified. Its records were independently re-reduced locally against the previously retained source; archived executable code was not run. Results:

| Check | Disposition |
|---|---|
| Source SHA-256 | 16/16 match retained source |
| Canonical manifest fingerprints | 27/27 verified |
| Nominal full coded link | 6 × 756 = 4,536 paired realizations; 1,134 batches; eight methods; 48 aggregate rows |
| Guard/reliability | 24 × 128 = 3,072 condition instances; 768 batches; six methods; 144 aggregate rows; 512 underlying draws reused across six impairments |
| Pairing | 1,902 unique recorded test-input fingerprints, expected seed files, common truth/bit/block denominators |
| Graph parity | 1,134/1,134 recorded exact channel, variance and decoded-bit equality; graph captured and zero max absolute difference in every batch; saved sufficient statistics identical |
| Metric reduction | All 192 rows, 5,000-draw nominal paired batch-bootstrap intervals, seven-group nominal accuracy sensitivity intervals, NLL and goodput proxies recalculated |
| Development | 48 off-grid aggregate records, 192 guard records, 384 calibration records; selected settings/scales recalculated |
| Covariances | Three speed-specific archives with 128 development batches each; 14×14, 624×624, 16×16; Hermitian and PSD within complex64 rounding tolerance |
| Final profiling | 24/24 complete, 4,884 timed calls, 98.37–99.86% sampled power coverage; quantiles and energy integrals rechecked |
| Path truth | 576 controlled trials; 27 CPU replay rows match recall exactly and NMSE within 0.000051 dB |

Records report NVIDIA L4, PyTorch 2.11.0+cu128, CUDA 12.8, Sionna 2.1.0, driver 580.82.07. Local source hashes agree; external package hashes are recorded, not independently reconstructed locally. Full channel tensors are not archived: bitwise equality relies on the registered GPU parity flags, cross-checked through equal statistics. The audit is NOT a second inference run. Earlier sealed runs lacked some per-batch checkpoints; their summaries/traces are audited separately. Hashes establish byte integrity, not correctness of the scientific model.

## 3. Main accuracy result — final cohort

Normalized 3GPP UMi, 2.6 GHz, 624 tones, 15 kHz SCS, 14 symbols, 4×4 receive UPA, four streams, two common pilot epochs; 756 paired realizations and 9,072 decoded blocks per condition. Noise convention is Eb/N0, not pilot SNR. Pathloss/shadowing and within-symbol ICI omitted in this link. Do not pool with prior cohorts.

| Speed km/h | Eb/N0 dB | C=GC NMSE dB | vs default RKHS-L | vs tuned RKHS-L | vs exact off-grid | vs LS | vs LMMSE | C=GC BLER |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 | 5 | -30.017 | +1.502 | +1.326 | +0.259 | +11.886 | +5.189 | 6.272% |
| 3 | 15 | -37.350 | +1.683 | +1.289 | +0.412 | +9.707 | +5.067 | 0.320% |
| 30 | 5 | -28.713 | +0.556 | +0.386 | +0.470 | +10.724 | +5.404 | 7.749% |
| 30 | 15 | -34.318 | -0.943 | -1.305 | +1.056 | +7.010 | +4.344 | 0.496% |
| 60 | 5 | -28.292 | +0.804 | +0.663 | +0.141 | +10.445 | +4.896 | 8.444% |
| 60 | 15 | -32.006 | +0.012 | -0.153 | +0.110 | +5.470 | +3.562 | 0.209% |

Positive gain favors SDDE. The 30/15 tuned RKHS result is a real loss: nominal paired interval [-2.45,-0.33] dB, with seven-group interval also excluding zero. The 60/15 difference is inconclusive. Off-grid gains positive in six point estimates, four nominal batch/group intervals above zero, two inconclusive. C/GC has lower BLER than tuned RKHS-L in two and higher in four conditions. No universal dominance, equivalence, or adjusted significance claimed. Goodput is coded spectral-efficiency proxy (maximum 8.22857 bps/Hz), not measured throughput.

**Fairness:** LS linear, separately fitted frequency/time/space LMMSE covariances and both RKHS-L configurations retained; earlier benchmark includes RKHS-A, DFT-LS and grid SOMP. LMMSE microbatched to avoid OOM (not an inherent LMMSE limit). Exact off-grid competitor uses direct grid SOMP, ridge fit, exact augmented residual derivative, bounded damping and no SDDE-specific denoising/fallback. Development search: 12/20/24 paths, 0.102/0.15 Doppler window, 2/4 steps, fixed damping 0.01; 256 shared development realizations/candidate. Selected 20, 0.102, 4, 0.01; development NMSE -31.1491 dB. This is not exhaustive NOMP/sparse Bayesian/neural prior art or equal-compute optimization. No final off-grid timing measured; none claimed. All rows available in supplemental CSVs.

## 4. Final L4 profile

Median of three isolated repeat-round statistics. Warm latency per **batch**, energy per realization; construction and cold first call measured separately, GPU context already initialized. Not end-to-end PHY.

| B | Method | p50 ms | p95 ms | p99 ms | Construct ms | Cold ms | Alloc MiB | Board J/real. |
|--:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | C | 75.53 | 78.79 | 80.72 | 191.27 | 183.02 | 70.77 | 2.651 |
| 1 | GC | 29.80 | 33.09 | 34.50 | 191.17 | 344.14 | 74.76 | 1.081 |
| 1 | Default RKHS-L | 32.14 | 32.81 | 33.73 | 44.60 | 40.40 | 252.71 | 2.254 |
| 1 | Tuned RKHS-L | 44.77 | 45.88 | 46.25 | 44.17 | 53.42 | 252.71 | 3.181 |
| 4 | C | 76.60 | 81.41 | 83.01 | 190.57 | 189.14 | 247.50 | 0.786 |
| 4 | GC | 33.16 | 36.42 | 37.55 | 195.58 | 354.15 | 243.49 | 0.412 |
| 4 | Default RKHS-L | 323.83 | 324.01 | 324.15 | 42.78 | 329.20 | 830.49 | 5.797 |
| 4 | Tuned RKHS-L | 463.51 | 463.69 | 463.78 | 42.58 | 470.21 | 830.49 | 8.325 |

- GC vs C: 2.53× faster warm B1, 2.31× B4; 59.2% and 47.6% less board energy; B1 peak alloc 5.6% higher due to graph storage.
- GC vs default RKHS-L B1: 1.08× speed, 70.4% less memory, 52.0% less board energy; p95/p99 slightly worse, first call 8.5× slower.
- GC vs default RKHS-L B4: 9.77× speed, 70.7% less memory, 92.9% less board energy.
- GC vs tuned RKHS-L: B1 1.50× and B4 13.98×; 66.0% and 95.0% less board energy.
- Board energy sampled, excludes host/complete system/radio. Three repeats provide limited variation, not a population-level inference. No production deadlines established. B1 warm 29.80 ms is almost 30× a 1 ms reference even before other receiver operations. Earlier 2.27×/48.9%/65.5% complete-link results belong only to historical F.

## 5. Robustness and uncertainty

Guard selected on disjoint development: observed pilot second-difference innovation, sigma multiplier 16, fraction 0.005. Bypasses harmful fallback for flagged finite-output streams, retaining existing gate otherwise. Separate C-based experiment; GC+G NOT jointly evaluated.

| Speed | Eb/N0 | Impairment | G gain dB | C BLER | G BLER | G-cal BLER |
|---:|---:|---|---:|---:|---:|---:|
| 3 | 5 | 5% impulse | 4.55 | 53.84% | 24.48% | 21.35% |
| 3 | 5 | burst | 4.16 | 71.48% | 58.66% | 65.49% |
| 3 | 15 | 5% impulse | 4.41 | 3.97% | 1.04% | 1.17% |
| 3 | 15 | burst | 4.21 | 10.74% | 4.30% | 6.77% |
| 60 | 5 | 5% impulse | 4.39 | 48.83% | 24.54% | 22.79% |
| 60 | 5 | burst | 4.12 | 69.73% | 55.21% | 63.87% |
| 60 | 15 | 5% impulse | 4.02 | 4.75% | 1.82% | 1.95% |
| 60 | 15 | burst | 4.08 | 10.35% | 5.73% | 7.16% |

Every severe corruption gain interval excludes zero. Exact clean stats across 128 batches; nominal clean NMSE margin 0.1 dB satisfied. Removing fallback everywhere slightly worsens clean 15 dB NMSE. Severe residual BLER remains poor. Pilot-only impairment, not realistic end-to-end RF fault test.

Calibration floor 0.005*N0, scales bounded [0.1,100]. Noise 0.164561182 scales 13.840/9.655 (unflagged/flagged), noise 0.0164561179 scales 76.452/9.812. NLL improves 16/24; worsens all eight clean/mild conditions. Clean BLER increases 8.073→9.180%, 0→0.586%, 7.161→7.812%, 0.651→1.367%; burst BLER increases all four. **Rejected as a general decoder improvement.** The original variance proxy is not posterior uncertainty. No merged guard-graph speed or accuracy claim.

## 6. Mathematical audit

- **Observability:** two epochs, periodic uniform comb, bounded unambiguous delay/Doppler, distinct nonzero delay components, rectangular array. Conditional noiseless identifiability uses a Vandermonde full-rank argument M ≥ 2P. Does not guarantee finite-SNR recovery, stability near collisions, arbitrary scattered pilots, extra epochs, excess delay, acceleration or arbitrary geometry.
- **Ridge stability:** operator norm ≤ 1/(2√rho) for fixed dictionary and positive ridge; bias included. No bound on support selection, geometry mismatch or full pursuit.
- **Damped approximate variable projection:** positive damping yields positive definite scaled system. Accepted steps ensure nonincreasing residual in that refinement stage. Exact ridge-profile differential differs from approximate implemented Jacobian; numerical derivative relative error ~1.76e-9 on tested points. No global convergence/stationarity theorem.
- **Mathematical novelty:** integration/implementation and evaluation, not new general optimization theory. Shukri thesis (2016) motivates constant Krasnoselskii/Mann-type relaxation, not unproved application of fixed-point convergence assumptions. CAT(0) SPD covariance geometry distinct from nonconvex optimization. Covariance and relaxed weights show negligible/inconsistent independent effects in ablations; fallback as a whole sometimes matters; adaptive variance does not establish NMSE benefit.
- **Physical path truth:** controlled 576 paired trials with known two-path budget, matching thresholds, recall/precision and conditional RMSE. Close separation/5 dB SDDE recall 60.2% vs off-grid 66.4%; wider separation essentially tied. No field path truth.

## 7. Measured-pilot / extreme-speed review

Raw Starlink: 12.5 million IQ samples at 250 MS/s, one 0.05 s recording, seven complete tagged STARLINK-31848 frames. Orbital velocity not radial velocity; IQ count not independent channels. No new independent pass. 1009 receiver-equalized soft-symbol frames (209 development, 800 chronological test) are residual known-symbol prediction, not raw-channel ground truth or a commercial decoder. No synthetic noise added to raw holdouts. Raw SSS SDDE -14.28 dB vs RKHS-L -13.98; raw edge flat LS -12.63 beats SDDE -12.12. Processed wideband tuned RKHS-L -14.18 beats SDDE -13.95; processed edge SDDE -11.90 beats tuned RKHS-L -11.41, but empirical LMMSE -12.54 and flat LS -12.47 win. Preserve losses.

Past-only five raw test frames, 1,000 windows, 8,000 hidden values: SDDE -10.345 vs tuned extrapolation RKHS -6.201, but flat hold -11.778 and affine LMMSE -11.983 are better. Shared offline acquisition prevents a fully causal receiver claim. Within-pass uncertainty not cross-pass generalization.

Relativistic longitudinal compensation: D=sqrt((1-beta)/(1+beta)); exact compensation makes net factor one, so invariance is expected by construction. Synthetic -27.94 dB is compensated. Real IQ replay uses simulated residual CFO, not measured near-light-speed motion. At 20.14 kHz residual CFO SDDE -9.88 vs tuned RKHS -8.90, flat LS/affine LMMSE competitive; ~201 kHz collapse. Actual uncompensated Mach-speed sample-wise OFDM shows poor BER because diagonal approximation fails; Mach number not defined in vacuum. Single-tone rocket trace lacks OFDM pilot/channel truth. No actual relativistic or commercial Starlink receiver demonstration.

## 8. Hard-review disposition

| Finding | Severity / disposition |
|---|---|
| Mathematical novelty | Major; mitigated by correct scope, exact competitor, path truth; integration novelty still reviewer risk |
| Missing full GC coded parity | Major; closed for tested shape and stack |
| Default-only or weak baselines | Major; mitigated by default/tuned RKHS, conventional and off-grid; not exhaustive |
| Sampling, leakage, inferential multiplicity | Major; mitigated by disjoint seed sets, recorded pairing, batch/group reduction; intervals nominal and exploratory |
| B1, cold, memory, energy | Major; measured; production 1 ms target not reached |
| Fallback failure | Major; separate guard mitigates severe corruption, residual failures retained |
| Variance calibration | Major; unresolved, failed calibration explicitly rejected |
| Global convergence / geometric theorem claims | Major; removed, conditional guarantees plus negative ablations |
| Path recovery | Major; controlled ground truth, no field path labels |
| Independent satellite capture | Major; unresolved, supplementary within-pass scope |
| ICI / extreme speed realism | Major; explicit sample-wise failures and compensation-only replay |
| Reproducibility | Major; raw final stats, profiles, source SHA pins and notebook; no full tensor archive, no independent second GPU run |
| Formatting, terminology, author | Minor; IEEE-style double column, aligned tables and defined cohorts, no IEEE membership designation; final render checked |
| Journal submission requirements | Administrative; author must confirm target limits, authorship/credit, funding and conflicts, originality and permissions, public evidence accessibility |

## 9. Submission package

Complete PDF, LaTeX, underlying latest evidence ZIP, independent reduction scripts and JSON/CSV, exact registered sources, final Colab notebook, prior publication-closure archive preserved unchanged. Build main.tex with pdfLaTeX twice. For re-reduction and GPU replay see package README. Large third-party satellite raw data not redistributed; acquisition sources and hashes preserved. Public evidence deposition and journal submission have not been performed. Confirm metadata, contributor credit and declarations before submission. General IEEE-style 15-page draft may require target-specific compression.

**Verdict:** submit the scoped terrestrial accuracy–resource tradeoff contribution and supplementary measured-pilot results, not historical marketing claims. Q1 acceptance remains the editorial decision.

## 10. Final implementation-roadmap clarification

The final submission revision explicitly identifies native C++/CUDA as future work, not completed results. The currently measured warm estimator batch-one p50 is 29.80 ms, so the gap to a 1 ms reference is 29.8× even before other receiver operations. A native port alone is not evidence of achieving that speedup: the current implementation already executes CUDA kernels and uses CUDA graphs. The proposed work is stage-level profiling, kernel fusion, preallocated device buffers, reusable FFT and linear-algebra plans and removal of unnecessary synchronization, preserving the frozen mathematics and FP32 precision. Acceptance requires paired channel/variance/decoded-bit equivalence against the published implementation, nominal and impaired link evaluation, and batch-one warm/tail/cold and end-to-end deadline measurements. No C++ implementation, native timing, or new benchmark result is asserted in the paper. All numerical results and raw evidence from the previous audit remain unchanged. This does not require postponing submission of the current bounded contribution.

## 11. Final numerical reconciliation and figure review (revision 2)

- **Table verification:** all 16 manuscript tables, including 790 displayed numeric result entries (point estimates, bounds, and metrics), were checked against their designated saved CSV/JSON or independently reduced checkpoint inputs. Zero mismatches at displayed precision. The table-by-table counts are in `supplement/publication_table_checks.json`; rerun with `python verify_publication_tables.py`.
- **Final-cohort validation:** independent re-reduction reproduced all 48 coded-link and 144 robustness condition-method rows exactly, and eight final profile rows to numerical floating-point tolerance. 1,134 paired full-link batches, 768 robustness test batches and 24 isolated profiling rounds are the applicable separate denominators. The final raw GPU evidence ZIP is byte-for-byte unchanged (SHA-256 `d89a97e6267d20cda3988815031439bce7ca00b91c940e36d498cca4cd624e7c`).
- **Cohort separation:** the earlier -32.74 dB SDDE-C result at 60 km/h and 15 dB belongs to the earlier sealed terrestrial cohort; the final disjoint cohort yields -32.01 dB (C/GC), with -31.99 dB default RKHS-L and -32.16 dB tuned RKHS-L. The earlier time-averaged RKHS comparison is not carried into the final eight-method cohort. Prior results remain explicitly labeled; latest-profile values (including all columns for tuned RKHS-L at B=4) are complete.
- **Figures:** regenerated the final paired-gain and isolated L4 profile plots from the final verified reductions; regenerated the processed Starlink pilot-error and relativistic IQ-replay plots from their archived, unchanged sources. The caption/axis units and comparison methods identify the actual metric and scope. Older plots remain in the source archive, but are not displayed as final-cohort results.
- **Presentation:** 15-page IEEE-style PDF, four displayed figures and 16 tables. Reviewed rendered pages for clipping, alignment and legibility; two-pass compilation has no unresolved references, overfull boxes or LaTeX errors. Scientific wording distinguishes measured, simulated, historical, and prospective claims, including negative results, uncertainty and independent-pass limitations.

This reconciliation is an audit of archived experimental evidence and manuscript reporting, not a new independent GPU experiment, a new satellite pass, or a journal acceptance decision.
