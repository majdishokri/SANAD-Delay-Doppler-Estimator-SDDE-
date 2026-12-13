# SANAD Delay–Doppler Estimator (SDDE)

**Author:** Majdi Ahmad Shokri, independent researcher.  
**Research release:** 13 December 2026 — sealed publication closure, revision 2.

Training-free joint fractional delay–Doppler–spatial channel estimation for high-mobility MIMO-OFDM. This repository contains the final manuscript, exact tested research implementation, reproducible experiment runner, numeric evidence and a separate Sionna Bench contribution directory.

[Read the manuscript (PDF)](manuscript/main.pdf) · [Final reviewer audit](SDDE_Final_Q1_Reviewer_Audit.md) · [Publication-closure notebook](SDDE_Final_Publication_Closure_Colab.ipynb)

## Confirmed results

The independently reduced paired normalized 3GPP UMi test covers 756 realizations per condition, six conditions (4,536 condition instances). SDDE-GC preserved bitwise channel, variance and decoded-bit equality with corrected SDDE (SDDE-C) in all 1,134 batches.

| Isolated NVIDIA L4 profiling | SDDE-GC | Default RKHS-L |
|---|---:|---:|
| Batch-1 warm median latency | 29.80 ms | 32.14 ms |
| Batch-1 peak allocated memory | 74.8 MiB | 252.7 MiB |
| Batch-1 sampled board energy per realization | 1.081 J | 2.254 J |
| Batch-4 warm median latency | 33.16 ms | 323.83 ms |
| Batch-4 sampled board energy per realization | 0.412 J | 5.797 J |

See [full paired link results](supplement/full_coded_link.csv), [all eight profiling rows](supplement/final_profile.csv), [guarded robustness results](supplement/robustness.csv), and [table reconciliation](supplement/publication_table_checks.json). The paper reports all comparisons, including stronger tuned RKHS estimates in two conditions, mixed pilot prediction on one measured Starlink pass, failed uncompensated Mach-speed waveform tests, and the remaining latency gap. These are research results, not a commercial receiver certification or an official NVIDIA leaderboard entry.

## Frozen implementation and provenance

- `candidate/terrestrial_latency_candidate.py`: exact SDDE-GC implementation tested by the sealed protocol.
- `candidate/terrestrial_corrected.py`: reference SDDE-C.
- `candidate/`: additional exact candidate/baseline/guard sources, unchanged.
- `validation/`: exact saved validation, profiling and independent reduction scripts.
- `supplement/`: original final numerical results and display sources for all 16 tables.
- `manuscript/`: final PDF, LaTeX and figures.
- `evidence/`: reconstruction utility; raw L4 evidence archive transfer pending. The final reduced numeric evidence is included.
- `ORIGINAL_ARCHIVE_SHA256SUMS`: source archive manifest for provenance; references the larger prior bundle not redistributed here.
- `SHA256SUMS`: checksums of the files in this release.

## Reproduce the publication

First verify repository bytes:
```bash
sha256sum -c SHA256SUMS

# Run python evidence/reconstruct.py once the raw archive parts are published.
```
Extract the verified evidence ZIP. Use the extracted directory whose immediate children are `full_coded_link`, `offgrid_development`, `robustness` and `profile`:
```bash
python validation/audit_closure.py --root /path/to/extracted/root --out reproduced_reduction.json
python extended_audit.py --root /path/to/extracted/root --source . --out reproduced_supplement
python verify_publication_tables.py
python generate_publication_figures.py
```
The table verification independently checks 790 numeric entries in 16 tables. Python 3.12, NumPy, pandas and Matplotlib are needed for reductions/figures. For fresh L4 inference run the exact Colab notebook with its pinned dependencies, frozen seeds and separated development/test protocols. The canonical Sionna Bench runner below is separate from the full paper protocol.

Large third-party original IQ captures and the bulky historical closure archive are not redistributed. Relevant archived display results and acquisition references are retained in the manuscript and supplement. The Starlink results are measured-pilot holdouts/prediction after acquisition, not independently measured channel ground truth; relativistic replay is a controlled, compensated stress test.

## NVIDIA Sionna Bench contribution

Copy **only** [src/sionna/bench/mimo_ofdm_chest/papers/shokri2026/](src/sionna/bench/mimo_ofdm_chest/papers/shokri2026/) into a clean Sionna Bench checkout. The four-file directory conforms to the prescribed structure, uses the shared evaluator/result store, records fixed effective constructor arguments and requires no trained assets. The archived benchmark used upstream revision `8d6fcf56f93aeaf06d50eac1eb84d8932e4d8d3a`.

```bash
python -m sionna.bench.mimo_ofdm_chest.papers.shokri2026.run_benchmark --smoke --device cpu
python -m sionna.bench.mimo_ofdm_chest.papers.shokri2026.run_benchmark --device cuda:0
```

See [NVIDIA contribution requirements](https://github.com/NVlabs/sionna-bench/blob/main/CONTRIBUTING.md). Before any upstream PR, the contributor must confirm rights and sign off with DCO; do not submit the manuscript, results, plots or datasets to upstream. Acceptance and leaderboard publication are decisions of NVIDIA's maintainers.

## Licensing

SDDE source labeled SPDX Apache-2.0 and the Sionna submission integration are under Apache-2.0 (see LICENSE). The manuscript and numerical evidence are provided for research verification, not relicensed by the source-code license. Third-party material retains its original license. The included IEEEtran class retains its own license and notices.
