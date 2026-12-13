# Local integration verification — 13 December 2026

Upstream Sionna Bench revision: `8d6fcf56f93aeaf06d50eac1eb84d8932e4d8d3a`.

- The publication-closure candidate core is preserved byte-for-byte in the adapter (only a copyright line and the fixed-settings class are added).
- A deterministic CPU input at the canonical smoke geometry produced bit-for-bit equal channel and variance outputs between the original `candidate_conditional` factory and the new `SDDEGC` adapter.
- The canonical shared evaluator completed a CPU smoke run (batch size 1, one Monte Carlo batch, 5 dB): BER = 0, BLER = 0, NMSE = 2.736796e-4. This is an interface check, not a performance claim.
- The original numerical publication verification passed 790 entries in 16 tables with zero mismatches.
- The sealed GPU archive was reconstructed and checked against its original SHA-256.
- No new GPU run was performed. Archived GPU parity and profiling remain the evidence for the paper; NVIDIA maintainer review and contributor DCO sign-off remain pending.
