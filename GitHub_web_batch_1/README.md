# Sparse Finite-History Feedback in a GKP Quantum Memory under Pseudomode Retention and Reset

This repository accompanies the numerical study of Sparse Readout-to-Gate Search (SRGS) for a finite-energy GKP memory. The source files retain the original experiment names: `taas` is SRGS, and `taas_history_zero` is the matched history-zeroed policy.

## Repository contents

| Directory | Contents |
| --- | --- |
| [S1_policies](S1_policies) | Readout dictionary, six frozen policies, search configuration and archived search budgets. |
| [S2_figure_data](S2_figure_data) | Figure 2–4 source data, case-level crossings, and Tables II and IV. |
| [S3_numerical_checks](S3_numerical_checks) | Appendix A/B check outputs, cutoff tables, and time-resolved scalar Choi diagnostics for Appendix D. |
| [S4_code](S4_code) | Rebuild and replay entry points, simulation and search source, and plotting scripts. |
| [docs](docs) | Supplementary Information source and the implementation-to-manuscript map. |

## Rebuild the numerical results

Download `SRGS_Reproduction_Package.zip` and its `.sha256` from the [Releases](https://github.com/yangjy11/Sparse-Finite-History-Feedback-in-a-GKP-Quantum-Memory-under-Pseudomode-Retention-and-Reset/releases) page. The separately attached archive supplies all 138 accepted settings. It includes the per-setting `evaluation.json`, `snapshots.json`, and recorded checksums used by the rebuild. GitHub's automatically generated source archive contains the repository files.

Verify the downloaded ZIP against its SHA-256 file. Then extract it into a short path and run the bundled script from the `SRGS_reproduction` directory. This step uses Python's standard library and runs on CPU.

```sh
python S4_code/rebuild.py --out ../reproduced
```

The [reproduction guide](docs/reproduction.md) maps the regenerated outputs to manuscript figures and appendices and gives commands for the reduced CPU checks and CUDA replays. Run its full rebuild and replay examples from the extracted bundle, which contains the raw case contracts and data. To redraw Fig. 2 from the checked-in CSV alone, install the archived CPU dependencies [listed here](S4_code/original/TAAS_FAST_FROZEN_VALIDATION_20261103/release/requirements-cpu.txt) and run:

```sh
python S4_code/plot_figure_2.py --out ../figure_2.pdf
```

## Choi diagnostics and checkpoints

The archived full-size evaluations retain scalar diagnostics for the erasure-flagged Choi operator. The six stored code-space populations permit reconstruction of the reference marginal of the projected code block and its trace-nonincreasing residual. The full-size archive has empty `chois` arrays, omits the unprojected time-resolved reference–cavity matrices, and contains no saved resume checkpoints. The simulation code and frozen policy parameters support starting a new run.

The manuscript and archive hashes are recorded in [provenance.json](provenance.json).
