# Reproduction files for Sparse Finite-History Feedback in a GKP Quantum Memory under Pseudomode Retention and Reset

This release follows manuscript version 4. Sparse Readout-to-Gate Search (SRGS) is called **taas** in the immutable experiment files. **taas_history_zero** is history-zeroed SRGS. **taas_mf** is the restricted-feature auxiliary comparator from the formal audit. The 16 cases plotted in the manuscript comprise six SRGS policies, six matched history-zeroed policies and four deterministic baselines. All 22 cases, including the six auxiliary cases, are used for the Appendix D numerical audit.

### What to reproduce

| Manuscript item | Inputs and implementation | Output |
|---|---|---|
| Fig. 1 and Eqs. (4)–(5) | S1 run configurations and 61-entry dictionary, original `controlled_compare/model.py`, `controlled_compare/search.py` and `memory/pseudomode_channel.py` | The figure depicts the gate and feedback protocol. The circuit schedule and reset maps are specified in Appendix B. |
| Figs. 2–4 and Tables II, IV | Accepted main settings and per-readout scalars from S3, processed by `rebuild.py` | Seed-resolved curves and crossings, aggregate plotting data, paired effects. |
| Appendix A | `lifetime/encoding.py` and `lifetime/engine.py` | Gram matrix, deterministic orthogonalization and code projector, nominal frame, finite-comb error and photon numbers. |
| Appendix B | `baseline_addons/engine.py`, `controlled_compare/model.py` and `memory/pseudomode_channel.py` | A six-half-cycle CPU check that compares all 64 records with eight suffix classes. |
| Appendix C and Table III | `controlled_compare/search.py`, `search/gqf_hardware_taas.py`, `search/gqf_hardware_search_space.py` and `lifetime/objective.py` | Search schedule, six frozen rules and full-precision coefficients. The frozen manifest and search counts are in S1. |
| Table I and Appendix D, Tables V–VI | Formal case contracts, 138 evaluations and gate-internal diagnostics, 22 audit records and report in S3. Evaluation uses the original CUDA runner with the recorded cutoff and sampling settings. | Cutoff, propagation-partition and sampling comparisons, threshold-time sensitivity and flagged Choi diagnostics. |

The paths beginning with `memory/`, `lifetime/` and `search/` refer to submodules of `nm_taas_s4` in the bundled `release/`. The 108 Python files listed in the historical source manifest are included byte for byte. The archived search and GPU recovery drivers retain their original module and case names. The selected bundle includes the source and final accepted evidence required for from-scratch case replay. The older intermediate run directories and resume checkpoints of the AutoDL session are outside this bundle.

### Regenerate numerical results from the evidence

Run from the extracted `SRGS_reproduction` directory. A sibling output directory keeps the downloaded bundle intact. The rebuild uses only Python's standard library.

```sh
python S4_code/rebuild.py --out ../reproduced
```

This checks the SHA-256 pairs in all 138 `COMPLETE.json` files, validates the 22-case report against its individual audit records, and recomputes the reported endpoint and area shifts from `evaluation.json`. The report's main and reference dimensions select the inputs. The frozen-policy record in S1 and the masked policy from S3 are checked term by term.

In S2, `main_curves_by_case.csv` contains 16 × 77 rows. Columns `F_zero`, `F_one`, `F_plus`, `F_minus`, `F_plus_i` and `F_minus_i` are unconditional state overlaps. Corresponding `p_*` are code-space populations. `Fe` is the Bell-target overlap, `F6` is the six-state mean, and `F_X`, `F_Y` and `F_Z` average the two inputs along each axis. All time quantities are in simulation units. Figure 2 uses pointwise means and ranges across the four plotted methods. Its manuscript panels are cropped at 350, while the source data extend to 369.1. Figure 3 and Table II apply the entanglement-fidelity threshold to each case at 77 observation times using linear interpolation before averaging. Figure 4 applies the same convention to each axis fidelity. Figure source tables reproduce numerical values used in the manuscript. The archived Matplotlib scripts reconstruct numerical plots and preserve their original presentation labels and layouts.

The Figure 2 redraw and the original exporters for Figs. 3 and 4 generate plots from the supplied results.

```sh
python -m pip install -r S4_code/original/TAAS_FAST_FROZEN_VALIDATION_20261103/release/requirements-cpu.txt
python S4_code/plot_figure_2.py --out ../figure_2.pdf
python S4_code/original_plot_scripts/plot_figure2_retention.py --results S3_numerical_checks/results_cavity_recovered --out ../plot_thresholds
python S4_code/original_plot_scripts/plot_figure3_axes.py --results S3_numerical_checks/results_cavity_recovered --out ../plot_axes
```

In S3, `appendix_D_cutoff_settings.csv` lists 22 cases × five settings. `appendix_D_complete_settings.csv` also lists the diagnostic-sampling refinements. The `S` suffix in the original folder names is the subdivision count for observing gate-internal populations. The `Q` suffix is the propagation partition count. `d_T_Fe_080` is the signed change from each case's main setting. `appendix_D_seed24_paired_convergence.csv` reports the change in the full-minus-masked crossing-time difference.

### Appendix D and the trace-nonincreasing residual

The original evaluator stores the trace, Hermiticity residual, minimum eigenvalue and partial-trace residual of the 6 × 6 erasure-flagged Choi operator in `evaluation.json`. The 22 main settings give 1,694 entries in `appendix_D_choi_diagnostics.csv`. The archive's formal `chois` lists are empty. The full time series of the unprojected reference–cavity state is unavailable.

For Eq. (D10), let \(s_{+P}\) and \(s_{-P}\) denote the stored code-space populations for the two eigenstates of Pauli axis \(P\). The code-space survival effect is \(E=p_{\rm code} I+\sum_P (s_{+P}-s_{-P})P/2\), and the reference marginal of the normalized code Choi block is \(E^{\mathsf T}/2\). The reconstructed residual is \(\max[0,(p_{\rm code}-1+\|\mathbf b\|_2)/2]\) with \(b_P=(s_{+P}-s_{-P})/2\). It is zero at all 76 nonzero readouts and reaches \(3.005492\times10^{-16}\) at initialization. The manuscript's \(3.33\times10^{-16}\) initial summary is at the scale of floating-point rounding. Its exact value is unverified from the saved scalar populations. The smoke mode below compares the reconstruction against a direct calculation from saved code blocks. Full-state positivity for the unprojected reference–cavity state is a property of the exact channel model and is outside the supplied full-size spectral evidence.

### Replay the physical simulation and search

The runtime metadata in S3 records Python 3.12.3, NumPy 2.3.5, SciPy 1.16.1 and PyTorch 2.8.0+cu128. Use the included CPU requirements for the three short validations. Use a CUDA-enabled PyTorch 2.8.0 build with CUDA 12.8 and the bundled GPU requirements for paper and search modes.

```sh
python S4_code/run_simulation.py encoding --out ../encoding.json
python S4_code/run_simulation.py branch-check --environment retained --out ../branch_retained.json
python S4_code/run_simulation.py branch-check --environment reset --out ../branch_reset.json
python S4_code/run_simulation.py smoke --environment reset --case taas_2 --out ../smoke.json
python S4_code/run_simulation.py search --environment retained --seed 2 --out ../search_retained_2
python S4_code/run_simulation.py paper --environment reset --case taas_24 --setting corner --out ../gpu_replay
```

Use `--setting main`, `cavity`, `bath`, `corner` or `partition` to select the archived dimensions. The additional `--samples 4` or `--samples 8` settings require an archived matching case. The CUDA entry point starts from the encoded Bell state and frozen policy, uses the archived evaluator and streamed implementation for large joint states, and writes to a separate run directory. Configuration and code hashes are checked before replay. Search mode uses the archived 24-structure budget and writes the selected policy and its new archive. The original full GPU run was audited and archived. For this supplement the data-only rebuild and small NumPy checks were executed locally. The full GPU run and search were not rerun.

`provenance.json` gives the manuscript and AutoDL SHA-256 values. Access and re-use terms should be assigned by the authors when they deposit the package. This local bundle has no assigned repository accession.

