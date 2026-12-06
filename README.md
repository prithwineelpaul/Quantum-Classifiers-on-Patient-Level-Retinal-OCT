# No robust quantum advantage on patient-level retinal OCT: a controlled benchmark

Code and result files for the paper

> **No Robust Quantum Advantage for Variational and Kernel Quantum Classifiers on Patient-Level Retinal OCT: A Controlled Benchmark with IBM Hardware Validation** — Prithwineel Paul *et al.* (submitted to *Quantum Machine Intelligence*).

The study asks whether a quantum model adds anything on top of a strong classical image backbone for four-class retinal OCT
classification (Kermany OCT2017: NORMAL, CNV, DME, DRUSEN), when the comparison is controlled: the same frozen features, the
same patient-grouped folds, a locked patient-disjoint test set, and a classical control with **exactly** the same number of
trainable parameters for every quantum model. It covers variational heads (2-layer VQC, data re-uploading with L = 3 and 6),
IQP fidelity and projected quantum-kernel SVMs, the geometric difference of Huang et al. (2021), simulated shot and
depolarising noise, execution of the trained VQC on IBM hardware (`ibm_kingston`) with and without error mitigation, and
external validation on two independent datasets.

**Result in one line:** no quantum model beat its matched classical control on cross-validation, the locked test set, the
hardware run or the external data; the differences fall inside a ±1.5 pp equivalence margin.

---

## Repository layout

```
notebooks/
  01_backbone_vqc_controls.ipynb          run A: split, backbone, 2-layer VQC vs controls, data efficiency, noise
  02_benchmark_hardware_external.ipynb    run B: re-uploading VQCs, quantum kernels, geometric difference, locked test
                                          run C: IBM hardware (unmitigated + mitigated), external validation
  02_benchmark_runB.ipynb                 notebook 02 as executed for run B (settings for run B, outputs included)
  03_design_ablation.ipynb                run B features: one-factor-at-a-time ablation of the VQC (readout, encoding gate,
                                          angle map, entanglement, depth, re-uploading scales) and of the kernels (qubits x bandwidth)
  04_mechanisms.ipynb                     run B features: why the design choices act as they do (encoded angles, entanglement
                                          of the trained circuits, spectra over all runs, robustness to depolarising noise)
src/ibm_run.py                            the Qiskit runner used for the hardware jobs (notebook 02 writes the same file)
scripts/verify_split.py                   recompute the patient-level split and the locked-test hash (no GPU)
scripts/verify_cv_tests.py                recompute the corrected resampled t-tests from the saved per-fold results
scripts/verify_hardware.py                recompute every hardware number from the raw IBM measurement bits
scripts/circuit_descriptors.py            expressibility and entangling capability of the ablation circuits (no GPU)
scripts/kernel_concentration.py           kernel concentration vs accuracy from notebook 03's kernel ablation, Fig. B1 (no GPU)
scripts/mechanism_figure.py               encoded-angle distributions and noise robustness from notebook 04's outputs, Fig. B2 (no GPU)
results/run_A, run_B, run_C               result files of the three reported runs (see results/README.md)
data/README.md                            how to obtain the three datasets
requirements.txt
```

## Where each result of the paper comes from

| Paper | Run | Notebook / cell | Output file(s) in the results folder |
|---|---|---|---|
| Table 1 (patient-level partition), locked-test hash | all | 01 / Cell 3 (02 / Cell 6 is identical) | `split_summary.csv`, `split_manifest.json` |
| Simulator agreement with PennyLane | all | 01 / Cell 8; 02 / Cells 11, 12, 16 | printed |
| Table 2 (parameter counts) | B | 02 / Cell 13 | `benchmark_param_counts.csv` |
| Table 3 (hyper-parameters selected in each fold) | B | 02 / Cell 17 | `benchmark_kernel_selected_params.csv` |
| Table 5, Fig. 3 (CV and locked test, seven pre-declared pairs) | B | 02 / Cells 15, 17, 19, 20, 21 | `benchmark_cv_heads.csv`, `benchmark_cv_kernels.csv`, `benchmark_cv_tests.csv`, `benchmark_test_metrics.csv`, `benchmark_test_comparisons.csv`, `benchmark_verdicts.md` |
| Fig. 4 (data efficiency) | A | 01 / Cell 13 | `data_efficiency.csv` |
| Fig. 5, Tables A1–A2 (kernel concentration, geometric difference) | B | 02 / Cells 16, 18 | `benchmark_kernel_concentration.csv`, `benchmark_geometric_difference.csv` |
| Section 6.4 (simulated shot and depolarising noise; image noise) | A | 01 / Cells 16, 17 | `quantum_noise.csv`, `image_noise_robustness.csv` |
| Table 6, Fig. 6, Table A4 (IBM hardware, mitigation, job list) | C | 02 / Cells 22–26 | `hw_*.npy`, `hw_info_main.json`, `hw_results.csv`, `hw_summary.json`, `hw_mitigation_comparison.csv`, `hw_mitigation_tests.csv` |
| Table 7 (external validation) | C | 02 / Cells 27, 28 | `external_validation.csv`, `external_validation_tests.csv` |
| Section 6.6: single-model robustness, per-class F1 on OCTDL (exploratory) | C | 02 / Cell 29 | `external_robustness_single_models.csv`, `external_per_class_f1.csv`, `external_prediction_distribution.csv` |
| Table A3, Section 6.8 (run A locked / official test) | A | 01 / Cell 14 | `final_test_metrics.csv`, `final_test_comparisons.csv` |
| Section 6.7, Tables 8–9 (design-choice ablation, kernel ablation) | B | 03 / Cells A4–A7 | `ablation_cv.csv`, `ablation_vs_base.csv`, `ablation_vs_classical.csv`, `ablation_spectrum.csv`, `ablation_kernels.csv` |
| Appendix B.1, Table B1 (expressibility, entangling capability) | – | `scripts/circuit_descriptors.py` | `circuit_descriptors_summary.csv`, `circuit_descriptors_vs_f1.csv` |
| Appendix B.2, Fig. B1 (kernel concentration vs accuracy) | B | `scripts/kernel_concentration.py` (input: `ablation_kernels.csv`) | `kernel_concentration_summary.csv`, `kernel_concentration_decay.csv`, `kernel_concentration.pdf` |
| Appendix B.3–B.4, Tables B2–B3 (trained circuits: encoded angles, entanglement, spectra; noise robustness of the variants) | B | 04 / Cells M1–M5 | `mech_reproduction.csv`, `mech_angles.csv`, `mech_angle_hist.npz`, `mech_entanglement.csv`, `mech_spectrum_all.csv`, `mech_noise.csv` |
| Appendix B.4, Fig. B2, Table B3 (encoded-angle distributions; noise robustness with run-to-run spread) | B | `scripts/mechanism_figure.py` (inputs: `mech_angle_hist.npz`, `mech_noise.csv`) | `mech_noise_summary.csv`, `mech_noise_vs_baseline.csv`, `mechanisms_angles_noise.pdf` |

All runs use the same patient-level partition; runs B and C each fine-tuned their own backbone, and run A trained its heads on run C's frozen backbone (paper, Table 4). Run B is
notebook 02 with `RUN_BENCHMARK = True`; run C is notebook 02 with `RUN_BENCHMARK = False`, `RUN_EXTERNAL = True` and the IBM
steps. To reproduce them as independent runs, give each run its own results folder (`RESULTS_DIR`). If notebook 02 finds
`features.npz` from notebook 01 in its results folder, it reuses those features instead of fine-tuning a new backbone, which
saves about 40 minutes but makes runs A and B share a backbone.

## Three levels of verification

### 1. Check the reported numbers without re-training (minutes, CPU)

```bash
pip install -r requirements.txt
# the split and the locked-test hash (needs only the Kermany images)
python scripts/verify_split.py /path/to/OCT2017 --manifest results/run_C/split_manifest.json
# expected: locked-test SHA-256 b735ec67e3e4531ba2b911a0aa3221810d19b4c5aa1f91973c6927540a804961

# CV significance tests, from the saved per-fold results
python scripts/verify_cv_tests.py --results results/run_B

# all hardware numbers, from the raw IBM measurement bits (also re-simulates the circuit in plain numpy)
python scripts/verify_hardware.py --results results/run_C

# circuit descriptors (Table B1) and kernel concentration (Fig. B1)
python scripts/circuit_descriptors.py results/run_B
python scripts/kernel_concentration.py results/run_B/ablation_kernels.csv
python scripts/mechanism_figure.py results/run_B
```

Each script prints `PASS`/`FAIL` per check and exits non-zero if anything fails. Running notebook 02 with the default
`IBM_STEP = 'none'` and the `results/run_C/` files in its results folder re-runs the hardware analysis cells (22–26) on the saved
hardware data without contacting IBM.

### 2. Re-run the pipeline end to end (GPU)

1. Get the data (`data/README.md`).
2. Open the notebook on **Kaggle** (add the `paultimothymooney/kermany2018` dataset as input, GPU T4/P100) or **Google
   Colab** (GPU runtime; add a `KAGGLE_API_TOKEN` secret so Cell 0 can download the dataset; results go to
   `MyDrive/oct_qml/results`). Locally, set `OCT_ROOT=/path/to/OCT2017` and `RESULTS_DIR=/path/to/results`.
3. Run all cells.

| Notebook | T4 runtime (approx.) |
|---|---|
| 01 | 1.5–2 h (backbone ≈ 40 min, CV ≈ 30 min, noise experiments ≈ 20 min) |
| 02, `RUN_BENCHMARK = True` | 1.5–2.5 h (+ backbone if no features are found) |
| 02, external validation only | ≈ 20 min |
| 03 (uses run B's `features.npz`) | 1.5–2 h for the heads, 30–60 min for the kernel ablation |
| 04 (uses run B's `features.npz` and `ablation_cv.csv`) | ≈ 1.5 h to retrain and save the ten variants, 15–30 min for the analyses |

The split, the locked-test hash and the parameter counts are deterministic. Network training uses cuDNN autotuning and
mixed precision, so re-trained models differ from ours at the level of GPU non-determinism (typically a few tenths of a
percentage point of macro-F1 per model); the conclusions do not depend on this. Each notebook ends by writing
`environment_01.txt` / `environment_02.txt` (Python, CUDA, GPU and `pip freeze`) to the results folder.

### 3. Smoke test (minutes, CPU)

`FAST_DEV_RUN=1` runs every cell on a tiny subset with 1 backbone epoch, 3 folds and 1 seed. It checks that the pipeline
runs; the numbers are meaningless.

```bash
FAST_DEV_RUN=1 OCT_ROOT=/path/to/OCT2017 RESULTS_DIR=/tmp/smoke jupyter nbconvert --to notebook --execute notebooks/01_backbone_vqc_controls.ipynb
FAST_DEV_RUN=1 OCT_ROOT=/path/to/OCT2017 RESULTS_DIR=/tmp/smoke jupyter nbconvert --to notebook --execute notebooks/02_benchmark_hardware_external.ipynb
```

## IBM hardware

The hardware section never contacts IBM unless `IBM_STEP` (Cell 4 of notebook 02) is changed from `'none'`.
To repeat the experiment you need an IBM Quantum account: store the API key as a secret named `IBM_QUANTUM_TOKEN`
(Kaggle: *Add-ons → Secrets*; Colab: key icon) and, optionally, the instance CRN as `IBM_QUANTUM_INSTANCE`.
Never put the key in the notebook. The steps are `'check'` (verifies the Qiskit circuit against the PyTorch model and
transpiles; no QPU time) → `'test'` (20 images × 256 shots) → `'main'` (300 images × 1,024 shots, Sampler, dynamical
decoupling only) → `'mit_test'` → `'mitigated'` (Estimator: TREX readout mitigation, Pauli twirling of the two-qubit gates,
dynamical decoupling). `'resume'` with `IBM_JOB_ID` fetches a finished job. `IBM_FAKE = True` runs the same steps on the
local `FakeTorino` noise model with no account.

Qiskit runs in a separate process (`ibm_run.py`) because importing it next to PyTorch/scikit-learn on Kaggle fails with
*"cannot allocate memory in static TLS block"*. Calibration and queue state change daily, so a new hardware run will
differ from ours in detail; the raw bits of our runs are in `results/run_C/` for exact re-analysis.

Disclosure kept from the paper: the mitigated run reused the physical qubits of the unmitigated run as the initial layout,
and the transpiler then produced 136 instead of 109 two-qubit gates, so the mitigated circuit was deeper than the
unmitigated one.

## External validation data

Duke/Srinivasan 2014 (Spectralis, 45 volumes) and OCTDL (Optovue). OCTDL classes are mapped as NO → NORMAL, DME → DME,
early and intermediate AMD → DRUSEN; late AMD and the other diseases are excluded. Kermany images are excluded by folder and
by file-name pattern, and the notebook asserts that no external image is a Kermany file. See `data/README.md`.

## Citation

See `CITATION.cff`. Please also cite the datasets (Kermany et al., *Cell* 2018; Srinivasan et al., *Biomed. Opt. Express*
2014; Kulyabin et al., *Sci. Data* 2024).

## Licence

Code: MIT (see `LICENSE`). The datasets are not redistributed here and keep their own licences.
