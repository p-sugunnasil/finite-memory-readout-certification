# Certifying Readout Drift and Decision Changes under Feature Rotation

[Prompong Sugunnasil](https://orcid.org/0000-0002-5805-0866) · Chiang Mai University · [Version 1.2.0](https://github.com/p-sugunnasil/finite-memory-readout-certification/tree/v1.2.0)

What does a feature update preserve? Version 1.2.0 adds a new participant-separated smartphone activity experiment and comparisons across candidate family sizes and calibration sizes. [Version 1.1.0](https://github.com/p-sugunnasil/finite-memory-readout-certification/tree/v1.1.0) reproduces the rotated-digit stress study. [Version 1.0.0](https://github.com/p-sugunnasil/finite-memory-readout-certification/tree/v1.0.0) contains the original matrix-analysis experiments. Their scientific files are retained here.

You can reconstruct the paper's tables and figures offline from the included results after installing the dependencies. The original UCI and MNIST datasets remain with their providers. The original three provider files are verified against `data/sources.json`. The activity script pins the additional archive separately.

## Reproduce the original tables

From the repository root, run these commands in a fresh Python 3.10–3.12 environment on CPU.

```console
python -m pip install -r requirements.txt
python reproduce.py
```

The summary is written to `reproduced/summary.json`. For a second run, supply a fresh destination using `python reproduce.py --out <directory-outside-package>`. The program checks SHA-256 before computing results. It verifies the prescribed condition grid, counts actual violations from old distortion, joins policy rows by case, checks held-out sensor decisions from integer counts, re-inverts the one-sided hypergeometric bound, and reselects every MNIST policy from calibration evidence and adaptation loss. The supplied rows and trained model arrays come from the completed full experiments. The reductions are deterministic and require no cluster access.

| Paper result | Data or source | Recomputed output |
|---|---|---|
| Primary geometric guarantee, five synthetic laws, two real panels | `data/archived/geometry`, `source/geometry` | `table1_geometry.csv`, `table2_real_gaps.csv`, `figure1_points.csv`, independent numerical errors in `summary.json` |
| Secondary stronger rank-aware norm comparator | `data/archived/rank_aware`, `source/rank_aware` | `rank_aware_strata.csv`, count of strict improvements in `summary.json` |
| Frozen period-four classifiers | `data/archived/fixed_head`, `source/fixed_head` | `table4_fixed_heads.csv`, integer retention/fallback totals |
| Finite-population guarantee on a trained nonlinear representation | `data/archived/mnist`, `source/mnist` | `table3_mnist.csv`, `policies.csv` (the additional MNIST table), `conditions.csv` (all model–shift–budget selections), `audit.json` |
| Raw old/new neural predictions | Archived weights, rotations and original-ID roster | `python verify_weights.py` after obtaining MNIST, as below |

## Smartphone activity study and scaling comparison

Read [the experiment design](activity/design.md) and [implementation](activity/run.py). The design was committed locally before model fitting in commit 91a6a8c8bf5f2ab8afc988ef153d08c34a59a79d. It is not an external registration. Only provider documentation, file structure and participant counts informed the initial split. This study uses a separate corpus from the sensor panels and digit benchmarks.

After installing the requirements, check the archived comparisons offline.

```console
python activity/check.py
```

For a new fit, input validation and full replay, run the following from the repository root. The program obtains the original provider archive if the named ZIP is absent, verifies it and requires a new output directory. It performs selection and evaluation in sequence.

```console
python activity/run.py --archive reruns/har.zip --out reruns/phone
python activity/check.py --compare reruns/phone
```

To audit the selection boundary separately, use `--phase select` and then `--phase evaluate` with the same paths in place of the combined run. For each m the script stores all choices before using any larger prefix. Larger samples contain some members of smaller samples' complements. The evaluation phase computes old-complement outcomes and target results from the recorded choices. The primary analysis was fixed at 512 calibration windows, 10,000 proposals and a 5% disagreement budget. Separate size and method comparisons do not provide joint coverage over all settings.

The original CPU fit used Python 3.12.1 on x86-64, NumPy 1.26.4, SciPy 1.13.1, pandas 2.3.3 and threadpoolctl 3.6.0, using one numerical thread. BLAS and floating-point differences can change learned weights. The comparison command checks every regenerated CSV against the archived results, allowing small floating-point discrepancies. No GPU is required.

### Files in `data/archived/activity/`

| File | Interpretation |
|---|---|
| `roles.json`, `permutation.npy` | Disjoint participant roles and the old-window permutation. Calibration and complement are separate windows from the same old participants. |
| `state.npz` | Training means and scales, encoder, centered head and biases, rank-four basis and eight planes. |
| `grid.csv` | Identity and 10,000 proposals in dictionary order, with pooled adaptation loss, angles in radians, two thresholds and calibration counts at each sample size. |
| `selection_*.csv`, `choices.csv` | Decisions at each m and all 108 choices locked before target scoring. A cutoff of −1 allows identity only. |
| `results.csv`, `target.csv` | Table 5 and supplementary Tables SM2–SM4. `accuracy` is baseline percent. Add `gain_pp` for updated accuracy. A positive `ce_drop` means less target cross entropy. Person −1 denotes pooled evaluation. |
| `repetitions.csv` | 200 additional randomized splits of one frame using the single-order rule. `crossing` refers to the critical prefix and `violation` to actual disagreement. |

With 512 calibration windows the single-order and ordered procedures both admitted 3,745 of 10,000 proposals. Bonferroni admitted 1,633. The larger set did not improve target accuracy. The unrestricted choice stayed under 5% old disagreement. The IID binomial and Hoeffding entries are population-risk sensitivity calculations only. Overlapping windows from the same users do not supply independent observations of future users.

### Activity data attribution

Reyes-Ortiz, J., Anguita, D., Ghio, A., Oneto, L., and Parra, X. (2013). [Human Activity Recognition Using Smartphones](https://doi.org/10.24432/C54S4K). UCI Machine Learning Repository. [Provider record and terms](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones). The repository supplies trained weights and study outputs. The original windows remain with the provider. The provider ZIP and expected SHA-256 digest are specified in `activity/run.py`.

## Verify the class-frequency stress test

This is a retrospective extension on the original trained networks and partitions. It measures two outcomes for every policy, the movement of a defined linear readout and the fraction of old classifications that changed. Read [the design](stress/design.md) for the sampling model, frozen weights, full comparison grid and evaluation boundaries. The new rank-one readout of normalized activations differs from the rank-four loss-sensitivity target used in the earlier experiment. The two candidate dictionaries therefore differ as well.

After setting up the dependencies and running `reproduce.py`, you can check the archived selection rules and render both article figures offline.

```console
python -m pip install matplotlib==3.10.8 pypdf==6.13.2
python figures/rebuild_figures.py --archive . --output reproduced/figures
python stress/check.py --figure reproduced/figures/stress.pdf
```

The first figure is `readout_evidence.pdf`. The second is `stress.pdf`. The original rank-four comparison `mnist_transfer.pdf` is supplementary. For a complete replay of the stress test, obtain the checksum-verified original images. The output directory must be new.

```console
python fetch_data.py --only mnist
python stress/run.py --out reruns/stress
python stress/check.py --compare reruns/stress
```

The analysis used Python 3.12.1 on an x86-64 CPU, NumPy 1.26.4, SciPy 1.13.1, pandas 2.3.3 and threadpoolctl 3.6.0 with one numerical thread. The script checks the original index partitions, enumerates every possible split and prefix through nine examples, then fixes the selections before computing evaluation outcomes. The checker verifies the cutoffs by exact integer arithmetic and repeats selection from the candidate table. Numerical differences across BLAS implementations are possible. The control code follows the same published selection rules for every task.

| Article location | Evidence |
|---|---|
| Section 4 and Table 2 | Original geometry data and `table1_geometry.csv` |
| Section 5, Tables 3 and SM1 | Original sensitivity experiment, `table3_mnist.csv`, `policies.csv` and the additional matched comparisons |
| Section 5 variance sensitivity | `data/archived/stress/diagnostics.csv`, evaluated after selection |
| Section 6, Table 4 and Figure 2 | `data/archived/stress/` with `grid.csv`, `choices.csv`, `outcomes.csv`, `summary.csv`, `sketches.csv` and `cutoffs.json` |
| Appendix B and Table 6 | `table4_fixed_heads.csv` |

In the stress files, `digit=-1` denotes equal weights. Values 0 through 9 identify the digit given 80% weight. The other nine classes split 20% equally. A zero budget field marks a policy without a disagreement constraint. `sharp` uses the angular coefficient test, `margin` the single-order cutoff, `joint` both constraints and `replay` calibration features. `scalar960` applies the old numerical cutoff for comparison only. Each gain is relative to identity on the same images, with accuracy measured in percentage points. The count `flips` has denominator 8,000. One role appears repeatedly across tasks, so task counts are descriptive.

Of 120 imbalanced tasks, 96 unrestricted choices exceeded 5% old disagreement. Angular selection alone also exceeded it in 96. The margin and joint rules selected identical updates throughout. At 5% both had zero observed violations and averaged 2.78 points of target accuracy gain. Replay also had zero violations and averaged 17.81 points. The reuse of old splits limits generalization to other populations.

## Check the numerical results

For an offline numerical check from the generating distributions, run `python verify_synthetic.py`. This reconstructs the 1,200 synthetic cases at their original seeds, checks all 6,000 policy records and reruns the 54 independent/construction geometry checks.

The primary geometric study includes 1,440 environments and 7,200 policy records. The sharp rule has zero budget violations, while the plug-in rule has 602. The sharper geometric calculation beats the stronger secondary norm comparator in 633/1,440 cases. The fixed-head pass scores 960 policy–case rows on two later cohorts. All 480 evaluated sharp/full-ball decision bounds equal one. The learned study contains 204 candidate records and 168 policy decisions. Under 5% and 10% old-disagreement caps, the geometric rule selects a nonidentity update improving held-out shifted cross entropy in 4/12 and 12/12 matched settings. All three subspace estimates take the full-space fallback. These fractions count matched settings on one benchmark.

## Retrospective comparison using the same information

A subsequent analysis evaluates two deterministic upper bounds using the estimated readout basis, a scalar bound on the residual head norm and the same retained calibration margins. The original seven policies and their prospective multiplicity correction remain as registered. The two additional screening policies were specified after the scientific run. Their observed performance is descriptive. The original simultaneous coverage budget did not allocate error to them.

The quick command also writes `reproduced/matched_information/{candidate_bounds,selections,summary}.csv`. It compares all rows to the archived retrospective outputs. At 5% the two new rules match every sharp-policy choice. At 10% they each choose a different update in four of twelve settings and have 44 feasible nonidentity candidates in aggregate, versus 40 for the sharp rule. The two new rules choose the same updates at both budgets. The exact two-norm bound and its simpler deterministic comparison are implemented in `source/same_information.py`. The compact archive contains three (32,4) historical bases and three vectors of 2,000 normalized calibration margins. Its replay needs no raw images. To reconstruct these statistics independently from the retrieved original MNIST archive, first run `python fetch_data.py --only mnist` and then run the following command.

```console
python source/same_information.py --archive data/archived/mnist --mnist Data/mnist/Origin/keras-v1/mnist.npz --export-features regenerated_summaries.npz --out new_comparison
```

## Verify trained predictions or inspect the scientific calculation

The byte-exact versions of all externally supplied raw data are identified in `data/sources.json`. To replay the learned predictions from the archived network parameters rather than candidate tables, obtain only the original MNIST archive, then run the independent NumPy scoring path.

```console
python fetch_data.py --only mnist
python verify_weights.py
```

The replay holds the archived weights/rotation fixed, recomputes bilinearly rotated features and centered logits, and checks calibration flip counts, the clean 8,000-image complement, correct-to-wrong and wrong-to-correct counts, shifted 4,000-image accuracy and cross entropy for all 204 candidates. Exact image labels are used only for the retrospective labeled outcomes. Clean original IDs and the different roles within the MNIST training release remain disjoint.

Before running the scientific programs, set `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS` and `OMP_NUM_THREADS` to `1`. To regenerate the UCI panels and run the released scientific programs, provide the public raw archives in their designated paths or fetch them with the following command. Output directories must be fresh. Execute from the repository root.

```console
python fetch_data.py --only uci
python source/prepare_panels.py build
python source/geometry/model.py --topic . --out reruns/geometry
python source/rank_aware/run.py --topic . --out reruns/rank_aware
python source/fixed_head/run.py --topic . --out reruns/fixed_head --mode full
```

The geometry program generates new numerical realizations at the registered seeds. The two follow-ups explicitly reconstruct the choices in the frozen primary rows. They read those rows under `data/archived/geometry` and verify that recomputation recovers the original losses or choices. For a full neural refit from the original MNIST release use the following command.

```console
python source/mnist/run.py --topic . --out reruns/mnist --mode full
```

The original execution used NumPy 1.26.4 and SciPy 1.13.1. Changes to hardware, BLAS, package versions and floating-point order can change spectral bases or learned weights at a near tie. The archived row replay is suitable for verifying published outcomes without refitting. The risk statement concerns the complement of the specified fixed frame after simple random sampling, and a separate memory-sampling event. Networks, shifts and thresholds share observations. They are not independent replications across deployment populations. The rank-aware comparison follows the primary experiment. The fixed-classifier and learned-feature follow-ups have distinct protocols.

## Data provenance and attribution

- Gas Sensor Array Drift Dataset, UCI Machine Learning Repository, Vergara (2012), dataset 224. The UCI page lists CC BY 4.0 and the donor describes research-only, noncommercial use. Original features and labels are retrieved directly from UCI by the researcher. [Dataset description](https://doi.org/10.24432/C5RP6W)
- Beijing Multi-Site Air-Quality Data, UCI Machine Learning Repository, Chen (2017), dataset 501, CC BY 4.0. Preparation orders station-hours, constructs three-month periods, and retains the documented complete-case variables. [Dataset description](https://doi.org/10.24432/C5RK5G)
- MNIST handwritten digits, LeCun, Bottou, Bengio and Haffner (1998). Keras distributes the raw arrays and attributes MNIST to Yann LeCun and Corinna Cortes under CC BY-SA 3.0. This repository contains the study's archived weights, array indices, rotations, and aggregate decision counts. The original images can be obtained at the release URL in the source inventory. [Original paper](https://doi.org/10.1109/5.726791) · [Keras release](https://keras.io/api/datasets/mnist/) · [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/)

## Provenance and citation

The study protocols in `source/fixed_head/` and `source/mnist/` document the design fixed before those experiments. The retrospective comparison is reported separately. The archive preserves the scientific programs, protocol texts, model arrays and results from the journal supplement. The original figure script comes from the earlier article source package. The stress test and its verification code are in the stress directory. `provenance.json` records original and distributed file hashes. `SHA256SUMS.json` lists the files verified by `reproduce.py`.

Please cite the software and any datasets you use. Machine-readable citation metadata are in [CITATION.cff](CITATION.cff).

Sugunnasil, P. (2026). *Certifying Readout Drift and Decision Changes under Feature Rotation* (version 1.2.0). Research software and generated data. [GitHub](https://github.com/p-sugunnasil/finite-memory-readout-certification/tree/v1.2.0).
