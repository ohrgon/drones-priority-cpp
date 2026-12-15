# Name changes made for the public release

The materials were first collected by an automated packer from the authors' working directory.
Before publication the internal names below were replaced by descriptive ones, and the same
replacement was applied inside every text file (JSON protocols, CSV, Markdown, Python), so all
cross-references stay consistent. Binary files (`.npy`, `.zip`, `.gz`) were not modified.

## Directories

| Original name | Public name |
|---|---|
| `src/project/` | `src/suite_core/` |
| `src/project/chapter4_5m_seed42/` | `src/suite_core/protocols_5m_seed42/` |
| `src/project/chapter4_COST11_STRICT_BETAS_50M_v2_seed42/` | `src/suite_core/strict_beta_runs_seed42/` |
| `src/MAIN_SEEDS_8_77/` | `src/main_seeds_8_77/` |
| `src/CH5_B6_40M_REFINED_v1/` | `src/refinement_relaxed_b6_40m/` |
| `src/CH5_STRICT40M_BETA_REFINED_v1/` | `src/strict_beta_sensitivity_40m/` |
| `src/CH5_TABLE514_KAPPA5_15_20_v1/` | `src/kappa_sweep_5m/` |
| `src/COST11_B124_BETA05_40M_FIX_NATIVE/` | `src/budget_b1_b2_b4_40m/` |
| `src/COST11_B6_BETA05_RESUME20M_TO40M_v1/` | `src/relaxed_b6_resume_20m_to_40m/` |
| `src/COST11_TABLE55_CONTROLS40M_FRESH_FINALONLY_v2/` | `src/mask_controls_40m/` |
| `results/sources/root0/chapter4_MAIN_COST11_40M_seed8_77/` | `results/main_seeds_8_77/` |
| `results/sources/root0/chapter4_COST11_CONTROLS_40M_FRESH_FINALONLY_seed42/` | `results/mask_controls_seed42/` |
| `results/sources/root0/chapter5_B6_40M_COMMON_REFINEMENT_VAL180_TEST1220_v1/` | `results/refinement_b6_common/` |
| `audit/` | `provenance/` (`MISSING.json` → `PACKER_MISSING_ITEMS.json`, which was removed in version 1.2.0; the packer's own `SLIM_REPORT.json` and `SELECTED_FILES.csv` were dropped) |

## Files

| Original name | Public name |
|---|---|
| `src/COST11_B124_BETA05_40M_FIX_NATIVE/README_#Uc2e4#Ud589#Ubc29#Ubc95.md` (mangled Korean file name) | `src/budget_b1_b2_b4_40m/README_KO.md` |

## Path placeholders

The absolute root of the original workspace (a user home directory on the training server) was
replaced everywhere by `<ORIGINAL_WORKSPACE>`. The original project folder was
`<ORIGINAL_WORKSPACE>/uav_chapter4_suite_v2`.

Because of this replacement `data/manifest_original.csv` is no longer byte-identical to the manifest
used on the server. Its original SHA-256 was
`6c3853577b5a8b96178e89caa81311091b6aa17c37f6cb11dfdeb4f24a77e68a` (812,818 bytes).
`data/manifest_portable.csv` maps every map to its path in this repository and is the one to use.

## Names that were intentionally left as they were

Strings such as `chapter4_COST11_5M_to_20M_seed42`, `chapter4_COST11_B6_beta05_EXISTING20M_to40M_CP5M_VAL1M_seed42`
or `CH5_Selected9_Flight_Error_Audit` still appear inside protocol and provenance files. They are the
identifiers of upstream run folders on the original server that are **not** part of this repository;
renaming them would break the provenance record.

`PACKAGE_SHA256.json` inside each package and `FILES_SHA256SUMS.json` at the root were regenerated
after the changes above. `src/relaxed_b6_resume_20m_to_40m/PACKAGE_CONTENTS.json` was not: it is the
file list of that package on the server (44 files, 18 of which are in this repository) with the
SHA-256 values of the server files. Six of the 18 (`README_KO.md` and five files in `evidence/`)
differ from the listed files in the replaced names only; restoring the original names gives the
listed SHA-256 values.

## Materials added in version 1.2.0

The result folders and packages added in version 1.2.0 were given descriptive names, and the same
rules were applied to them as above.

- **Run-folder identifiers.** The identifiers of the run folders of these experiments on the original
  server appear with the prefix `exp_` (for example `exp_CONFIRMATION900_CPU_v1_1`,
  `exp_SELECTION_ANALYSIS_RESULTS_v1_1`, `exp_SENSITIVITY_CPU_v1`, `exp_ROUTE_EXPORT_CPU_v1_1`). The
  replacement was applied consistently inside every text file, including gzip-compressed CSV files,
  which were recompressed.
- **Path placeholders.** The absolute root of the original workspace is `<ORIGINAL_WORKSPACE>` and
  the home directory of the server account is `<SERVER_HOME>`.
- **Hash records.** A text file in which a path or an identifier was replaced differs from the server
  file in those strings only. Hash records written by the experiments (receipts, package inventories,
  completion files) refer to the server files. In `results/route_export/EXPORT_INDEX.json` the nine
  pieces that changed (`00_common/artifacts_*.csv.gz`, `04_diagnostics/inventory_*.csv.gz`) are listed
  with the SHA-256 of the published file and, as `original_sha256`, that of the server file.
- **Compression.** Large CSV files were gzip-compressed (`.csv.gz`); their content is unchanged.
- **Packages.** From `src/zigzag_local_search/` onward only the Python and shell sources of a
  package are included. In `src/rule_selectors/`, `src/ratio_rule/` and
  `src/sensitivity_priority_start/` the identifiers and messages of the reference comparisons and
  the package labels were renamed (`independent_*`, `sensitivity`); the label that
  `evaluate_native.py` hashes into the identifier of a start condition changed with them, so these
  identifiers differ from those of the server run. No computation is affected.
  `src/published_policy_evaluation/` contains the eleven source files written for the evaluation of
  the published policy; the package's copy of `rule_selectors/` (`frozen_selectors/`; its sources
  are byte-identical to that package on the server), its reference tables and protocol records, and
  the checkpoint used in the earlier study and the training and environment code of that study are
  not included. The hash checks in `common.py` refer to these server files.
- **Checkpoints.** In the nine checkpoints of `models/relaxed_b1/`, `models/relaxed_b2/` and
  `models/relaxed_b4/` the logging path stored in the `data` member of the archive was replaced in the
  same way; all other members are byte-identical (`provenance/CHECKPOINTS.json`).
- **Maps.** `data/synthetic/train/`, `validation/` and `confirmation/` were regenerated with
  `src/map_generator/` and compared with the SHA-256 values of the manifests used by the original runs
  (`origin` column of `data/manifest_all_sets.csv`).
- **Flight data.** `data/preliminary_flights/` contains derived tables without absolute positions; the
  column names were chosen for this release.

