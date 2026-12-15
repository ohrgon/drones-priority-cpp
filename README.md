# Planner Selection for Single-UAV Coverage with Priority-Weighted First-Visit Latency and Completion Time

Reproduction materials for the article

> Oh, Y.; Song, C.; Oh, J.; Lee, I. *Planner Selection for Single-UAV Coverage with Priority-Weighted First-Visit Latency and Completion Time.* Submitted to **Drones** (MDPI), 2026.

Department of Geoinformatics, University of Seoul. Corresponding author: Impyeong Lee (iplee@uos.ac.kr).

The repository holds the map sets, the fifteen final policy checkpoints, the per-map results behind
the tables and figures, the stored routes of the candidates of the main planner and selection
comparisons, the scripts that recompute the tables from these files, the synthetic-map generator, the
flight records, and the source code of the experiment packages that produced the results.
A Zenodo DOI is minted from each GitHub release; cite the version you used (see `CITATION.cff`).
`CHANGELOG.md` lists what each version added.

## Quick start

```bash
python scripts/verify_bundle.py                # every file against FILES_SHA256SUMS.json
python scripts/reproduce.py --list             # tables that have a script
python scripts/reproduce.py --all              # recompute them and compare every cell with the article
python scripts/figure_data.py                  # values plotted in Figures 2, 3, 4, S2, S3 and S4
python scripts/published_policy.py             # values of Section 5.7 and Note S18 for the policy of the earlier study
python scripts/generate_confirmation_maps.py   # regenerate the 900 Confirmation maps and compare
```

These scripts need Python 3.10 or later and NumPy; they were run with Python 3.13 and NumPy 2.5.
`scripts/reproduce.py --all` takes about one minute. Training and planning are not rerun: the tables
are recomputed from the stored per-map results and routes.

## Tables and figures

`results/TABLE_SOURCE_MAP.json` has one entry for each of the 59 tables and 9 figures of the article
and its Supplementary Materials: the script, the command, the input files (recorded by tracing the
files the script reads) and the number of compared cells. `results/manuscript_values.json` holds the
published cells that the recomputed values are compared with.

| Script in `scripts/tables/` | Tables and figures |
|---|---|
| `selection.py` | Tables 4, 5, S22, S36, S47, S51–S54 |
| `test_sets.py` | Tables S21, S31, S41, S43 |
| `three_seed.py` | Tables S1–S4, S6, S32, S38, S42, S46 |
| `ablations.py` | Tables S14, S15, S23, S33, S34, S44 |
| `selectors.py` | Tables S5, S45 |
| `admissibility.py` | Tables S7, S12, S13 |
| `timing.py` | Tables S8, S25, S35 |
| `sensitivity.py` | Tables S27–S29 |
| `motion.py`, `move_time.py`, `routes.py` | Tables S19, S20, S24, S26 |
| `flight.py` | Tables 3, S16–S18 |
| `figures.py` (through `scripts/figure_data.py`) | Figures 2, 3, 4, S2, S3, S4 |

Tables 1, 2, S9–S11, S30, S37, S39, S40 and S48–S50 are descriptive and Figures 1, S1 and S5 are
drawings; they have no computed values.

All 2,574 compared cells are equal to the published cells as text.

Tables S52–S54 and Figure 4 are post hoc summaries of the selection experiment (Section 5.6 and
Note S17). The values of these analyses that are quoted in the text are printed as notes by
`scripts/reproduce.py --table "Table S52" --table "Table S53"` and as statements by
`scripts/figure_data.py --figure "Figure 4"`.

The values reported for the published policy of the authors' earlier study (Section 5.7 and Note S18)
are not in a table; `scripts/published_policy.py` recomputes them from `results/published_policy/` and
compares 21 values with the published text.

Two conventions of the published tables are followed by the scripts. Derived columns are computed
from the tabulated, rounded values: the relative errors of Tables 3 and S16 use the simulated duration
rounded to 0.01 s, and the percentage changes of Table S15 and the three-seed means of Table S34 use
seed-wise means rounded to 0.01 s. Bootstrap intervals use 10,000 resamples of the maps within strata
(pattern–tier combinations for the Synthetic sets, a single stratum otherwise) from
`numpy.random.default_rng(20261201)`, created anew for each comparison; the intervals in the note of
Table S26 use seed 20261206 and a single stratum.

## What is in the repository

| Path | Contents |
|---|---|
| `data/synthetic/{train,validation,test,confirmation}/` | Synthetic priority maps: 900 Train, 180 Validation, 720 Test and 900 Confirmation maps (18 spatial patterns × 5 density tiers), `uint8` 50×50 arrays with priorities 0–5. Layout: `<pattern>/tier<k>/all_weight_map/*.npy`. Validation and Test maps both carry `test` in the file name: of the ten evaluation maps of each pattern–tier combination, two form the Validation set and eight the Test set. Confirmation maps carry `rep20261201`, their generation seed. |
| `data/osm_derived/test/real/` | 500 OpenStreetMap-derived proxy-priority maps (Seoul), same format. See `LICENSE-DATA` for the ODbL attribution. |
| `data/manifest_all_sets.csv` | All 3,200 maps: set, identifier, pattern, tier, number of mandatory cells, path, SHA-256 of the array and of the file. |
| `data/manifest_portable.csv`, `data/manifest_original.csv` | The 1,220 Test maps as used by the original runs: path inside this repository with SHA-256, and the original manifest with the workspace root replaced by `<ORIGINAL_WORKSPACE>`. |
| `data/flight_logs/` | Twelve DJI Matrice 4E flight records of the evaluation flights (Table 3, Tables S16 and S17, Figure 2) in a home-point-relative east–north frame, with the route-binding file, the planned routes and the nine routes cut from the records. See `data/flight_logs/README.md`. |
| `data/preliminary_flights/` | Derived tables from the four preliminary sorties behind the move-time calibration (Section 4.4, Note S11, Tables S16 and S18–S20). See `data/preliminary_flights/README.md`. |
| `models/<configuration>/seed{8,42,77}/final_40001536.zip` | Fifteen final MaskablePPO checkpoints (stable-baselines3 / sb3-contrib format) after 40,001,536 environment interactions: `strict`, `relaxed` (B = 6), `relaxed_b1`, `relaxed_b2`, `relaxed_b4`. SHA-256 values in `provenance/CHECKPOINTS.json`. |
| `results/` | Per-map results, stored routes and analysis outputs (next section). |
| `scripts/` | Table and figure scripts (above), `published_policy.py`, `generate_confirmation_maps.py`, `cpu_timing_analysis.py` (recomputes `results/cpu_timing/analysis/` from the raw timing trials) and `verify_bundle.py`. |
| `src/` | The synthetic-map generator and the experiment packages (below). |
| `environment/` | Software and hardware of the original training machine. |
| `provenance/` | Checkpoint hashes and the name map of the public release. |

## Result folders

| Folder in `results/` | Contents | Used by |
|---|---|---|
| `main_seeds_8_77/` | Raw and Refined per-map Test results (Synthetic 720 + OSM 500) of Strict and Relaxed for seeds 8 and 77, with training summaries. The seed-42 results are in `refinement_b6_common/` and in `src/refinement_relaxed_b6_40m/reference/`. | Tables S1–S7, S13–S15, S21, S32–S34, S38, S41–S46, Figure S2 |
| `refinement_b6_common/` | Connection refinement of Relaxed (B = 6), seed 42, with the per-map audit. | as above |
| `zigzag_sweeps/` | The 16 zigzag configurations on the Validation and Test maps. | Tables S1–S4, S6, S7, S13, S21, S31, S32, S38, S41–S43, S46, Figure S2 |
| `local_search/` | Local-search reference on the Validation and Test maps (the Confirmation-set values are in `confirmation_set/server_analysis/SECONDARY_method_means.csv`). | Section 5.7 |
| `confirmation_set/` | All candidates on the 900 Confirmation maps (Raw and Refined), the evaluation manifest, the generator manifest and the analysis outputs written on the server. | Tables 5, S21, S25, S43 |
| `selection_candidates_relaxed_b124/` | Relaxed policies with B = 1, 2, 4 (three seeds) on the Validation and Confirmation maps and the seed-42 Strict policy on the Validation maps: Raw and Refined per-map results. | inputs of the selection experiment |
| `selection_experiment/` | Inputs of the selection experiment (one row per map, candidate and stage) and the analysis outputs of Conditions A, B and C. | Tables 4, S19, S20, S22, S36, S51–S54, Figures 3 and 4 |
| `selection_planning_time/` | Planning time of every candidate configuration on 90 Confirmation maps. | Tables 4, S25, S47, S53 |
| `sensitivity_priority_start/` | Sensitivity evaluation with modified priority maps and start positions: one row per route. | Tables S27–S29 |
| `route_export/` | Stored routes (action sequences) of all candidates on the Validation, Test and Confirmation maps, with the maps as digit strings. | Tables 3, S16, S17, S19, S20, S24, S26, Figure S4 |
| `fixed_selectors/`, `ratio_rule_controls/` | Rule-based selectors under the Strict and Relaxed masks (Random, Priority-Greedy, keep-heading rule, ratio rule): per-run and per-map results. | Tables S5, S45, S51 |
| `published_policy/` | The published policy of the authors' earlier study (reference [13] of the article), run without further training on the Validation, Test and Confirmation maps: Raw and Refined per-map results and the stored routes. See `results/published_policy/README.md`. | Section 5.7, Note S18 (`scripts/published_policy.py`) |
| `baseline_admissibility/` | Admissibility of the stored BCD and WLG routes under the progress constraints, per map. | Tables S7, S12, S13 |
| `reward_components/` | Runs without the completion reward and without the new-visit reward (three seeds), Raw per-map results. | Tables S15, S34 |
| `budget_b1_b2_b4_seeds_8_77/` | Relaxed with B = 1, 2, 4 for seeds 8 and 77: training summaries and per-map results. | Tables S14, S33 |
| `mask_controls_three_seeds/` | No-mask and Boundary-only controls trained with the schedule of the main runs (three seeds), Raw per-map results. | Table S44 |
| `mask_controls_seed42/` | Earlier seed-42 controls trained with a different learning-rate schedule. | not used by the tables |
| `strict_beta_seed42/` | Strict with β = 0 and β = 1, seed 42. | Table S23 |
| `checkpoint_validation_seed42/` | Validation results of the seed-42 Strict and Relaxed checkpoints from 1M to 40M interactions. | Figure S3 |
| `cpu_timing/` | Planning-time measurements of the six Strict and Relaxed models on the 1,220 Test maps. See `results/cpu_timing/README.md`. | Tables S8, S35 |
| `figure_data/` | Output of `scripts/figure_data.py`. | Figures 2, 3, 4, S2, S3, S4 |

### Names used inside the files

The result files and packages keep the working names under which the experiments were run.

| Name | Meaning in the article |
|---|---|
| `replication`, `new900`, `newmaps`, `rep20261201` | Synthetic Confirmation set |
| `abc`, `A`, `B`, `C` | Conditions A, B and C of the selection experiment (Section 4.7) |
| `classical` | BCD and WLG |
| `sweep16`, `Sweep-{full,trimmed}-{NW,NE,SW,SE}-{rows,columns}` | the 16 zigzag configurations |
| `main_ppo`, `B6`; `B124_ppo`, `B1`, `B2`, `B4`; `B0` | Relaxed (B = 6) and Strict policies of the main comparison; Relaxed policies with B = 1, 2, 4; Strict |
| `strict_rules`, `relaxed_rules`; `original_random`, `original_priority_greedy`, `straight`, `ratio` | rule-based selectors under the Strict and Relaxed masks; Random, Priority-Greedy, keep-heading rule, ratio rule |
| `none`, `boundary` | No-mask and Boundary-only controls |
| `FULL`, `NTERM`, `NCOV` | complete reward, without the completion reward, without the new-visit reward |
| `Portfolio-J`, `JLS` | per-map choice of the route with the lowest *J* among the 18 non-learning candidates; local search started from it |
| `raw`, `refined` | Stage 1 route and route after connection refinement |
| `P0` | the published policy of the authors' earlier study, run without further training (`results/published_policy/`) |
| `kjrs13`, `original13` (file names and identifiers) | the earlier study, reference [13] of the article |
| `table15`, `table18`, `table19` (file names and docstrings) | working labels of the Uniform/alternating comparisons (Table S21), the rule-based selector comparison (Tables S5, S45) and the reward-component runs (Tables S15, S34) |
| `exp_*`, `chapter4_*`, `chapter5_*` | identifiers of run folders on the original server |
| `<ORIGINAL_WORKSPACE>`, `<SERVER_HOME>` | placeholders for absolute paths of the original server |

In the stored routes, actions and headings are numbered 0 (row − 1), 1 (column + 1), 2 (row + 1) and
3 (column − 1).

## Experiment packages (`src/`)

| Package | Role in the article |
|---|---|
| `map_generator/` | `generate_synthetic_50x50_best_patterns.py`, the generator of the Synthetic maps (Section 4.1.1, Note S2). With its default seed 42 (`--out DIR --no-viz`) it regenerates the 900 Train maps and the 900 evaluation maps that form the Validation and Test sets; `scripts/generate_confirmation_maps.py` calls it with seed 20261201 and regenerates the 900 Confirmation maps. Both regenerations give arrays identical to the stored maps (checked with NumPy 2.5). |
| `suite_core/` | Core of the experiment suite: the NumPy grid environment and time model (`coverage_core.py`), the none / boundary / progress action constraints (`core_ch4.py`, `cost11_fourway_core.py`), the planners BCD, STC and WLG with an exact small-instance reference (`planners_ch4.py`), the common trajectory evaluator (`evaluation_ch4.py`), and the four-way MaskablePPO runner (`run_cost11_fourway.py`). `agents_ch4.py` holds additional native baselines (DDQN, discrete SAC, SAC/TD3) that are not part of the article. Sub-folders hold the seed-42 run protocols. |
| `main_seeds_8_77/` | Strict (B = 0) and Relaxed (B = 6) training to 40M steps for seeds 8 and 77, with evaluation; `runtime/` contains the policy feature extractor (`CNN3CombinedExtractor`) needed to load the checkpoints. `ch5_vendor/test8_original.py` is the eight-planner test with the Random and Priority-Greedy selectors. |
| `refinement_relaxed_b6_40m/` | Fixed-plan connection refinement for Relaxed B = 6 and the B = 0/1/2/4/6 budget comparison. `ch5_vendor/segment_graph_original.py` is the multi-label search over (cell, heading, remaining budget) that preserves first-visit order and arrival headings. |
| `zigzag_local_search/` | The 16 zigzag configurations (`frozen_v3/bbox_sweep.py`), their refinement, and the local search used as a reference (`frozen_v3/structured_search.py`, `frozen_v3/timed_search.py`, `run_local_search.py`). |
| `rule_selectors/`, `ratio_rule/` | Rule-based selectors under the Strict and Relaxed masks: `policy_rules.py` and `relaxed_rules.py` (Random, Priority-Greedy, keep-heading rule) and `ratio_rule.py`, with their runners and summaries. |
| `confirmation_set/` | Evaluation of all candidates on the Confirmation maps: map generation with the historical random-number sequence (`map_set.py`), route workers, the analyses fixed in advance (`analyze.py`, `a2h.py`) and the selection helpers (`selection_core.py`). |
| `selection_candidates_relaxed_b124/`, `selection_analysis/`, `selection_planning_time/` | Selection experiment: evaluation of the additional policy candidates, the score analysis of Conditions A, B and C (`selection_abc.py`), and the planning-time benchmark of the candidates. |
| `sensitivity_priority_start/` | Sensitivity evaluation: construction of the modified priority maps and start positions (`map_conditions.py`), evaluation and report. |
| `route_export/` | Export of the stored routes of all candidates into `results/route_export/`. |
| `reward_components_seeds_8_77/`, `mask_controls_three_seeds/`, `budget_b1_b2_b4_seeds_8_77/`, `strict_beta_evaluation/` | Training and evaluation queues of the reward-component runs, the mask controls, the B = 1, 2, 4 policies and the β evaluation. |
| `strict_beta_sensitivity_40m/`, `kappa_sweep_5m/`, `budget_b1_b2_b4_40m/`, `relaxed_b6_resume_20m_to_40m/`, `mask_controls_40m/` | Seed-42 packages: Strict with β = 0 / 0.5 / 1.0; κ = 5 / 15 / 20 (and κ = 1 in `upstream/`) at 5M steps on the Validation set; Relaxed with B = 1, 2, 4; continuation of Relaxed B = 6 from 20M to 40M steps; No-mask and Boundary-only controls. |
| `published_policy_evaluation/` | Evaluation of the published policy of the authors' earlier study on the maps of this study without further training (Section 5.7, Note S18): `run_published.py` with `published_runtime.py` (rollout under the Strict mask, connection refinement, comparison with reference values); `policy_math.py` and `original13/kjrs13_zero_shot.py` (observation and network of the earlier study in NumPy); `original13/sb3_safe.py` (reads the checkpoint archive with a restricted unpickler; nothing from the archive is imported). The results are in `results/published_policy/`. |
| `cpu_timing/` | CPU planning-time benchmark behind Tables S35 and S8; the measured run is in `results/cpu_timing/`. |

The packages are the code as it was executed on the original server. From the packages of
`zigzag_local_search/` onward only the Python and shell sources are included; run notes, protocol
records and embedded copies of other packages are left out, and `provenance/RENAME_MAP.md` lists the
names that were changed. In `published_policy_evaluation/` the embedded copy of `rule_selectors/`
(`frozen_selectors/`), the reference table, the checkpoint used in the earlier study and the training
and environment code of that study are left out as well. The earlier packages keep their Korean run
notes (`README_KO.md`, and `VALIDATION.md` in `strict_beta_sensitivity_40m/`) and their file lists
(`PACKAGE_SHA256.json` or `PACKAGE_CONTENTS.json`); an English translation is given beside each
note (`README.md`, `VALIDATION_EN.md`). The notes were written when the packages were prepared for
execution on the original server, and the table numbers in them and in the identifiers of these
packages (for example `Table 5.14`, `TABLE514`) are those of a working document of the time, not of
the article. Some packages write their run reports and status messages in Korean; these strings are
part of the executed code and are left unchanged.

## Main configuration

| Item | Value |
|---|---|
| Grid | 50 × 50 cells, priorities 0–5; planning and time calculation use a cell spacing of 16 m for all maps (the OSM file names record the cell size of the rasterization) |
| Time model | straight 11.462 m/s, heading-changing 5.670 m/s, i.e. 16/11.462 s and 16/5.670 s per move (fixed before the experiments from one preliminary sortie; `data/preliminary_flights/`) |
| Mission score | *J*λ = (1 − λ)·*T* + λ·*L*w |
| Candidates | BCD, WLG, 16 zigzag configurations, and per training seed Strict and Relaxed with B = 1, 2, 4, 6 |
| Reward | `NRG1_C3NT_COST11`: κ = 11, β = 0.5, new-visit reward 1/N, completion reward +2 |
| Policy | MaskablePPO, CNN encoder 3×3 / stride 2 / padding 1: 6→32→64→64, 256-d map feature + 4-d heading + budget scalar = 261 |
| Training | 40,001,536 interactions per model; seeds 8, 42, 77 |
| Software of the original runs | Python 3.10.18, stable-baselines3 2.7.0, sb3-contrib 2.7.0, PyTorch 2.7.1, Gymnasium 1.1.1, NumPy 2.2.6 (`environment/`) |

## Using the files

```python
import numpy as np
m = np.load("data/synthetic/test/single_cluster/tier3/all_weight_map/"
            "syn50_test_single_cluster_tier3_000_active40x26.npy")   # (50, 50) uint8, 0-5
```

Loading a checkpoint needs the feature-extractor class to be importable:

```python
import sys; sys.path.insert(0, "src/main_seeds_8_77/runtime/strict")
import nrg1_c3nt_cost5_features                      # registers CNN3CombinedExtractor
from sb3_contrib import MaskablePPO
model = MaskablePPO.load("models/strict/seed42/final_40001536.zip", device="cpu")
```

A stored route can be replayed with `scripts/tables/routes.py` and scored under any move-time model
of `scripts/tables/move_time.py`; `scripts/tables/motion.py` does this for the Confirmation set and
reproduces the stored two-constant *T* and *L*w exactly.

## Scope and limitations

This is a materials archive, not a turnkey pipeline. Please note:

- The experiment runners were written to execute inside the original workspace
  (`uav_chapter4_suite_v2`) and refer to run folders by their original identifiers. Those strings are
  provenance records; the folders themselves are not part of this repository.
- Some experiment runners depend on run-time templates, package inventories and embedded copies of
  other packages that are left out (for example `templates/`, `adapter_resources/`,
  `PACKAGE_SHA256.json` and `frozen_selectors/`) and cannot be executed directly from this archive.
  The scripts in `scripts/` recompute the reported tables and the figure data from the included
  results.
- For the published policy of the authors' earlier study (reference [13] of the article), the
  archive includes the evaluation code (`src/published_policy_evaluation/`) and the stored per-map
  results and routes (`results/published_policy/`). `scripts/published_policy.py` recomputes the
  reported values from the stored results. The routes of that policy cannot be regenerated from this
  archive alone. Regenerating them requires the checkpoint used in the earlier study and run-time
  files of the evaluation package that are not included (for example its package inventory, its
  protocol records, its reference table and `frozen_selectors/`, its copy of `rule_selectors/`). The
  training and environment code of the earlier study is not included either. The checkpoint is
  available from the corresponding author on reasonable request.
- Also not included: training logs and intermediate checkpoints, the run notes and protocol records
  of the packages from `zigzag_local_search/` onward, the routes of the sensitivity evaluation
  (Tables S27–S29 are recomputed from its per-route results), and the raw logs of the preliminary
  sorties.
- Flight positions are published in a local metre frame whose origin is withheld (see
  `data/flight_logs/README.md`).
- The checkpoints of `relaxed_b1`, `relaxed_b2` and `relaxed_b4` differ from the files used in the
  runs in one string: the logging path stored in the `data` member was replaced by the path
  placeholder. The weights are unchanged; `provenance/CHECKPOINTS.json` gives the SHA-256 of both
  files and of `policy.pth`. Result files record the SHA-256 of the original files.
- Identical result files are stored once.

## License

- Code: MIT (`LICENSE`).
- Synthetic maps, checkpoints, flight data and result files: CC BY 4.0 (`LICENSE-DATA`).
- OSM-derived maps: derived from OpenStreetMap data, © OpenStreetMap contributors, ODbL 1.0 (`LICENSE-DATA`).
