# Changes

## 1.2.1 (2026-12-15)

Wording only. No data, result, model or code file is changed.

Changed

- `README.md`, `results/published_policy/README.md` and `provenance/RENAME_MAP.md` call the file that
  holds the policy of the earlier study "the checkpoint used in the earlier study", as the article
  does. Version 1.2.0 called it the "weight file" and its contents the "published weights". The item
  on this policy under "Scope and limitations" in `README.md` states what regenerating its routes
  requires: this checkpoint and run-time files of the evaluation package that are not included.
- `results/TABLE_SOURCE_MAP.json`: the caption of Figure 1 follows the article.

## 1.2.0 (2026-12-14)

Title and table numbers follow the article "Planner Selection for Single-UAV Coverage with
Priority-Weighted First-Visit Latency and Completion Time".

Added

- Table scripts: `scripts/reproduce.py` with `scripts/tables/` recomputes the 47 tables with computed
  values and compares every cell with the article (`results/manuscript_values.json`);
  `scripts/figure_data.py` recomputes the values plotted in Figures 2, 3, 4, S2, S3 and S4.
  `results/TABLE_SOURCE_MAP.json` now covers all 59 tables and 9 figures.
- Published policy of the earlier study: `results/published_policy/` holds its per-map results and
  routes on the maps of this study, `scripts/published_policy.py` recomputes the values of
  Section 5.7 and Note S18, and `src/published_policy_evaluation/` is the evaluation code. The weight
  file and the training and environment code of the earlier study are not included.
- Maps: the Synthetic Train (900), Validation (180) and Confirmation (900) sets, with
  `data/manifest_all_sets.csv`; the generator `src/map_generator/` and
  `scripts/generate_confirmation_maps.py`.
- Checkpoints: Relaxed with B = 1, 2, 4 for seeds 8, 42 and 77 (nine files).
- Results: `baseline_admissibility`, `budget_b1_b2_b4_seeds_8_77`, `checkpoint_validation_seed42`,
  `confirmation_set`, `fixed_selectors`, `local_search`, `mask_controls_three_seeds`,
  `published_policy`, `ratio_rule_controls`, `reward_components`, `route_export`,
  `selection_candidates_relaxed_b124`, `selection_experiment`, `selection_planning_time`,
  `sensitivity_priority_start`, `strict_beta_seed42`, `zigzag_sweeps`, and `figure_data`.
- Flight data: `data/preliminary_flights/` (derived tables of the four preliminary sorties).
- Experiment packages: `zigzag_local_search`, `rule_selectors`, `ratio_rule`, `confirmation_set`,
  `selection_candidates_relaxed_b124`, `selection_analysis`, `selection_planning_time`,
  `sensitivity_priority_start`, `route_export`, `reward_components_seeds_8_77`,
  `mask_controls_three_seeds`, `budget_b1_b2_b4_seeds_8_77`, `strict_beta_evaluation`,
  `published_policy_evaluation`.
- English translations of the Korean run notes of the earlier packages: `README.md` beside each
  `README_KO.md`, and `VALIDATION_EN.md` in `src/strict_beta_sensitivity_40m/`.
- `data/flight_logs/README.md` lists the Korean flight-app messages of the flight records
  (`APP.tip`, `APP.warning`) with English translations.

Changed

- `scripts/table23_reproduce.py` is replaced by `scripts/reproduce.py --table "Table 3"`, and
  `scripts/table24_reproduce.py` by `scripts/cpu_timing_analysis.py` (same computation; the output
  files are named `pooled_CPU_planning_times.csv` and `seedwise_CPU_planning_times.csv`).
- `data/flight_logs/route_binding.csv`: columns `used_in_table23` and `table23_T_exec_s` are named
  `in_table_3` and `T_exec_s`.
- `results/SOURCE_GROUPS.json` and `provenance/PACKER_MISSING_ITEMS.json` (status lists of the first
  bundle) are removed; `results/TABLE_SOURCE_MAP.json` now covers every table and figure.
- README files and `CITATION.cff` use the title and the table, figure and equation numbers of the
  article; the Korean run notes of the earlier packages (`README_KO.md`) are unchanged.

## 1.1.0 and earlier

See the release notes of the repository.
