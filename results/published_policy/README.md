# Published policy of the earlier study on the maps of this study (Section 5.7 and Note S18)

Results of the published policy of the authors' earlier study (reference [13] of the article), run
with the checkpoint used in that study and without further training on the maps of this study. The
values reported in Section 5.7 of the article and in Note S18 of the Supplementary Materials are
recomputed from these files by `python scripts/published_policy.py`.

## Files

| File | Contents |
|---|---|
| `raw_per_run.csv.gz` | One row per map for the routes produced by the policy (Raw routes, the primary result): the 900 Synthetic Confirmation maps (`split` = `replication`), the 720 Synthetic and 500 OSM-derived Test maps (`test`) and the 180 Validation maps (`validation`). |
| `refined_per_run.csv.gz` | The same 2,300 maps after connection refinement (Refined routes, a secondary result), with the columns of the refinement step. |
| `published_routes.csv.gz` | The stored routes of both stages as action sequences (4,600 rows). |
| `published_routes_manifest.json` | Row count, SHA-256 and action convention of the route file. |

## Procedure

- The checkpoint is the one used in the earlier study; no optimizer update was made
  (`optimizer_updates` = 0). The SHA-256 of the checkpoint file is in the column `model_sha256`
  (`ef88d12484fa6aca5841d1ec8b5f9f0df084552c3a9f8033f6d6889063400030`).
- The policy was run in the simulator of this study: the common initial condition (`start_r`,
  `start_c`, `start_heading`), the two-constant move-time model (`time_straight_sec`,
  `time_turn_sec`) and the action limit *H* (`max_steps`).
- The observation was built as in the environment of the earlier study, from the current position,
  the visited cells (marked with tanh(*R*/20), where *R* is the number of moves made so far into
  already visited cells) and the cell priorities divided by their maximum.
- At each step the action with the highest policy logit among the actions permitted by the Strict
  mask was taken, without sampling.
- The policy was not added to the candidate pools of the selection experiment.

The comparison on the Confirmation set, its metrics and its primary result (the Raw routes) were
specified before any method had been evaluated on these maps. The Test sets had been examined
during development, so their values are exploratory.

## Columns

`T_sec`, `Lw_sec` and `J_sec` are the completion time, the priority-weighted first-visit latency and
the mission score at λ = 0.5; `Tdagger_sec`, `Ltilde_sec` and `Jdagger_sec` are their
failure-inclusive forms, which are equal to them here because every route is complete
(`is_success` = 1). `steps` is the number of moves and `turns` the number of heading-changing moves.
The label `P0` in the columns `policy`, `method` and `condition` denotes this policy. In the stored
routes, actions are numbered 0 (row − 1), 1 (column + 1), 2 (row + 1) and 3 (column − 1), as in
`results/route_export/`.

The values of Strict PPO and of the keep-heading rule used in the comparisons are read from
`results/selection_experiment/inputs/normalized_inputs.csv.gz` (Confirmation set) and from the Test
results of the three Strict models (`results/main_seeds_8_77/` and
`src/refinement_relaxed_b6_40m/reference/`).

The evaluation code is in `src/published_policy_evaluation/`. The checkpoint used in the earlier
study (its SHA-256 is in the column `model_sha256`) and the training and environment code of that
study are not part of this repository. Regenerating the routes requires this checkpoint, which is
available from the corresponding author on reasonable request, and run-time files of the evaluation
package that are also left out of this repository; see “Scope and limitations” in the top-level
`README.md`. The values reported in the article are recomputed from the stored results.
