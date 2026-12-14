# Table 5.14(b): adding κ=5, 15, 20 (5M / Validation180 / Raw–Refined)

> English translation of [`README_KO.md`](README_KO.md), added in version 1.2.0 of the repository. The Korean file is the run note that accompanied this package and is the one listed in `PACKAGE_SHA256.json`. The note was written when the package was prepared for execution on the original server, so its instructions and its statements about what had or had not been checked or run describe that time. Table numbers such as `Table 5.14` are those of a working document of that time, not of the article. The top-level `README.md` describes the role of the package in the article and the result folders.

## Running

Place this ZIP in the existing `uav_chapter4_suite_v2` folder, unpack it, and run in the **existing dqn_env**.

```bash
unzip -n kappa_sweep_5m.zip
python -u kappa_sweep_5m/run_kappa5_15_20.py \
  --root . --gpus 0 --phase all --workers 3
```

`--gpus 0` trains **κ=5 → 15 → 20 in sequence** on the single GPU 0. The three conditions are then processed one after another by CPU Validation/connection refinement. It does not mean that GPU 0 is free; if another GPU is needed, change the number at the first run. Other training processes are not terminated and existing output folders are not deleted.

For example, if three GPUs are actually free, `--gpus 0 1 2` trains the κ values in parallel. It is better not to assign a GPU that is also used by the existing No-mask/Boundary-only training. Even when several GPUs are given, Validation/connection refinement proceeds one κ at a time, and `--workers` is the number of CPU workers assigned to that κ.

## Exact scope

| Item | What is done |
|---|---|
| New training | **κ=5, 15, 20 only**, each 0→5M with its own independent new weights and Adam state |
| Reused | the stored per-map Raw/Refined results of κ=1, 3, 7, 9, 10, 11, 12, 13, 14 |
| Final comparison | **the 12 conditions 1, 3, 5, 7, 9, 10, 11, 12, 13, 14, 15, 20** |
| Mask/reward | Relaxed B=6, FULL, β=0.5, H=ceil(5N), seed=42 |
| CNN | the original CNN3/no-clock, 6 map channels + heading + remaining budget, 261-dimensional combined |
| Training data | the original 900 Synthetic Train maps |
| Evaluation data | the original 180 Synthetic Validation maps only |
| Not run | Test 720, OSM 500, and training, inference and connection refinement of the 9 existing conditions |
| Evaluation point | the fixed final 5M only; no evaluation or selection of intermediate checkpoints |
| Connection refinement | the uploaded ch5_common.py / SegmentGraph unchanged, fixed-heading T-only |

**The 20 here is the cost coefficient κ=20. It is neither 20M/40M training nor a sweep over all integers κ from 1 to 20.** Earlier reported Raw values or success counts of the three new conditions are not forced to be reproduced. New results are marked `fresh_added_run` and the nine existing conditions `existing_saved_result`. The numbers of the earlier Table 5.14(a) are neither used as a completion condition for the new training nor overwritten.

## The original 5M training settings are kept

The settings of `upstream/reference/training_settings.json` are used unchanged: num_envs=8, n_steps=1024, batch_size=2048, n_epochs=4, gamma=1, gae_lambda=0.95, ent_coef=0.0005, clip_range=0.2, target_kl=0.02. The learning rate is `max(5e-5, 2.5e-4 × progress)`, and the PPO updates for the nominal 5,000,000 actually end at 5,005,312 steps.

As in the existing κ=1 code, **intermediate checkpoints every 200,000 steps and recovery-state requests every 50,000 steps** are kept. The actual saving takes place at the boundary of a completed optimizer update. This κ experiment is therefore separate from the preceding No-mask/Boundary-only job with ‘40M without intermediate saving’. Intermediate saved files are not selected by Validation score; the fixed final 5M is used.

Only the time-cost term changes, as follows.

```text
r = Δnew_active/N
    - κ × [(1-β) + β × W_pre/W_total] × Δt / [ceil(5N) × t_turn]
    + 2 × I(complete)
```

The new-visit term `1/N`, the completion term `+2`, the reward 0 at a failed termination, the external step limit and the truncation bootstrap are kept. The physical time coefficients, action mask, observation, initial conditions, CNN, PPO update and connection-refinement algorithm are not changed. In the core of `source_snapshot`, only the two cost terms and the corresponding changes in the return identity and diagnostics are applied, and the same actions are replayed to check that there is no difference other than κ.

## How the results of the 9 existing conditions are read

The 1,440 rows of the eight existing κ=3, 7, 9, 10, 11, 12, 13, 14 are included in the uploaded package and are reused as they are. **The training result of κ=1 is not included in the code ZIP, so the result stored on the server is read. Neither the model weights nor a new inference of the per-map routes is needed.**

The locations that are checked automatically are limited to the following. Large result folders are not searched recursively, and old models are not looked for.

```text
<root>/chapter5_TABLE514_KAPPA1_FRESH5M_v1/report/per_map_nine_costs.csv
<root>/chapter5_TABLE514_KAPPA1_FRESH5M_v1/report/cost1_fresh_per_map.csv
<root>/chapter5_TABLE514_KAPPA1_FRESH5M_v1/TABLE514_KAPPA1_FRESH5M_REVIEW.zip
<root>/TABLE514_KAPPA1_FRESH5M_REVIEW.zip
<root>/TABLE514_KAPPA1_FRESH5M_REVIEW(1).zip
```

If the result is elsewhere, give the original result folder, the CSV or the result ZIP directly.

```bash
python -u kappa_sweep_5m/run_kappa5_15_20.py \
  --root . --gpus 0 --phase all --workers 3 \
  --existing-nine /actual/path/TABLE514_KAPPA1_FRESH5M_REVIEW.zip
```

Before reuse, the list of the 180 Validation maps, the map hashes, the initial-condition IDs, the 5M step and the κ=1 checkpoint ID are checked, and if the other eight conditions are included, their times, successes and step counts are compared with the eight original CSV files. The accepted κ=1 record is fixed in `existing_reference` of the new output. **The original results are not modified.**

If the κ=1 data are not at the automatic locations, the new training of 5, 15 and 20 proceeds, but the final 12-condition table is left as `PARTIAL`. κ=1 is not retrained, and its row is not made by copying one row of a table of means. After the three conditions are complete, it is enough to give the data and run only the command below.

```bash
python -u kappa_sweep_5m/run_kappa5_15_20.py \
  --root . --phase report \
  --existing-nine /actual/path/TABLE514_KAPPA1_FRESH5M_REVIEW.zip
```

`report` reads stored results only and performs no new training, model inference or connection refinement. Exit code 2 of `all/refine/report` is the `PARTIAL` state, in which the data of the final 12 conditions have not all been gathered yet; it is different from the success code 0. If an explicitly given file is wrong or results conflict, the run stops.

## Running by phase, and resuming

```text
--phase all     : 5M training of the three new conditions → Validation180/connection refinement → re-aggregation of the 12 conditions
--phase train   : training of the three new conditions only
--phase refine  : process only the missing Validation Raw/Refined with the finished new final models
--phase report  : regenerate only the tables/review ZIP from the stored results
--phase check   : preflight check of the original code only; no optimizer update
```

If training is interrupted, run again with **the same command, the same GPU numbers and the same output folder**. The original full-state recovery already saved by this new run is used. If the 5M training of a new κ is complete, it is not retrained. If the corresponding Validation Raw is stored, processing starts from connection refinement, and if Refined is complete as well, it is reused. All maps, successful or failed, are recorded, and a new failed route is not turned into a completed one.

Even where the earlier failed-prefix diagnostics of the eight existing conditions contain values of a partial connection refinement, the raw data are preserved as they are. Such values are not used as the T/Lw of a completed route. For the three new conditions, the failed action trace is preserved unchanged, following the uploaded common_refine rule.

If only the map `.npy` files have been moved to another path, give `--dataset-root` the folder that contains `train/...` and `test/...` of the original map_id. Files originally designated as Validation may also lie under the `test/...` path; they are **distinguished by the split of the manifest**. A new split is not constructed from file names alone.

```bash
python -u kappa_sweep_5m/run_kappa5_15_20.py \
  --root . --dataset-root /actual/mix_dataset2 --gpus 0 --phase all --workers 3
```

## Output

```text
chapter5_TABLE514_KAPPA5_15_20_FRESH5M_v1/
  plan.json
  existing_reference/                 # read-only reference copy of the stored existing κ=1 values
  cost5/                              # cost15/ and cost20/ have the same structure
    protocol.json
    manifest.csv                      # Train900 + Validation180 only
    source_snapshot/
    runs/<cost-specific-run-id>/
      last_model.zip
      checkpoints.json
      status.json
      training_updates.csv
      resume/                         # recovery state while training is in progress
    validation_refinement/maps/<map_id_hash>/
      raw_trace.npz
      raw_metrics.json
      raw_complete.json
      refined_trace.npz
      refined_metrics.json
      refinement_audit.json
      summary.json
      complete.json
    report/per_map.csv                # 180 rows of one κ condition
  report/
    per_map_added_costs.csv            # 540 rows when the three new conditions are complete
    added_three_common_RAW_REFINED.csv # common set of the three new conditions only (auxiliary)
    per_map_twelve_costs.csv           # existing 9 + new 3, 2,160 rows in total
    table_5_14b_twelve_costs_RAW_REFINED.csv
    twelve_common_success_maps.csv
    Table_5_14b_KO.md
    audit.json
  logs/kappa5_train.log                # train/refine log of each condition
  TABLE514_KAPPA5_15_20_REVIEW.zip      # file to deliver for use in the document
```

One per-map row holds both the Raw and the Refined values. The 3 new conditions give **540 pairs** and the final 12 conditions **2,160 pairs**. Only the records of completed conditions enter the final bundle; detailed progress during partial processing remains in `report/audit.json` of each condition and in the per-map commit files.

**All time means of Table 5.14(b) are recomputed on the new intersection of maps on which all 12 κ succeed.** The earlier common counts of 163 or 167 are not fixed. Even though the nine existing routes are not rerun, the means shown in the table can change when the common set changes. If the common-success set is empty, the success counts are reported and the time means are left as ‘—’.

## Implementation and scope of the checks

`upstream/` is a byte-for-byte preserved copy of the κ=1 code ZIP uploaded this time. The hashes of the original PPO trainer, CNN, physics/mask and recovery code, `ch5_common.py` and `SegmentGraph` are checked. The two new run modules handle only the per-κ copies/metadata, the application of the cost coefficient, process separation, the reused inputs and the 12-condition aggregation.

The local automatic checks cover, in the actual original environment, the scale of the cost term and the handling of completion/limit/failure; identical physics/mask/observation for the same actions; the common connection refinement; separation of the per-κ modules in spawned CPU workers; reuse of the Raw/Refined cache; reading of the existing result CSV/ZIP; recomputation of the new common set; and rejection of mixed or tampered data. Test maps and temporary values are not results of the paper.

The environment in which this was written has no gymnasium / stable-baselines3 / sb3-contrib, so the actual PPO construction, the 5M GPU training and the optimizer recovery were not executed. The uploaded original preflight check and the training are executed in **the existing dqn_env of the server (SB3 and sb3-contrib 2.7.0)**. The package does not install or upgrade libraries automatically.
