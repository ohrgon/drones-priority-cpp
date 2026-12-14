# Table 5.14: new 5M training of κ=1 only → Validation → connection refinement

> English translation of [`README_KO.md`](README_KO.md), added in version 1.2.0 of the repository. The Korean file is the run note that accompanied this package and is the one listed in `PACKAGE_SHA256.json`. The note was written when the package was prepared for execution on the original server, so its instructions and its statements about what had or had not been checked or run describe that time. Table numbers such as `Table 5.14` are those of a working document of that time, not of the article. The top-level `README.md` describes the role of the package in the article and the result folders.

No search for the existing COST1 model is carried out. **Only the κ=1 condition is trained for 5M from new initial weights**; the final model is evaluated on the existing 180 Validation maps and then connection-refined. For κ=3, 7, 9, 10, 11, 12, 13, 14, the 1,440 per-map Raw/Refined records already stored are reused as they are.

## What is newly done

| Target | Training | Route inference | Connection refinement | Recomputation of means |
|---|---|---|---|---|
| κ=1 | new, 0→5M | Validation 180 only | the same common engine | done |
| the eight existing κ | not done | not done | not done | re-aggregated on the new common map set only |

Reproduction of the earlier success count 165/180 of κ=1 or of the earlier means is not required as a completion condition. **The κ=1 of this run is a new retraining result** and is kept independently of the earlier κ=1 record. Even with the same seed, bit-level identity with the earlier run is not claimed.

## Fixed conditions

- κ=1 / Relaxed B=6 / β=0.5 / FULL / seed=42.
- CNN3/no-clock of the original C3NT: 6-channel map + heading + remaining budget, 261 combined features.
- H=ceil(5N), +2 on completion, new-visit reward +1/N, reward 0 on failure at the external limit, and the truncation bootstrap are kept.
- New training amount 5,000,000; the actual end in units of PPO updates is 5,005,312 steps. This is the same 5M comparison as for the other κ, not 40M.
- num_envs=8, n_steps=1024, batch_size=2048, n_epochs=4, gamma=1, gae_lambda=0.95, ent_coef=0.0005, clip_range=0.2, target_kl=0.02.
- Original learning rate max(5e-5, 2.5e-4×progress). The Adam state is not taken from another COST.
- The original checkpoint interval of 200,000 steps and the recovery requests every 50,000 steps (the actual saving is at the boundary of a completed update) are kept. Intermediate checkpoints are not evaluated or selected; only the final fixed 5M is evaluated.
- Training: the original Synthetic Train 900; evaluation: the original Synthetic Validation 180. Test 720 / OSM500 are neither read nor run.

## Running

With the ZIP placed in the suite folder:

```bash
cd <ORIGINAL_WORKSPACE>/uav_chapter4_suite_v2
conda activate dqn_env
unzip -n CH5_KAPPA1_FRESH5M_v1.zip
python -u CH5_KAPPA1_FRESH5M_v1/run_kappa1_fresh5m.py \
  --root . --gpu 0 --phase all --workers 3
```

GPU 0 is only the default; it has not been confirmed to be free at present. Give the number of an available GPU as `--gpu` at the first run. Validation/connection refinement uses the CPU only. In a shell in which the GPUs are renumbered by CUDA_VISIBLE_DEVICES, use the number visible to that process.

The training output appears both in the current terminal and in `logs/kappa1_train.log`. NTERM/NCOV on GPUs 2 and 3 are not stopped, and nothing is written to existing outputs. The existing COST1 and COST11 models are not loaded.

### Running by phase, and resuming

- `--phase check`: data identity and preflight check of the original model/environment. No training update.
- `--phase train`: only up to the 5M training of the new κ=1. Then run `--phase refine`.
- `--phase refine`: with the finished **new κ=1 5M model**, Validation 180 evaluation, connection refinement and re-aggregation of the nine conditions.
- `--phase report`: only generate the tables/ZIP from the stored completed results. No new training or inference.
- `--phase all`: training → Validation/Refined → tables.

If interrupted, run again with the same command. The original full-state recovery function is used for the new training, and a 5M run that is already complete is not trained again. If the Validation Raw routes are stored, processing starts from connection refinement; if Refined is complete as well, the stored results are reused. Do not delete the output folder.

After the preflight check the device and the training settings are fixed, so keep the same `--gpu` when resuming training. `--phase refine` and `report` do not need a GPU number. If CPU training is needed, use `--device cpu` from the first run.

## Data paths

The package includes only the Train900+Validation180 rows of the existing manifest (the models and the map arrays themselves are not included). The `.npy` files on the original server are read. The original absolute paths and the `train/` and `test/` locations above the current suite are checked. There is no recursive search and no search of old COST1 folders.

If only the map folder has been moved:

```bash
python -u CH5_KAPPA1_FRESH5M_v1/run_kappa1_fresh5m.py \
  --root . --dataset-root /actual/mix_dataset2 --gpu 0 --phase all --workers 3
```

`--dataset-root` is the path that contains `train/...` and `test/...` of the original map_id. Files are not accepted by name alone; the hashes of the original map arrays and the 180 Validation initial conditions are checked. No new dataset is made and no Test maps are substituted. The existing 8 CSV files are included in the package, so no further collection is needed.

## Output

```text
chapter5_TABLE514_KAPPA1_FRESH5M_v1/
  protocol.json
  manifest.csv
  source_snapshot/
  runs/ppo_relaxedB6_NRG1_C3NT_b0.5_g1_l0.95_budgetobs_seed42/
    last_model.zip
    checkpoints.json
    status.json
    training_updates.csv
    resume/   # full-state recovery while in progress
  validation_refinement/maps/<map_id_hash>/
    raw_trace.npz
    raw_metrics.json
    raw_complete.json
    refined_trace.npz
    refined_metrics.json
    refinement_audit.json
    segments.csv
    complete.json
  logs/kappa1_train.log
  audit/
  report/
    cost1_fresh_per_map.csv
    table_5_14a_historical_RAW_n163.csv
    existing_eight_RAW_REFINED_n167.csv
    existing_eight_common_success_maps.csv
    table_5_14b_nine_costs_RAW_REFINED.csv  # after all 180 are complete
    nine_common_success_maps.csv
    per_map_nine_costs.csv
    Table_5_14b_KO.md
    audit.json
  TABLE514_KAPPA1_FRESH5M_REVIEW.zip
```

The time means of the new Table 5.14(b) are computed on the same maps on which κ=1, 3, 7, 9, 10, 11, 12, 13, 14 all succeed. The earlier 163/167 are not fixed. Because κ=1 is newly trained, the success count itself is also recorded as a new result. **The routes of the other κ are unchanged, but the means shown for them can change when the common set changes.** If the common-success set is empty, the success rates are reported and the time means are left undefined. Failed routes are not turned into completed ones.

Table 5.14(a) is kept as the historical Raw table that includes the earlier κ1, and the new κ1 row alone is not inserted into it. In the new nine-condition table, only κ1 is marked fresh_rerun and the others existing_saved_result.

## Basis of the implementation and scope of the verification

The reward, mask, physics and CNN are the uploaded original COST1 code. The PPO trainer is the uploaded original NRG1 trainer with `transform_trainer` of the original `run_nrg1_c3nt.py` applied. The paths and hashes of the source data are recorded in `native_provenance.json`. No search of the large existing output files and no change of the cost coefficient of the COST11 weights is carried out.

The log compatibility layer of the existing `run_nrg1_c3nt_logfix.py` is applied only to the issue of the optional diagnostic columns of the episode CSV. The environment transition, reward, optimizer, learning rate and recovery code are not changed.

Connection refinement uses `ch5_common.py` and `SegmentGraph` of the earlier package unchanged. The first-visit order, arrival headings and original B6 action rule are kept, and the number of moves of each segment is not increased.

The local checks cover the re-aggregation of the table, data membership, the original COST1 reward and mask environment, the common refinement of temporary test routes, cache integrity and so on. **The environment in which this was written has no gymnasium/SB3/sb3-contrib, so model construction, GPU training and recovery after interruption were not actually executed.** Training starts after the original preflight check has run in the existing dqn_env of the server. Temporary test routes are not used as values of the paper. The 180 actual results have to be obtained after the server run.
