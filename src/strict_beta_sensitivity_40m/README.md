# Table 5.16: β sensitivity of Strict at 40M, comparison of Raw and Refined

> English translation of [`README_KO.md`](README_KO.md), added in version 1.2.0 of the repository. The Korean file is the run note that accompanied this package and is the one listed in `PACKAGE_SHA256.json`; [`VALIDATION_EN.md`](VALIDATION_EN.md) is the translation of `VALIDATION.md`. The note was written when the package was prepared for execution on the original server, so its instructions and its statements about what had or had not been checked or run describe that time. Table and chapter numbers such as `Table 5.16` are those of a working document of that time, not of the article. The top-level `README.md` describes the role of the package in the article and the result folders.

## Running

Place this folder under the existing `uav_chapter4_suite_v2` and run. Keep the files of the package together.

```bash
conda activate dqn_env
python -u strict_beta_sensitivity_40m/run_table516_strict40m_refined.py \
  --root . --phase all --workers 3
```

To check the inputs only first, use `--phase check`; to make only the report of completed/partial results, use `--phase report`. When run again, completed maps are reused. `--workers 4` is accepted as well, but the actual number of processes is at most 3, matching the three β.

## Scope of the evaluation

- Strict(B=0), COST11, FULL, seed42, β=0 / 0.5 / 1.0.
- The **same 40M checkpoint** of each β: actual 40,001,536 steps. It is not replaced by a different amount of training or by the latest last_model.
- The same **180 Synthetic Validation maps**. 540 Raw/Refined pairs in total.
- No rollout is performed on Train 900, Synthetic Test 720 or OSM 500. There is no new training or optimizer update.
- This code does not change the existing Relaxed sensitivity of Table 5.15, the Four-way of Table 5.5, the COST1 search or the B=1, 2, 4 training.

## Why is PPO inference needed when only existing results are read?

The validation evaluator of the uploaded `run_strict_50m.py`, and `validate_strict_20M_40M_every5M.py`, which uses it, originally stored per-map performance JSON/CSV. They are **built so that neither the primitive action sequence nor the full trajectory is stored**. The original route must not be reconstructed from the mean T/Lw or the first-arrival times alone.

This package therefore proceeds as follows.

1. The registered 40M checkpoints and hashes of the original training plan, the fixed COST11 source and the Validation list are checked.
2. The existing per-map Raw values are read as the reference for verification. Completion/failure and the evaluation steps are not modified.
3. If an action route has already been stored in the new output folder, it is reused as it is. If there is none, **deterministic CPU inference with the same 40M checkpoint** is performed and the route is stored. This is not new training.
4. The restored Raw T/Lw, the numbers of moves, turns and revisits, the map hash and the start position and heading are compared with the original Raw record. A mismatch is not ignored.
5. The common connection refinement is actually applied to the stored Raw route, and the result is replayed in the original environment.
6. The means before and after are recomputed on the common-success set of all three β.

At the first run, if the original evaluation folder holds numerical records only, **the Raw routes of all 540 must be generated**. From the next run on, the newly stored routes are reused. Even if the run stops during connection refinement, the Raw routes finalized before that remain.

`--cached-only` is an auxiliary option that prevents checkpoints from being loaded. If this output folder has no action routes, the run stops explicitly and does not copy the CSV as Refined. Do not add this option at the first run.

## The same connection-refinement engine

`ch5_common.py` and `ch5_vendor/segment_graph_original.py`, used in the earlier `CH5_REMAINING_TASKS_v1` / the common post-processing of Chapter 5, are included byte-identically.

- First-visit order fixed.
- Arrival heading at each first-visited cell fixed.
- The original progress rule of Strict is kept (B=0). The detour_budget_max=6 retained in the settings file is not interpreted as B=6 behaviour.
- T-only objective.
- Constraint that the number of moves of each connection segment does not increase over the original.
- On a numerical tie, the original connection is kept.
- A failed route keeps its failed state and original action sequence.

A conclusion that there is no improvement is also recorded only after this procedure has actually been applied and verified. The fact that there were 0 changes for β=0.5 on the Test set is not applied in its place to the three β on Validation.

## Paths of the originals

Default training plan:

```text
strict_beta_runs_seed42/plan.json
```

Default Raw numerical records:

```text
cost11_strict_validation_20M_40M_every5M/validation/<beta>/step_40001536/
strict_beta_runs_seed42/validation/<beta>/step_40001536/
```

The training plan contains the history that β=0.5 went through the earlier 20M continued training, but the weight that is selected is **the single currently registered one at 40,001,536 steps**. The difference in the format of the experiment records of the three models (the continuation spec of β=0.5 has no encoder_ablation key) is handled by checking the hash of the original CNN source and the loaded model; nothing is changed arbitrarily.

If the actual locations differ:

```bash
python -u strict_beta_sensitivity_40m/run_table516_strict40m_refined.py \
  --root . --phase all --workers 3 \
  --training-root /actual/Strict_training_plan_folder \
  --validation-root /actual/Raw_validation_results_folder
```

If the original full manifest has been moved/deleted, `report/validation_manifest180.csv` exported by the existing Raw evaluation is read and used only if it matches the previously verified list of 180 IDs/hashes. In no case is a new Validation split made. Even where the map_id path contains `test/`, the actual split follows `split=validation` of the manifest.

The existing original files are used read-only. Because entries may be added to the checkpoint registry of training in progress, the whole registry is not locked; **the fixed 40M entries to be used this time and the actual weight bytes** are verified. Other training processes are not terminated.

## Output

```text
chapter5_TABLE516_STRICT40M_BETA_REFINED_VAL180_v1/
├── protocol.json
├── input_audit.json
├── validation_manifest.csv
├── index.html
├── methods/
│   ├── strict_b0/
│   ├── strict_b05/
│   └── strict_b1/
├── logs/
├── report/
│   ├── table_5_16_strict40m_raw_refined.csv
│   ├── all_betas_validation_raw_refined_per_map.csv
│   ├── refinement_audit_per_map.csv
│   ├── common_success_maps.csv
│   ├── beta_pairwise_refined.csv
│   ├── checkpoint_status.csv
│   ├── raw_reproduction_audit.json
│   ├── Table_5_16_KO.md
│   └── audit.json
└── TABLE516_STRICT40M_BETA_REFINED_REVIEW.zip
```

The table holds successes/180, the common-success n, Raw T/Lw, Refined T/Lw, the two time reduction rates and the number of routes actually changed. `Lw/T` is stored separately as **mean Lw / mean T**. Success rates refer to all 180 maps, and time comparisons to the **same maps** on which all three β succeed.

The state is `COMPLETE` only when three β × 180 maps are finished and the Raw verification agrees. When only part has been processed, the overall common means are not used as if they were a completed result; `PARTIAL` and "awaiting computation" are shown. Refined is not filled in from Raw values alone.

The ZIP holds all per-map values and check results and route samples for each β. Model weights and the full original maps are not included. If this ZIP is delivered after the run, Table 5.16 and its interpretation can be replaced with the actual Refined results.

## Interruption and resuming

Run the same command again. If `raw_complete.json` has been stored, processing continues from post-processing without PPO inference. If `complete.json` has been finalized, neither inference nor connection refinement is repeated. If the hash of a completed file has changed, it is not silently overwritten but reported as an error.

If the protocol or the original models have actually changed, a different `--out` must be used. When this package is modified, existing results are not to be mixed in as if they were from the same experiment.

If the input stage fails, `TABLE516_INPUT_DIAGNOSTIC.zip` is generated. The failure means a missing/mismatched input, not an experimental success rate of 0.

## Scope of the verification

See `VALIDATION.md` and `validation/`. Results on the local test maps are not experimental values of the paper. The generation of the 540 routes with the actual registered checkpoints loaded, and their connection refinement, are performed on the user's server.
