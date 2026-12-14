# Connection refinement of B6, β=0.5, 40M, and comparison of B=0, 1, 2, 4, 6

> English translation of [`README_KO.md`](README_KO.md), added in version 1.2.0 of the repository. The Korean file is the run note that accompanied this package and is the one listed in `PACKAGE_SHA256.json`. The note was written when the package was prepared for execution on the original server, so its instructions and its statements about what had or had not been checked or run describe that time. Chapter numbers such as `Chapter 5` are those of a working document of that time, not of the article. The top-level `README.md` describes the role of the package in the article and the result folders.

## 1. What is processed this time

The exact **40,001,536-step** model of the finished **COST11, FULL, B=6, β=0.5, seed=42** run is used.
It is the output of continuing the existing 20,004,864-step model to a total of 40M; another B6 model started from new weights,
or a 5M, 20M, 38M or best checkpoint, is not used in its place.

Default input folder:

```text
chapter4_COST11_B6_beta05_EXISTING20M_to40M_CP5M_VAL1M_seed42/
```

SHA-256 of the exact weights:

```text
eea33db123316cb34f6be101135c1d0101614660bce6b9ae66a0091bc1cdde6d
```

The default scope is **Validation 180 + Synthetic Test 720 + OSM Test 500 = 1,400 Raw/Refined pairs**.
The intermediate checkpoints are not all evaluated again; only the final 40M is used. No training or optimizer update is performed.

## 2. Running

Put the ZIP into `uav_chapter4_suite_v2` and run the following.

```bash
cd <ORIGINAL_WORKSPACE>/uav_chapter4_suite_v2
conda activate dqn_env
unzip -n refinement_relaxed_b6_40m.zip
python -u refinement_relaxed_b6_40m/run_b6_40m_refined.py \
  --root . --phase all --workers 3
```

No GPU is used. The target maps of the single B6 model are divided among 3 CPU processes.
Each process uses the same PyTorch thread setting (4) as the original evaluation. If CPU resources overlap with NTERM/NCOV and others
and the load is heavy, reduce to `--workers 1`. Existing training processes are not interrupted, and nothing is written to existing outputs.

To check the inputs only:

```bash
python -u refinement_relaxed_b6_40m/run_b6_40m_refined.py --root . --phase check
```

`check` is a check of files, metadata, hashes and comparison sets. It does not mean that the actual model loading/inference/connection refinement has been performed.

If the location of the original folder has changed, give the actual finished output folder as `--training-root PATH`.
That path must contain `plan.json`, the settings/registration information of the final run concerned, and the actual 40M weights.
There is no automatic substitution by an unverified model and no new training. On an input mismatch, a diagnostic ZIP is made and the run stops.

## 3. The first run restores the Raw action routes

The evaluation code of the existing B6 trainer stores per-map numerical JSON/CSV but not the full action sequence.
The first run therefore performs the following steps.

1. Generate the Raw action route with the original checkpoint, by the same CPU masked-argmax method.
2. Compare with the uploaded exact 40M record: map hash, initial position, heading, success/failure, T, Lw, steps, turns, revisits, detours and priority arrival times.
3. Store the matching Raw route separately as final, together with `raw_complete.json`.
4. Perform the common connection refinement, then replay and verify in the original environment.
5. Store the Refined route, the per-segment records, the preservation conditions and the file hashes as final.

This CPU inference is not retraining. Earlier Raw values are not modified, and the run does not proceed when the results differ.
Input differences and reproduction mismatches are left as errors, and Raw values are not copied into the Refined cells.

## 4. Conditions of connection refinement

`ch5_common.py`, `ch5_vendor/segment_graph_original.py`, `b124_core_guard.py` and
`b124_native_support.py` are **byte-identical** to those of the existing B1/B2/B4 connection-refinement package.

The method keeps **the first-visit order, the arrival heading at each first-visited cell, and the consumption/recharge and admissible-action rules of the original B=6 budget**,
and reduces only the time without increasing the number of moves of any connection segment.
On a tie in time, the existing connection segment is kept. It is not a procedure that re-optimizes the whole visiting order or simplifies the flight curve.
Failed routes are not optimized; the same actions and the failed state are preserved.

For the original environment/CNN, `_runtime/relaxed` of the server is used first. If it is absent, the `native_original` copy of the package
is used only when it matches exactly the SHA of each file registered in the original plan. This is not a substitution by another reward/model implementation.
The original B6 run has no `encoder_ablation` key. That key is not required; the check uses the hash of the actual original CNN file and, after the model is loaded,
`audit_cnn3_model`.

## 5. Reuse of earlier results

The following per-map Raw/Refined records, already verified in `B124_40M_REFINED_REVIEW.zip`, are included in the package in compressed form.

- **B0, B1, B2, B4:** β=0.5, final 40M, Validation 180 and Test 1,220.
- **BCD, WLG, STC:** Test 1,220 with connection refinement actually performed. Classical Validation Refined is not included, so that comparison is not made.

Their policies are not loaded again and their routes are not optimized again. They are used after their correspondence with the map hashes, initial conditions and time model of B6 has been checked.
The existing B6 5M Refined values are not mixed into this 40M budget table.

Main comparison sets:

- `B0_B6`: direct comparison of Strict40M vs Relaxed40M.
- `B0_B1_B2_B4_B6`: budget comparison of the five PPO policies at the same 40M.
- `B0_B1_B2_B4_B6_BCD_WLG`: the five PPO policies above + BCD/WLG.
- `B0_B1_B2_B4_B6_BCD_WLG_STC`: including STC as well.
- `MAIN5_B0_B6_BCD_WLG_STC`: the five methods for the main comparison of Chapter 5.

The common-success set of each comparison is **computed anew with B6 included**, and the means of all methods are taken again.
Equal values of n do not imply the same list of maps, so read them together with `comparison_group` and `common_success_map_ids.csv`.

The denominator of a success rate is the total number of targets, and that of a time mean is the own or common success count stated in the table.
Validation, Synthetic and OSM are kept apart, and Combined Test combines Synthetic+OSM only.
A–D are computed against BCD-Refined/WLG-Refined. Failures/ties are not counted as achieved, and the counts of A–D, which can overlap, are not summed.
The numbers that classify, on the same map, which method has the smaller T and Lw are **numbers of maps**, not times.

## 6. Output and resuming

```text
refinement_b6_common/
├── protocol.json
├── input_audit.json
├── evaluation_manifest.csv
├── index.html
├── methods/B6/
│   ├── raw_per_map.csv
│   ├── refined_per_map.csv
│   ├── audit_per_map.csv
│   ├── workers/
│   └── maps/<map_id_hash>/
│       ├── raw_complete.json
│       ├── raw_metrics.json
│       ├── raw_trace.npz
│       ├── refined_metrics.json
│       ├── refined_trace.npz
│       ├── refinement_audit.json
│       ├── segments.csv
│       ├── result.json
│       └── complete.json
├── logs/B6_part1.log  (same for part2 and part3)
├── report/
│   ├── audit.json
│   ├── all_B6_raw_refined_per_map.csv
│   ├── raw_vs_refined_B6.csv
│   ├── budget_validation180_refined.csv
│   ├── budget_synthetic720_refined.csv
│   ├── budget_osm500_refined.csv
│   ├── budget_combined1220_refined.csv
│   ├── common_success_raw_refined.csv
│   ├── common_success_map_ids.csv
│   ├── paired_refined_summary.csv
│   ├── paired_refined_map_outcomes.csv
│   ├── tier_pattern_refined_common.csv
│   ├── criteria_ABCD_REFINED_baselines.csv
│   ├── reused_reference_raw_refined_per_map.csv
│   └── B6_Refinement_KO.md
└── B6_40M_REFINED_REVIEW.zip
```

Log:

```bash
tail -n 40 -f refinement_b6_common/logs/B6_part1.log
```

After an interruption, **run the same command again**. Maps whose Raw route is final continue from post-processing without model inference.
For maps completed up to Refined, both steps are skipped. The per-map cache is reused even when `--workers` is changed from 3 to 1.
A damaged final cache is not regarded as absent and overwritten; it is treated as an error.

To regenerate the report/ZIP only:

```bash
python -u refinement_relaxed_b6_40m/run_b6_40m_refined.py --root . --phase report
```

To limit the scope, use `--scope validation` or `--scope test`.
The suffix `_validation` or `_test` is added to the default output folder, so the run is not mixed with runs of another scope.
In that case, give the same scope to the report command as well, or state `--out`.

`--cached-only` post-processes only when a final stored Raw route exists in **this new output**. It does not mean that post-processing is possible from the original numerical CSV alone.

The earlier KMZ manifest, waypoints and aircraft files are not changed. `result.json` and the traces are material for later route extraction;
this package does not generate KMZ files or perform or verify actual flights.

## 7. Scope of the verification

27 local unit and integration checks were performed. They covered the metadata correspondence between the 1,400 rows of the exact uploaded B6 40M Raw record and the 18,520 earlier reference rows,
the B6 budget, the actual occurrence of improvements in post-processing, preservation of first visits/headings, preservation of failures, rejection of a damaged cache, resumption after interruption, parallel CPU processing and the denominators.
The source_context connection check is a file-path test that uses the actual uploaded metadata and a **mock of the weight content**; it is not a check of actual model loading.

On **2 actual route samples of the earlier uploaded B6 5M**, it was additionally checked that the Refined metrics computed with the same engine agree with the earlier values.
These two samples are not used as B6 40M results.

The local environment does not have the user's 40M model weights, the full set of original maps or the SB3 environment, so **the actual model inference and connection refinement of the 1,400 maps must be run on the server**.
The present package is code for running the computation, not a completed result containing new performance values. The detailed record is in `validation/`.
