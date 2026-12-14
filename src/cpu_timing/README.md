# CPU run-time measurement for UAV route planning, V3

> English translation of [`README_KO.md`](README_KO.md), added in version 1.2.0 of the repository. The Korean file is the run note that accompanied this package and is the one listed in `PACKAGE_SHA256.json`. The note was written when the package was prepared for execution on the original server, so its instructions and its statements about checks describe that time. The top-level `README.md` describes the role of the package in the article and the result folders.

**The existing code, final models and Test maps on the server are used directly. No model retraining is needed.** V3 supports the folder layout of the original `uav_chapter4_suite_v2` and of the previously collected repositories. The measurement runs in parallel in up to three model processes and is gathered in one output folder.

## 1. Running directly on the original server

Activate the conda environment that was used for training. Unpack V3 into a **new `cpu_timing_package_v3` folder** inside `uav_chapter4_suite_v2` and run the commands below. `--suite-root ..` refers to the original experiment folder one level up. The V1 and V2 files are not overwritten.

```bash
cd cpu_timing_package_v3
```

First check the inputs, models and CPU settings. This step does not measure time.

```bash
python benchmark_cpu.py --suite-root .. \
  --maps-per-source 2 --workers 3 --threads 4 \
  --check-only --out timing_check_v3
```

Next is a small run that includes actual route generation and refinement.

```bash
python -u benchmark_cpu.py --suite-root .. \
  --maps-per-source 2 --repeats 1 --workers 3 --threads 4 \
  --out timing_smoke_v3
```

Two Synthetic and two OSM maps are run once with each of the six models, which gives **24 measurements**. The maps are selected in a fixed hash order. This result is for checking that the run works and is not used as a result for the whole Test set.

After confirming that the run works, measure the whole set.

```bash
python -u benchmark_cpu.py --suite-root .. \
  --repeats 3 --workers 3 --threads 4 --out timing_full_v3
```

The default scope is the six models (Strict and Relaxed × seeds 8, 42 and 77), 720 Synthetic + 500 OSM maps, and three repetitions per map. The total is **`1,220 × 6 × 3 = 21,960` measurements**, not counting warm-up. The default of `--workers` is 1, so for a parallel run state 3 explicitly as above.

## 2. Choosing the option that matches the file layout at hand

Use only one of `--suite-root` and `--repo-root`. The relative paths below assume that the V3 folder is placed inside the original suite. If the files are elsewhere, give the actual folder path to the option.

| Existing input | Option to give | Source layout that is checked |
|---|---|---|
| Original experiment folder on the server (preferred) | `--suite-root ..` | Registered code, model and Test paths of the original suite |
| Earlier 1 GB collection | `--repo-root ../../drones-priority-cpp-1gb` | `src/MAIN_SEEDS_8_77` and the `audit` metadata |
| cpp2 collection | `--repo-root ../../drones-priority-cpp2` | `src/original/root0/MAIN_SEEDS_8_77` |
| Public repository layout | `--repo-root ../../drones-priority-cpp` | `src/main_seeds_8_77` and `provenance` |

For example, to make a small measurement with the 1 GB collection already received, use the following.

```bash
python -u benchmark_cpu.py --repo-root ../../drones-priority-cpp-1gb \
  --maps-per-source 2 --repeats 1 --workers 3 --threads 4 \
  --out timing_smoke_v3
```

Only the input connection changes; no new maps are generated, and no search of all files, large copy or download is performed. If a model or source package is missing or its hash differs from the registered value, the run stops and reports the exact paths that were checked. File names are not matched approximately, and no arbitrary model is substituted.

### When the inputs are not found

```bash
python diagnose_cpu_inputs.py --suite-root .. --out cpu_inputs_report.json
```

Send the generated **`cpu_inputs_report.json` together with the last error message**. The diagnostic tool checks small metadata, source lists and the presence of model files at fixed paths and to a limited depth. It does not run models or modify the originals, and the report by itself does not mean that input validation has passed. If a report with the same name already exists, a number is appended so that it is preserved.

## 3. How the original Test set and models are kept

`reference_test_maps.json` holds the ID, data group, split and array SHA-256 of the 1,220 Test maps of the paper. **The map `.npy` files themselves are not included.**

- If the original manifest is available, only the Test rows are taken and compared with the set of 1,220 IDs and hashes of the paper.
- If the original manifest is not available, the embedded exact `map_id` values are used to check the `test` path above the original root or the `test` path inside the root.
- The arrays that are used are verified to be 50×50 with priorities 0–5 and to have the canonical-array SHA-256. The hash of the `.npy` file and the hash of the array are distinguished.
- Only **two verified kinds of source manifest, the original server version and the public version**, are accepted, and the registered SHA-256 checks of each code file, template and runtime file and of the six final checkpoints are kept.

The original and the public version of `test8_original.py` differ in five path strings. The two packages, for which `evaluate_map`, `initial_condition`, `policy_action` and the A* implementation used in the actual computation were confirmed to be identical, are each supported. There is no fallback that registers an unknown package automatically or skips the hash check.

## 4. CPU and parallel-run conditions

`--workers 3 --threads 4` means **up to three model processes with four computation threads per process**. Three non-overlapping CPU groups of four are assigned automatically from the available physical cores, so CPU numbers need not be given by hand.

With the default six models, Strict and then Relaxed of each seed use the same group. The CPU groups and the model assignment are recorded in `run_config.json` and in the metadata. If `--cpu-ids` is given, it is used in a parallel run as the candidate CPU set from which the groups are divided.

The thread environment variables are set before NumPy and BLAS are loaded, and PyTorch is set to 4 intra-op threads and 1 inter-op thread. `3 × 4 = 12` is the number of assigned cores and does not mean that all 12 cores are always busy. No GPU is used.

CPU affinity is not an exclusive reservation. Avoid contention with other CPU-intensive jobs and manage the parallel work with this one launcher. **The measured time of a route is not divided by 3.** In the paper, the maximum of three concurrent processes is reported together with the number of threads per process.

If one worker terminates abnormally, the other models continue. If any worker terminates abnormally, the final state is `failed`. A Raw route that does not complete is a normal evaluation outcome and is distinguished from a worker error. The final aggregation is done after all workers have finished.

## 5. Resuming after an interruption, and logs

Add only `--resume` to the same command with the same output folder.

```bash
python -u benchmark_cpu.py --suite-root .. \
  --repeats 3 --workers 3 --threads 4 --out timing_full_v3 --resume
```

Completed repetitions are kept and only the remaining ones are run. The input layout, models, maps, workers, threads, CPU groups, code and software conditions must be the same. **V1 and V2 results are resumed with the original code of that version**; V3 uses a new output folder. The output of `--check-only` is not used to resume a measurement.

To keep the run alive after the SSH session ends, it can optionally be started as follows.

```bash
nohup python -u benchmark_cpu.py --suite-root .. \
  --repeats 3 --workers 3 --threads 4 --out timing_full_v3 \
  > timing_full_v3_console.log 2>&1 &
```

The parent log records the start and end of each model, and individual logs such as `timing_full_v3/logs/strict_seed8.log` record the progress per map. `nohup` only keeps the run alive when the connection closes; it does not isolate the environment or the CPU resources.

## 6. What the measured times cover

Times are wall-clock times in seconds. The measurement and aggregation definitions of V2 are kept.

| Column | Meaning |
|---|---|
| `raw_wall_sec` | The original Raw rollout, including mask/BFS, policy decision, environment transition, diagnostics and trace construction |
| `refine_validate_wall_sec` | Refinement, including the Raw replay, the connection search, the Refined replay and the verification of the preservation conditions |
| `total_plan_wall_sec` | Raw plus refinement and verification time of a successful route |
| `attempt_wall_sec` | Total planning time on success; on a Raw failure, the Raw time up to the failure |
| `policy_action_only_wall_sec` | Cumulative time of the policy decisions only; distinct from the total planning time |

Model loading, map reading and hash checks, the choice of the initial condition, warm-up, result saving and KMZ generation are excluded. One warm-up per worker is the default, and if its Raw route fails, the refinement of that warm-up is skipped as well. The actual number of warm-ups is recorded in the metadata.

On a Raw failure, A* is not run and the refinement time and the total time of a completed plan are left as `null` or blank. A failure does not enter a mean as 0 s. The result is an **offline planning time that includes diagnostics and verification**; it does not guarantee a real-time deadline or a theoretical worst-case execution time.

## 7. Checking the results and re-aggregating

| File | Use |
|---|---|
| `SUMMARY.txt`, `status.json` | Whether the whole run is complete, and the summary and run state per model |
| `paper_table.csv`, `summary.csv` | Aggregates over successful and common-success maps and over all attempts and failures |
| `per_map.csv`, `per_trial.csv` | Per-map summary of the repetitions, and the individual measurements |
| `run_config.json`, `hardware.json`, `models/*_metadata.json` | Input paths and hashes, CPU groups and model assignment, version and warm-up information |
| `trials/*.jsonl`, `logs/*.log` | Records for resuming, and progress logs |

First the **median** of the three repetitions is taken for each model and map, and then the mean, SD, P95 and maximum of the per-map medians are aggregated. P95 uses linear interpolation, and the SD is the variation between maps. `max_single_trial` is the maximum over individual repetitions and is recorded separately from the maximum of the per-map medians.

`successful` refers to the maps on which the model in question succeeded, and `common_success` to the maps on which all selected models succeeded. In the default run this is the common set of the six models. For comparisons between models, check the common denominator as well and keep Synthetic and OSM apart. Only maps for which all required repetitions are finished enter the summary, and `PARTIAL` is not reported as a completed result.

After all workers have finished, the stored results alone can be aggregated again.

```bash
python benchmark_cpu.py --summarize-only timing_full_v3
```

## 8. Environment versions and validation record

Linux and Python 3.10 or later are required. The main versions of the original environment are NumPy 2.2.6, PyTorch 2.7.1, Gymnasium 1.1.1, stable-baselines3 2.7.0 and sb3-contrib 2.7.0. Use the existing working training environment first, and do not reinstall everything for this measurement.

By default the installed versions of the five packages above are checked for agreement. If it has been decided to measure in a different environment, state `--allow-version-difference` in the existing command and use a new output folder. Differences in version suffixes are recorded as well, and the source and model hash checks and the structure checks are kept. Results from a different software environment are not described as obtained under the same conditions as the original environment.

The actual scope and limits of the package validation are recorded in `VALIDATION.txt`. The reference public commit is [`8e19d8822983245b811b83e88c99fd2be548a044`](https://github.com/ohrgon/drones-priority-cpp/tree/8e19d8822983245b811b83e88c99fd2be548a044). The existing [worker launcher](https://github.com/ohrgon/drones-priority-cpp/blob/8e19d8822983245b811b83e88c99fd2be548a044/src/main_seeds_8_77/ch5_vendor/test8_original.py#L1072), [Raw rollout](https://github.com/ohrgon/drones-priority-cpp/blob/8e19d8822983245b811b83e88c99fd2be548a044/src/main_seeds_8_77/ch5_vendor/test8_original.py#L620) and [connection refinement](https://github.com/ohrgon/drones-priority-cpp/blob/8e19d8822983245b811b83e88c99fd2be548a044/src/main_seeds_8_77/ch5_common.py#L195) can be checked there.
