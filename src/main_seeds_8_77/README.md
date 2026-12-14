# Additional training seeds for the main Strict and Relaxed methods: 8 and 77

> English translation of [`README_KO.md`](README_KO.md), added in version 1.2.0 of the repository. The Korean file is the run note that accompanied this package and is the one listed in `PACKAGE_SHA256.json`. The note was written when the package was prepared for execution on the original server, so its instructions and its statements about what had or had not been run describe that time. The top-level `README.md` describes the role of the package in the article and the result folders.

The additional training seeds are fixed to **8 and 77**. The same two numbers are used for both Strict and Relaxed. The existing seed-42 results are kept, and the new training consists of the following four runs.

| Method | Actual detour budget | Additional training seeds | Cumulative training per seed |
|---|---:|---|---:|
| Strict | B=0 | 8, 77 | 40M |
| Relaxed | B=6 | 8, 77 | 40M |

Once training and evaluation of the two new seeds are finished, **the three seeds 42, 8 and 77** can be compared for each method. This bundle does not retrain the existing seed 42. The training weights of the two methods are each initialized anew, and model files of the same seed are not copied between the methods.

## 1. Running

Unpack the archive, activate the Python environment used for the existing experiments of the paper, and run from the **original data project folder**. `main_seeds_8_77` below is the unpacked program folder.

Check before training:

```bash
python /path/to/unpacked/main_seeds_8_77/run_seed8_77.py --root . --gpus 0 --phase check
```

Training of the four models and the final Raw and Refined evaluation:

```bash
python /path/to/unpacked/main_seeds_8_77/run_seed8_77.py --root . --gpus 0 --phase all
```

With the single GPU 0, the runs are executed in the order **Strict 8 → Relaxed 8 → Strict 77 → Relaxed 77**. To use two GPUs, give the same numbers to both commands, for example `--gpus 0 1`. Only one job is assigned to a GPU. The numbers are physical GPU indices.

The default output folder is `<original project>/main_seeds_8_77`. To use a different location, add `--out /path/to/results` from the first run. When resuming, use the same command, output folder and GPU assignment.

### If the data files are not found automatically

Under `--root`, the existing COST11 Relaxed or Strict experiment folder, `protocols_5m_seed42`, and the `manifest.csv` directly under the project are checked in turn. A file is selected only if the hash of its content matches the original split. If the manifest is elsewhere, give the full manifest as follows.

```bash
python /path/to/unpacked/main_seeds_8_77/run_seed8_77.py --root . --manifest /path/to/existing_experiment/manifest.csv --gpus 0 --phase all
```

This manifest must contain all of **Train 900 + Validation 180 + Synthetic Test 720 + OSM Test 500 = 2,300 maps**. Training is not run with the 1,400-map evaluation manifest alone. Maps, splits and manifests are not newly generated or changed with the seed. The existing `.npy` arrays are read from the absolute paths recorded in the original manifest.

## 2. Training conditions

The FULL reward, κ=11, β=0.5, the existing CNN3 architecture and observation, the PPO settings and the movement, mask and budget rules are kept. The program includes the original trainer, core, CNN, logging and resume modules whose hashes match the records of the actual Strict and Relaxed runs. The model weights of the existing seed 42 are not included.

| Item | Setting |
|---|---|
| Algorithm | the existing MaskablePPO |
| Number of parallel environments | 8 |
| Rollout length | 1,024 steps per environment |
| batch / epoch | 2,048 / 4 |
| γ / GAE λ | 1.0 / 0.95 |
| clip / entropy coefficient | 0.2 / 0.0005 |
| value coefficient / gradient norm | 0.5 / 0.5 |
| target KL | 0.02 |
| Network | the original CNN3, 261-dimensional combined input |
| Base seed of the map order | 20260506 |
| Training seeds | 8 and 77 for both methods |
| Evaluation seed / initial-condition seed | the existing 42 / 20260907 |

The training seed applies to the PyTorch, NumPy and Python random numbers, to policy initialization and action sampling, and to the training map order and initial conditions. The base value 20260506 for the map order is kept, but the actual sampler seed of each rank is **20260506 + 1009 × training seed + rank**. The training map order therefore differs between seeds, and the two methods with the same seed use the same map order for the n-th episode of the same rank. Because episode lengths differ, this does not mean that the same map is processed at the same global timestep.

As in the existing implementation, Strict keeps the actual detour budget and the budget observation at 0. `detour_budget_max=6` in the shared environment settings is a value that preserves the existing observation space; it does not allow Strict six detours.

## 3. The same stage boundaries as the existing models

The new seeds are also trained **from scratch to 5M → to 20M with the same seed → to 40M with the same seed**. All numbers are cumulative targets. This is not a configuration that trains one model for 65M.

| Stage | Start | Cumulative target | Actual final step at the rollout boundary |
|---|---|---:|---:|
| 1 | new weights and new optimizer | 5,000,000 | 5,005,312 |
| 2 | policy and Adam state of stage 1 of the same seed | 20,000,000 | 20,004,864 |
| 3 | policy and Adam state of stage 2 of the same seed | 40,000,000 | 40,001,536 |

The first stage uses the original learning-rate formula unchanged.

**LR(t) = max(5×10⁻⁵, 2.5×10⁻⁴ × (1 − t/5,000,000)).**

The lower bound is therefore reached from about 4M. The two continuation stages after 5M are **fixed at 5×10⁻⁵**. The decay is not applied again over the whole 40M for the new seeds only.

At the 5M and 20M boundaries, the existing continuation code carries over the policy and Adam state and the progress of the map sampler, and starts the episodes in progress and the global random state anew with the same seed for the new stage. The map logs of the previous stages of each rank are concatenated to reconstruct the next position of the sampler. The unfinished episodes discarded at these stage boundaries are not additionally counted as completions or failures.

An ordinary interruption during a run is different from the stage transition above. The original full-state restore function restores the policy, optimizer, environments, episodes in progress, sampler and random state of the stage together. A completed stage is skipped after its checkpoint hash has been checked.

Following the original schedule, model checkpoints are saved every 200k steps during the first 5M and every 1M steps afterwards. A separate full restore state is also saved at PPO update boundaries about every 50k steps, and the two most recent generations are kept. **In this bundle, Validation and Test are run on the final 40M model of each seed.** No model is selected from intermediate checkpoints.

## 4. Evaluation and results

With `--phase all`, once the 40M training of a model is finished, the 180 Validation maps and the 1,220 Test maps are evaluated in a separate CPU process. The Test set consists of **720 Synthetic and 500 OSM maps**, and Validation is not added to it.

In the evaluation, the existing evaluation seed 42 and initial-condition seed 20260907 are kept, independently of the training seed. The start cell and heading of each map are reproduced with the original initial-condition function, and the deterministic argmax among the admissible actions is chosen. The Raw metrics use the final info values of the original environment. The existing common connection-refinement function is applied to the stored Raw trace, and the movement rules, first-visit order, arrival headings, time and number of moves are verified by replay.

The following results are created in each of the folders `strict_seed8`, `relaxed_seed8`, `strict_seed77` and `relaxed_seed77`.

- `training_result.json`: path and hash of the final model, actual step, and training history by stage.
- `stages/stage05M`, `stage20M`, `stage40M`: model, training log and full restore state of each stage.
- `evaluation/validation/`, `evaluation/test/`: Raw and Refined results by split.
- `raw_per_map.csv`, `refined_per_map.csv`, `refinement_audit_per_map.csv` and `summary.json` in each evaluation folder.
- Per-map route traces, segment refinement records and cache hashes.

If the evaluation is interrupted, the results of completed maps are verified and reused. If the Raw route has been stored, connection refinement continues from that trace. Use `--phase train` to run the training only first, and `--phase evaluate` to evaluate the finished models later.

The overall progress is gathered in `experiment_status.json` in the output folder. The following command summarizes the already stored state again.

```bash
python /path/to/unpacked/main_seeds_8_77/run_seed8_77.py --root . --phase report
```

The present program produces the results of the new seeds 8 and 77. When the paper reports **means and standard deviations with n=3**, the existing seed-42 results must be combined with them. If the failed maps differ between seeds, state the map set used for the time and weighted-latency comparison, and also check the common-success set with the same map IDs and initial conditions. The program does not generate results for a seed that does not yet exist, and does not indicate that the three-seed statistics have already been computed.

## 5. Environment and scope of the checks

The original run environment was Python 3.10.18, NumPy 2.2.6, PyTorch 2.7.1, Gymnasium 1.1.1, stable-baselines3 2.7.0, sb3-contrib 2.7.0 and CUDA runtime 12.6. Use of the original Python environment is assumed, and the program does not install or upgrade packages automatically. Before training, the versions of the original core packages, CUDA and the hashes of the original data are checked.

While this delivery was prepared, the following were checked: the hashes of the 18 original runtime files and of the settings, the program syntax, the actual original continuation patch, and the concatenation and reconstruction of the sampler logs for seeds 8 and 77. The detailed results are recorded in `verification/verification_report.json`.

**This working environment has neither the original Train900 arrays nor a GPU training environment with PyTorch/SB3, so the 40M training and the actual evaluation of the new models have not been run yet.** Running the commands above on the existing experiment server starts the new training. The state in which the code and the description have been produced is not to be used as a completed experimental result.

## Included files

`run_seed8_77.py` handles the launching, freezing and assignment of the four jobs, `seed_training.py` connects the original trainer and the stage-wise resumption, and `seed_evaluation.py` connects the final Raw and Refined evaluation. `runtime/` holds the existing original Strict and Relaxed modules, `templates/` the verified original settings and environment records, and `vendor/` and `ch5_vendor/` the continuation, evaluation and connection-refinement functions that are reused. This folder layout must be kept for the actual training.
