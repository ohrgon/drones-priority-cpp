# COST11 B=1, 2, 4 / β=0.5 / 40M: corrected version based on the original server files

> English translation of [`README_KO.md`](README_KO.md), added in version 1.2.0 of the repository. The Korean file is the run note that accompanied this package and is the one listed in `PACKAGE_SHA256.json`. The note was written when the package was prepared for execution on the original server, so its instructions and its statements about what had or had not been checked or run describe that time. The top-level `README.md` describes the role of the package in the article and the result folders.

## Running

The existing `dqn_env` environment is used. No packages are installed or upgraded on the server.
Place the ZIP in the existing `uav_chapter4_suite_v2` folder.

```bash
cd <ORIGINAL_WORKSPACE>/uav_chapter4_suite_v2
unzip -o COST11_B124_BETA05_40M_CP5M_VAL1M_FIX_NATIVE.zip
python budget_b1_b2_b4_40m/run_cost11_B124_beta05_40M.py \
  --root . --gpus 1 2 3 --phase all
```

The run path this time is `FIX_NATIVE/`. The launchers of the earlier `NATIVE/`, `FIX_BGUARD/` and `FIX_BGUARD2/` are not used.

New default output folder:

```text
chapter4_COST11_B124_beta05_40M_CP5M_VAL1M_nativefix_seed42/
```

The output of the earlier failed preflight check and the identity of the new code are not mixed. Do not give the earlier output as `--out`.
The existing originals, source_snapshot, the BCD/WLG/Strict results and the folders of failed runs need not be deleted.
After a run has been started with this corrected version, interruption and resumption use the same command and the same output.

## Cause corrected this time

SHA256 of the Relaxed COST11 adapter of the server originals collected by the user:

```text
807817035c9d5c3da4c36caf2b56a52128f68f7eb50b2787873ac0215a4960b0
```

Unlike the underlying bounded core, which supports several values of B, this adapter had B=6 fixed in its upper-level audit code.
FIX_BGUARD2 changed only the right-hand side of the first configuration check and therefore failed at the subsequent initial-budget check.
Changing only the follow-up check in `reset` is not sufficient either, because the same constant remains in `step`.

| Place where the original fixes B | Handling this time |
|---|---|
| configuration value `detour_budget_max == 6` | must equal the B assigned to the worker |
| `observed_budget(obs, 6) == 6` in reset | converted with the assigned B and compared with B |
| `observed_budget(pre_obs, 6)` before step | converted with the assigned B |
| `expected_budget = 6 if dn ...` after a visit to a new cell | checked that the budget is restored to the assigned B |
| the two `observed_budget(..., 6)` in the budget check after step and in the log | both converted with the assigned B |
| budget-state frequency array `np.zeros(7)` | from 0 to B, length B+1 |
| conversion of the observed budget when B=0 | first checked that the original scalar is exactly 0 |

The seven budget-related expressions and the B=0 observation check are handled together. The number 6 is not replaced globally.
The six map observation channels, the CNN, movement and heading, the reward formula and the definitions of success and failure are not changed.
The original underlying `core_ch4_bounded_b6.py` remains responsible for the actual mask, budget consumption and restoration on a new visit.
Checks are not switched off, and B is not disguised as 6. If the requested B and the actual state differ, the run fails immediately.

The original snapshot files themselves are not edited. After the exact AST locations have been checked in the authenticated source,
only the code of `C3NoClockMixin.reset`, `step` and `observed_budget` is replaced in the memory of the worker concerned.
The `super()` closure and the function objects of the existing class are preserved. The audit of the change is stored in
`audit/core_guard_relaxed_B*.json`. The original version and the legacy log prefix are kept,
and the new plan version and the patch audit distinguish the history of the B change.

## Experimental settings that are kept

- B=1, 2, 4, β=0.5, seed=42; B>0 is Bounded-Detour Relaxed Progress.
- The reference for comparison is the existing Strict B=0 β=0.5 40M. There is no warm start from the Strict weights.
- All three B start from new initial weights, and the digest of the initial parameters for the same seed/network is checked.
- COST11 FULL, external execution limit H=ceil(5N), γ=1, GAE λ=0.95.
- CNN3 no-clock, map6ch + heading + budget, 261-dimensional combined feature.
- PPO: 8 environments, n_steps=1024, batch_size=2048, n_epochs=4,
  clip_range=0.2, target_kl=0.02, ent_coef=0.0005, vf_coef=0.5, max_grad_norm=0.5.
- In line with the existing training history, 0→5M: LR=max(5e-5,2.5e-4×progress over the 5M interval),
  5→20M and 20→40M: LR fixed at 5e-5.
- At the continuation boundaries the policy, Adam state and cumulative sampler position of the same B are carried over.
  An ordinary interruption/resumption uses the original full-state recovery.
- GPU 1=B1, GPU 2=B2, GPU 3=B4.

## Saving and evaluation

| Item | Setting |
|---|---|
| Permanent checkpoints for comparison | 5, 10, 15, 20, 25, 30, 35, 40M |
| Validation | every 1M, 180 Synthetic maps |
| Temporary models for validation at non-5M steps | deleted after successful validation; the values and the per-map cache are kept |
| Full recovery state | at the completed update past each 50k and just before validation; the two most recent generations per interval are kept |
| Train | 900 Synthetic maps |
| Test | fixed 40M: 720 Synthetic / 500 OSM maps, kept separate |
| Route refinement | none (Stage 1 Raw) |

One update is 8192 interactions, so a checkpoint is saved at the first completed update after the nominal checkpoint.

| Nominal M | Actual step |
|---:|---:|
| 5 | 5,005,312 |
| 10 | 10,002,432 |
| 15 | 15,007,744 |
| 20 | 20,004,864 |
| 25 | 25,001,984 |
| 30 | 30,007,296 |
| 35 | 35,004,416 |
| 40 | 40,001,536 |

The last model of each interval and the model.zip for recovery are kept separately from the comparison checkpoints.
The baseline comparison checks the map SHA and the pair ID of the initial position and heading.
No checkpoint is selected automatically with the Test set. Because the existing Test set was looked at during development, it is not described as a blind Test.

## What was checked and what was not

### Integration checks run with the actual server originals: 16 PASS

The detailed record is in `NATIVE_INTEGRATION_TEST_RESULT.json` and `TEST_LOGS/native_integration.txt`.
The uploaded actual native core and its submodules were used, not fake classes for a minimal reproduction.

- Hashes of 18 original files checked, nine each for Strict and Relaxed.
- Reproduced `B must remain 6` of the original before the correction and the subsequent error of the earlier guard-only correction.
- The production `trace_preflight` passed for Strict B=0 and Relaxed B=0/1/2/4.
- Strict and Relaxed B=0: observations, actions, routes, rewards and termination agree on 20 diagnostic maps.
- Original B=6 and corrected B=6: observations, info, routes and rewards agree on 20 diagnostic maps.
- For B=0/1/2/4, 80 diagnostic rollouts and 6,302 step/completion-check calls were verified.
- Checked budget exhaustion, the forced switch to Strict, restoration of B at the first visit to a new active cell, and the b/B observation.
- Handling of success, success exactly at the execution limit, truncation at the time limit, and single-cell completion.
- The original episode CSV logger stores success, failure and single-cell cases, and the fixed header is preserved.
- Patch matching for new and continued runs on the actual native trainer, and Python compile.
- After the actual core state is restored, the same actions give the same routes, rewards and observations.

The diagnostic maps are data generated for code checks and are not training/Validation/Test performance results.
These run checks were performed in a Python 3.13.5 / NumPy 2.3.5 CPU environment.
This is not the same run environment as the server's Python 3.10 / NumPy 2.2.6 and existing CUDA/PPO environment.
GPU training, PPO optimizer updates and runs on the actual full data of 900/180/1220 maps were not performed here.
The existing package-version check and the actual GPU preflight check of the server launcher are kept.

### Tests of the existing launcher: 8 PASS

The existing tests also passed: separation of the 5M checkpoints and the 1M Validation, the list of actual steps at 5M intervals, change of B only,
baseline integrity, the condition for deleting temporary checkpoints, retention of permanent checkpoints,
baseline comparison and re-aggregation of the report.

In total 24 tests passed; this does not mean that CUDA/40M training has been completed.

## Separate checks / run scopes

```bash
# integration check only, with the included actual native originals: no GPU, training or experiment data needed
python budget_b1_b2_b4_40m/selftest_native_B124.py

# check only the server snapshot/manifest/software/GPU and the budget behaviour
python budget_b1_b2_b4_40m/run_cost11_B124_beta05_40M.py \
  --root . --gpus 1 2 3 --phase check

# training + 1M Validation only; no Test
python budget_b1_b2_b4_40m/run_cost11_B124_beta05_40M.py \
  --root . --gpus 1 2 3 --phase train

# Test only, for the finished 40M models
python budget_b1_b2_b4_40m/run_cost11_B124_beta05_40M.py \
  --root . --phase test

# re-aggregate only the interim/final report and the delivery ZIP
python budget_b1_b2_b4_40m/run_cost11_B124_beta05_40M.py \
  --root . --phase report
```

`all` runs check → train/validation → fixed40M test → report in this order.
Log:

```bash
tail -f chapter4_COST11_B124_beta05_40M_CP5M_VAL1M_nativefix_seed42/logs/B1_train.log
```

For B2/B4, change only the B in the log file name.
Final material to deliver:

```text
chapter4_COST11_B124_beta05_40M_CP5M_VAL1M_nativefix_seed42/report/UPLOAD_B124_beta05_40M_results.zip
```

`tests/native_snapshot/` is the fixture of the reproduction tests, taken from the originals uploaded this time.
The actual training still copies the authenticated snapshot of the server into a separate output and uses it.
It is not replaced by an arbitrary other environment implementation or by a trainer with a similar name.
