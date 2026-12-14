# Continued training of the existing B6, β=0.5, COST11 model from 20M to a total of 40M

> English translation of [`README_KO.md`](README_KO.md), added in version 1.2.0 of the repository. The Korean file is the run note that accompanied this package. `PACKAGE_CONTENTS.json` is the file list of the package on the original server and does not include this translation (see `provenance/RENAME_MAP.md`). The note was written when the package was prepared for execution on the original server, so its instructions and its statements about what had or had not been checked or run describe that time. Chapter numbers such as `Chapter5` are those of a working document of that time, not of the article. The top-level `README.md` describes the role of the package in the article and the result folders.

## What is different

This package is not the new 0→5→20→40M trainer of `COST11_B6_BETA05_40M_SAME_B124_v1`.
It loads the **finished 20,004,864-step policy and Adam optimizer** of the existing `chapter4_COST11_5M_to_20M_seed42/relaxed_b05` and trains to a total of 40M. The existing 0–20M training and evaluation are not repeated.
The actual last optimizer update is at 40,001,536 steps, and there are 2,441 additional optimizer rollout blocks (19,996,672 interactions). This is not code that adds 40M to the existing 20M and trains to 60M.

## Running

Unpack the package below into the `uav_chapter4_suite_v2` folder. Keep the files of the package together.

```bash
cd <ORIGINAL_WORKSPACE>/uav_chapter4_suite_v2
conda activate dqn_env
unzip -n relaxed_b6_resume_20m_to_40m.zip
python -u relaxed_b6_resume_20m_to_40m/run_cost11_B6_resume20M_to40M.py \
  --root . --gpu 0 --phase all
```

If the earlier **B6 trainer that starts from scratch** is running on the same GPU, stop it with Ctrl+C in the terminal from which that process was started, and then run this code. Existing outputs are not deleted. This package does not terminate other processes automatically. The B1/2/4 runs are not modified or terminated.

- `--phase all`: check of the existing 20M → training from 20M to 40M with Validation every 1M → Raw Test720/OSM500 at the fixed 40M → report.
- `--phase train`: check and training/Validation only. No Test.
- `--phase check`: input validation, check of the original B6 behaviour, GPU availability, restoration of the policy/Adam state of the original model and replay of the sampler record. No training update.
- `--phase validate`: processes an interrupted new Validation and the Validation of the remaining permanent checkpoints. Deleted temporary 1M models are not generated anew.
- `--phase test`: Test720/OSM500, only if the fixed 40M of this new output is complete.
- `--phase report`: re-aggregates only the completed evaluations of the existing new output and generates the delivery ZIP. No training/inference.

GPU0 is only the default; it has not been confirmed to be free at present. To use another GPU in a new run, give `--gpu`. For resuming, use the same GPU number and the same output path.

## Inputs

1. **Starting point of the training**

```text
chapter4_COST11_5M_to_20M_seed42/relaxed_b05/
  continuation_protocol.json
  manifest.csv
  runs/ppo_relaxedB6_NRG1_C3NT_COST11_b0.5_g1_l0.95_budgetobs_seed42__continue_to_20000000/
    last_model.zip
    checkpoints.json
    run_spec.json
    training_settings.json
    status.json
    map_order_rank0.csv ... map_order_rank7.csv
```

The existing 20M source is compared with the actual protocol, run_spec and registered checkpoint checksum of the earlier upload. If `last_model.zip` is absent and only the registered `checkpoints/step_20004864.zip` of the same 20M remains, only **that same training point** is used. If a damaged final model is found, the run stops instead of concealing it with another model.

2. **Settings, maps and non-learning baselines of the existing B124 (not weights)**

```text
chapter4_COST11_B124_beta05_40M_CP5M_VAL1M_nativefix_seed42/
  plan.json
  manifest.csv
  _runtime/strict/...
  _runtime/relaxed/...
  reference_validation_baselines.csv
  reference_test_baselines.csv
```

It is checked that the physical environment, reward, network, PPO and map order of the existing 20M and of the B6 settings of B124 agree. The policy weights of B124 are not loaded into B6. The existing checkpoint is checked to contain the full policy and the **Adam moments/counter** and is copied to a separate new output.

If the paths differ, the actual experiment root or run folder can be stated.

```bash
python -u relaxed_b6_resume_20m_to_40m/run_cost11_B6_resume20M_to40M.py \
  --root . --gpu 0 --phase all \
  --source-root /actual/existing20M/relaxed_b05 \
  --b124-root /actual/B124/output_folder
```

If the existing 20M is absent, the run stops with an input error. **There is no automatic substitution by COST5/β0/Strict/5M/new weights.** Only trustworthy checkpoints produced by the user are used as models.

## Fixed conditions and what is carried over

- B=6, β=0.5, COST11 FULL, CNN3/no-clock, 261-dimensional feature, H=ceil(5N), seed42.
- The same as the existing 20M: 8 environments × 1024 rollout, batch2048, epochs4, γ1, GAE λ.95, clip.2, entropy.0005.
- The LR of the additional interval is fixed at the existing lower bound `5e-5`.
- The policy and Adam state are checked by tensor digest before and after restoration.
- The map selection order is carried over by replaying `map_order_rank*.csv` with the original balanced sampler.
- At the **new continuation boundary**, the source episodes in progress are discarded, and the run starts with new episodes and a new global RNG. It is not claimed to be fully identical to an uninterrupted 0–40M run.
- **Resuming after an interruption within the new output** uses the original native full-state recovery (model, optimizer, environments, sampler, RNG, log position).
- Because this is not a new trainer from 0M, it is not recorded as a repetition from the same new initial weights as B124. It is an experiment that keeps the existing training history of B6 while matching the total amount of training, the settings and the new saving/evaluation intervals.

## Saving and evaluation

- New permanent checkpoints: 25M, 30M, 35M, 40M (actual 25,001,984 / 30,007,296 / 35,004,416 / 40,001,536).
- New Validation: every 1M from 21M to 40M, each time on the same Synthetic180, in a separate CPU process.
- Models for Validation at steps that are not multiples of 5M are temporary and are deleted after completion. The native recovery state and the evaluation results are kept.
- The existing 1–20M performance stays in the original result folder as it is. This report does not count the absence of those results as new incomplete items; the number completed is counted over the **20 new evaluation points** only.
- Final Test of `all`: Synthetic720 and OSM500 kept separate. Validation is not mixed in.
- Only Stage1 Raw is generated. Connection refinement is not performed automatically.
- The reference BCD/WLG/Strict40M values are the Raw baselines of the existing B124. They are not an automatic update of the five-method Refined comparison table of Chapter5.

## Output and resuming

```text
chapter4_COST11_B6_beta05_EXISTING20M_to40M_CP5M_VAL1M_seed42/
  plan.json
  source20M/                         # copied original policy+Adam, settings, sampler logs
  audit/existing20M_import.json
  audit/source_model_preflight.json
  B6/continue_existing20M_to40M/
    continuation_audit.json
    runs/ppo_COST11_FULL_B6_beta05_seed42_existing20M_to40M/
      checkpoints/
      last_model.zip
      resume/
      training_updates.csv
  validation/B6/step_.../
  test/B6/step_40001536/
  logs/B6_train.log
  report/
    index.html
    checkpoint_summary.csv
    category_tier_summary.csv
    training_diagnostics.csv
    permanent_checkpoint_inventory.csv
    B1_B2_B4_B6_same_checkpoint_common_success.csv
    status.json
    UPLOAD_B6_EXISTING20M_TO40M_results.zip
```

After an interruption, run the same command as at the start again. source20M is not trained again; the run resumes from the native recovery of the new output. If the existing fresh-B6 output folder is given as `--out`, it is rejected because it is a different experiment.

```bash
tail -f chapter4_COST11_B6_beta05_EXISTING20M_to40M_CP5M_VAL1M_seed42/logs/B6_train.log
```

The delivery ZIP does not contain model weights or the full TensorBoard logs. It contains the code, plan, source identification, check records, summary tables and per-map values. After completion, deliver `report/UPLOAD_B6_EXISTING20M_TO40M_results.zip`.

## Scope of the verification

The five training/environment/evaluation support modules of the original B124 are byte-identical. What was added is the provenance verification of the existing 20M, the new continuation path and spec, the start-hook condition that avoids re-evaluating the starting point 20M, and the new 21–40M report.

`selftest_resume20m.py` checks, in 16 checks, agreement with the actual uploaded settings and runtime, input validation/errors/copying/resumption built with fake checkpoints, the prohibition of stages 0 and 1, the total amount of training, CPU/GPU routing, the actual native NumPy B6 path and the denominators of the report. The existing 16 checks of `selftest_native_B124.py` were also run. In total 32 passed. The fake model bytes serve metadata tests only; they are not a trainable model or an experimental result.

The user's actual 20M checkpoint was not loaded in this environment, and no GPU training was done here. The verification of the actual files on the server and the loading of the policy/Adam state are performed in `check/all/train`. If the software versions differ, the run stops instead of installing or updating automatically.
