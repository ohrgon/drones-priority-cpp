"""Load byte-original Relaxed B6 simulator and COST11 wrapper without training.

All runtime files are explicit package inputs. No server training directory is
searched or imported. Short import aliases are restored after construction so a
Strict simulator already loaded by the containing runner remains untouched.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import importlib.util
import math
from pathlib import Path
import sys
from types import ModuleType
import numpy as np

from relaxed_rules import MOVES, choose

DEFAULT_ROOT = Path(__file__).resolve().parent
NATIVE_HASHES = {
    "coverage_core.py": "866d939c45fc51e6b9471582418017c5fe6f23b144aec76f9bfd4f331fde1c9d",
    "core_ch4.py": "4874b3553e87f592e1c7e25c2e35ec78a216d4a7830a5f57029f725c5ef0d3ca",
    "core_ch4_bounded_b6.py": "da866974297f7187063a267ce3b6332072d38e68700a4e9d44c7e4ed51ec912d",
    "c3nt_cost_sweep_generated_core.py": "807817035c9d5c3da4c36caf2b56a52128f68f7eb50b2787873ac0215a4960b0",
}
REFERENCE_HASH = "9df5d48ab150c77df8b05074374bcfbe9dee49def83648235b94d41cd9576ab6"
PHYSICS = dict(grid_size=50, step_budget_factor=5.0, cell_size_m=16.0,
               v_straight=11.462, v_turn=5.670, history_alpha=.96,
               initialization="priority_mass")
FIXED_CONFIG = dict(mask_mode="relaxed", detour_budget_max=6, paper_mode="none",
                    tradeoff_beta=.5, coverage_reward_scale=0.0,
                    objective_cost_scale=0.0, success_terminal_reward=0.0,
                    failure_terminal_penalty=0.0)


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def _load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    require(spec is not None and spec.loader is not None, "Cannot load frozen source: " + str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@dataclass(frozen=True)
class RelaxedRuntime:
    modules: dict
    reference: ModuleType
    factory: object
    source_hashes: dict

    def make_core(self, **overrides):
        """The production plan uses defaults; grid_size may shrink in fixtures.

        B, mask, H=ceil(5N), beta and zero legacy coefficients remain fixed.
        Native reward replacement and completion/truncation flags are retained.
        """
        for key, value in FIXED_CONFIG.items():
            require(key not in overrides or overrides[key] == value, "Frozen Relaxed setting changed: " + key)
        require("step_budget_factor" not in overrides or overrides["step_budget_factor"] == 5.0,
                "Relaxed rule evaluation retains H=ceil(5N)")
        for key, value in PHYSICS.items():
            if key != "grid_size":
                require(key not in overrides or overrides[key] == value,
                        "Frozen Relaxed physics changed: " + key)
        cfg = self.modules["core_ch4_bounded_b6"].ExperimentEnvConfig(
            **{**PHYSICS, **FIXED_CONFIG, **overrides})
        return self.factory(cfg)

    def priority_action(self, core, mask):
        return self.reference.priority_action(core, mask)

    def choose(self, core, mask, policy):
        return choose(core, mask, policy, reference_priority_action=self.reference.priority_action)


def load_runtime(runtime_dir=None, reference_path=None):
    """Construct an isolated, NumPy-only copy of the original runtime."""
    runtime_dir = Path(runtime_dir or DEFAULT_ROOT / "runtime").resolve()
    reference_path = Path(reference_path or DEFAULT_ROOT / "reference/test8_original.py").resolve()
    hashes = {}
    for name, expected in NATIVE_HASHES.items():
        path = runtime_dir / name
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        require(actual == expected, "Frozen Relaxed source mismatch: " + str(path))
        hashes[name] = actual
    reference_hash = hashlib.sha256(reference_path.read_bytes()).hexdigest()
    require(reference_hash == REFERENCE_HASH, "Original Priority-Greedy source mismatch")
    hashes["test8_original.py"] = reference_hash
    # Paths distinguish fixture/package instances; hashes above still freeze bytes.
    identity = hashlib.sha256((str(runtime_dir) + str(reference_path)).encode()).hexdigest()[:16]
    namespace = "_drones_relaxed_rules_" + identity
    package = ModuleType(namespace)
    package.__path__ = [str(runtime_dir)]
    sys.modules[namespace] = package
    old_aliases = {name: sys.modules.get(name) for name in ("coverage_core", "core_ch4")}
    modules = {}
    try:
        for filename in NATIVE_HASHES:
            name = filename[:-3]
            modules[name] = _load_file(namespace + "." + name, runtime_dir / filename)
            if name in old_aliases:
                sys.modules[name] = modules[name]
    finally:
        for name, old in old_aliases.items():
            if old is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = old
    reference = _load_file(namespace + ".test8_original", reference_path)
    require(tuple(modules["coverage_core"].MOVES) == MOVES, "Action order changed")
    native = modules["c3nt_cost_sweep_generated_core"]
    require(native.COST_MULTIPLIER == 11.0 and native.NORMALIZATION_STEP_FACTOR == 5.0,
            "Native COST11 normalization changed")
    factory = native.wrap_factory(modules["core_ch4_bounded_b6"].make_core)
    return RelaxedRuntime(modules, reference, factory, hashes)


def inspect_b6_state(core):
    """Audit the native pre-action state; never choose or replace its mask."""
    require(core.config.mask_mode == "relaxed" and core.config.detour_budget_max == 6,
            "Expected the original Relaxed B6 environment")
    require(not core._done and not core.complete_at_reset, "A pre-action audit requires a nonterminal core")
    require(core.max_steps == math.ceil(5 * core.target_cells_count), "Action cap differs from H5")
    mask, phase = core.mask_details()
    strict, strict_phase = core.strict_mask_details_no_cache()
    boundary = core.feasible_mask()
    budget = int(core.detour_budget)
    require(0 <= budget <= 6, "Native detour budget outside 0..6")
    require(np.array_equal(mask, boundary if budget > 0 else strict), "Native B6 mask/budget mismatch")
    require(np.asarray(mask).shape == (4,) and np.asarray(mask).any(), "Invalid native B6 mask")
    require(np.array_equal(core.covered_map, core.active_mask & core.visited_map), "Target visitation state inconsistent")
    require(core.steps < core.max_steps, "Nonterminal core already reached H")
    return dict(mask=np.asarray(mask, bool).copy(), strict_mask=np.asarray(strict, bool).copy(),
                boundary_mask=np.asarray(boundary, bool).copy(), phase=phase,
                strict_phase=strict_phase, budget=budget, position=tuple(core.drone_pos),
                heading=int(core.heading), steps=int(core.steps), elapsed=float(core.elapsed_time_sec))


def audited_step(core, action):
    """Execute exactly one original native step and audit budget/path semantics.

    Returns the original five native values plus the pre-action audit. It never
    normalizes, repairs, retries, or overrides the selected movement.
    """
    before = inspect_b6_state(core)
    require(isinstance(action, (int, np.integer)) and not isinstance(action, bool)
            and int(action) in range(4), "Action must be U/R/D/L = 0/1/2/3")
    action = int(action)
    require(bool(before["mask"][action]), "Selected action is outside the native mask")
    dr, dc = MOVES[action]
    destination = (before["position"][0] + dr, before["position"][1] + dc)
    was_new = bool(core.active_mask[destination] and not core.covered_map[destination])
    first_visit_before = float(core.first_visit_time[destination])
    expected_budget = 6 if was_new else before["budget"] if before["strict_mask"][action] else before["budget"] - 1
    result = core.step(action)
    obs, reward, terminated, truncated, info = result
    require(tuple(core.drone_pos) == destination and core.heading == action, "Native action path changed")
    require(core.steps == before["steps"] + 1 <= core.max_steps, "Native action count/cap changed")
    require(int(core.detour_budget) == expected_budget, "Native B reset/decrement differs")
    dt = core.time_straight_sec if action == before["heading"] else core.time_turn_sec
    require(math.isclose(core.elapsed_time_sec - before["elapsed"], dt, abs_tol=1e-8, rel_tol=1e-9),
            "Native movement time changed")
    require(core.invalid_action_count == 0, "Masked evaluation executed an invalid action")
    if was_new:
        require(math.isclose(core.first_visit_time[destination], core.elapsed_time_sec, abs_tol=1e-8),
                "First target arrival not recorded at native elapsed time")
    elif core.active_mask[destination]:
        require(core.first_visit_time[destination] == first_visit_before, "Revisit changed original first arrival")
    completed = core.covered_cells_count == core.target_cells_count
    capped = core.steps >= core.max_steps and not completed
    require(bool(terminated) == completed and bool(truncated) == capped, "Native completion/truncation flags changed")
    require(bool(core._done) == (completed or capped), "Native stopping state changed")
    return (*result, before)
