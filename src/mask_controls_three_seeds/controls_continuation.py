"""Authenticated MAIN continuation engine with the FOURWAY module names.

The original continuation implementation is loaded unchanged from provenance.
Only the names/hashes of the actual FOURWAY runtime are substituted. Its policy
and Adam restoration, sampler replay, LR guards, update callbacks and full-state
recovery functions are the original functions, operating in their own module.
"""
from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
import sys

ORIGINAL_SOURCE_SHA256 = "3807c31ff4a99550179153a09e01bb2ba1e738a0125ff323d5fee0ff3c926647"
ORIGINAL_SOURCE = Path(__file__).resolve().parent / "provenance" / "original_continuation_reference.py"
RUNTIME_HASHES = {
    "c3nt_cost_sweep_generated_core.py": "807817035c9d5c3da4c36caf2b56a52128f68f7eb50b2787873ac0215a4960b0",
    "c3nt_cost_sweep_generated_logging.py": "a47136ce682789f032c3fe847ba9d98bb94fa6886eedafc5c097ae8305ffcdae",
    "core_ch4.py": "4874b3553e87f592e1c7e25c2e35ec78a216d4a7830a5f57029f725c5ef0d3ca",
    "core_ch4_bounded_b6.py": "da866974297f7187063a267ce3b6332072d38e68700a4e9d44c7e4ed51ec912d",
    "cost11_fourway_core.py": "b15ecbe5a7a1c6973594ece4183e07dac87d3e853b030defdeffbd4c5b5193a8",
    "cost11_fourway_generated_logging.py": "8dbc3172716dd69a2a1943bca3167d9bbc26de4c7be815e4ab4aaad23b047ac6",
    "coverage_core.py": "866d939c45fc51e6b9471582418017c5fe6f23b144aec76f9bfd4f331fde1c9d",
    "full_v2_utils.py": "8a4aa1ea1adeeaac473bc38966eb9983f1826caf5d04b0cd955ffd253bbd903a",
    "nrg1_c3nt_cost5_features.py": "57c8aca1afd9b530f01687e5ba4c34602be7f04d34e759468a3dbf9eba57598b",
    "resume_ch4.py": "c9fa408f610d50cfe1e6486cd4b503e1e5df7e0d931ed3696deac3b04ffec0c3",
    "trainers_ch4_c3nt_cost_sweep.py": "0049fb0f18f07cd80f2ec96a6ad16510843d01dcd1703ec7250435c80908585e",
    "trainers_ch4_cost11_fourway.py": "eabcdb71383fec7eb590f06117e9f607fff1832b24f202512ac9d73a80215293",
}
TRAINER = "trainers_ch4_cost11_fourway"
CORE = "cost11_fourway_core"
FEATURES = "nrg1_c3nt_cost5_features"
LOGGER = "cost11_fourway_generated_logging"
TRAINER_SHA256 = RUNTIME_HASHES[TRAINER + ".py"]
CORE_VERSIONS = dict.fromkeys(("none", "boundary"), "full_cost11_cnn3_fourway_externalH5_v1_20260928")
RUNTIME_FILES = list(RUNTIME_HASHES)

if not ORIGINAL_SOURCE.is_file() or ORIGINAL_SOURCE.is_symlink():
    raise RuntimeError("The unchanged MAIN continuation source is missing: " + str(ORIGINAL_SOURCE))
if hashlib.sha256(ORIGINAL_SOURCE.read_bytes()).hexdigest() != ORIGINAL_SOURCE_SHA256:
    raise RuntimeError("The authenticated MAIN continuation implementation changed.")

_MODULE_NAME = "_controls_same_schedule_original_continuation"
if _MODULE_NAME in sys.modules:
    _native = sys.modules[_MODULE_NAME]
    if Path(_native.__file__).resolve() != ORIGINAL_SOURCE.resolve():
        raise RuntimeError("Continuation module escaped this frozen package.")
else:
    _module_spec = importlib.util.spec_from_file_location(_MODULE_NAME, ORIGINAL_SOURCE)
    if _module_spec is None or _module_spec.loader is None:
        raise RuntimeError("Cannot import the authenticated MAIN continuation engine.")
    _native = importlib.util.module_from_spec(_module_spec)
    sys.modules[_MODULE_NAME] = _native
    _module_spec.loader.exec_module(_native)

# Function globals remain in this private module. The original trainer patch and
# checkpoint/sampler recovery implementation are not rewritten or replaced.
for _name in ("TRAINER", "CORE", "FEATURES", "LOGGER", "TRAINER_SHA256", "CORE_VERSIONS", "RUNTIME_FILES"):
    setattr(_native, _name, globals()[_name])


def __getattr__(name):
    """Expose sha/read_json/write_json/lock and the original engine helpers."""
    return getattr(_native, name)
