"""Minimal global configuration used by the packaged NCO modules.

The full project parses command-line arguments in params.py.  For deployment,
the inference service sets only the small set of attributes required by the
environment and model modules.  The device can be controlled with the
``NCO_DEVICE`` environment variable before importing this package.
"""

import os
from types import SimpleNamespace


def _default_device() -> str:
    value = os.getenv("NCO_DEVICE", "cuda").strip().lower()
    return value


configs = SimpleNamespace(
    device=_default_device(),
    device_id=os.getenv("NCO_DEVICE_ID", "0"),
    data_source=os.getenv("NCO_DATA_SOURCE", "BenchData"),
    low=1,
    high=99,
    n_j=10,
    n_m=5,
    data_size=100,
    data_type="test",
    data_suffix="mix",
    op_per_job=0,
    op_per_mch_min=1,
    op_per_mch_max=5,
    seed_datagen=200,
    seed_train_vali_datagen=100,
    stages_machines=[3, 3, 3, 3],
    deadline_alpha=1.0,
)
