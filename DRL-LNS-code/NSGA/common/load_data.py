"""NumPy-only FJSP data parser used by the standalone NSGA package."""
from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np


def nums_detec(lines: Sequence[str]) -> Tuple[int, int, int]:
    """Return job count, machine count, and total operation count."""
    first = lines[0].strip().split()
    num_jobs = int(first[0])
    num_mas = int(first[1])
    num_opes = 0
    for line in lines[1:]:
        parts = line.strip().split()
        if parts:
            num_opes += int(parts[0])
    return num_jobs, num_mas, num_opes


def _parse_options(
    line: str,
    num_ope_bias: int,
    matrix_proc_time: np.ndarray,
    matrix_proc_energy: np.ndarray,
) -> int:
    values = [int(value) for value in line.split()]
    if not values:
        return 0

    num_opes = values[0]
    cursor = 1
    for ope_idx in range(num_opes):
        if cursor >= len(values):
            raise ValueError(f"Incomplete operation data in line: {line!r}")
        num_options = values[cursor]
        cursor += 1
        global_ope = num_ope_bias + ope_idx
        for _ in range(num_options):
            if cursor + 1 >= len(values):
                raise ValueError(f"Incomplete machine option in line: {line!r}")
            machine = values[cursor] - 1
            value = values[cursor + 1]
            cursor += 2
            if not 0 <= machine < matrix_proc_time.shape[1]:
                raise ValueError(
                    f"Machine index {machine + 1} is outside 1..{matrix_proc_time.shape[1]}"
                )
            matrix_proc_time[global_ope, machine] = value
            if matrix_proc_energy is not None:
                matrix_proc_energy[global_ope, machine] = value
    return num_opes


def load_fjs(
    lines: Sequence[str],
    num_mas: int,
    num_opes: int,
    adding_lines: Sequence[str],
):
    """Parse raw/add files into the arrays expected by ``FJSPInstance``.

    The return order is intentionally compatible with DRL-LNS'
    ``env.load_data.load_fjs`` so the copied NSGA implementation stays close to
    its source.
    """
    matrix_proc_time = np.zeros((num_opes, num_mas), dtype=np.float64)
    matrix_pre_proc = np.zeros((num_opes, num_opes), dtype=bool)
    matrix_cal_cumul = np.zeros((num_opes, num_opes), dtype=np.int64)
    nums_ope: List[int] = []
    num_ope_biases: List[int] = []
    opes_appertain: List[int] = []

    for job, line in enumerate(lines[1:]):
        if len(nums_ope) >= int(lines[0].split()[0]):
            break
        if not line.strip():
            continue
        num_ope_bias = sum(nums_ope)
        num_ope = _parse_options(
            line,
            num_ope_bias,
            matrix_proc_time,
            matrix_proc_energy=None,
        )
        num_ope_biases.append(num_ope_bias)
        nums_ope.append(num_ope)
        opes_appertain.extend([job] * num_ope)
        for ope_idx in range(num_ope - 1):
            matrix_pre_proc[num_ope_bias + ope_idx, num_ope_bias + ope_idx + 1] = True

    expected_opes = sum(nums_ope)
    if expected_opes != num_opes:
        raise ValueError(
            f"Parsed {expected_opes} operations but header indicates {num_opes}"
        )

    matrix_ope_ma_adj = (matrix_proc_time > 0).astype(np.int32)
    proc_energy, job_features, transport_time, transport_energy = parse_additional(
        adding_lines,
        num_mas,
        num_opes,
        num_ope_biases,
        nums_ope,
    )

    return (
        matrix_proc_time,
        matrix_ope_ma_adj,
        matrix_pre_proc,
        matrix_pre_proc.T,
        np.asarray(opes_appertain, dtype=np.int32),
        np.asarray(num_ope_biases, dtype=np.int32),
        np.asarray(nums_ope, dtype=np.int32),
        matrix_cal_cumul,
        proc_energy,
        job_features,
        transport_time,
        transport_energy,
    )


def parse_additional(
    adding_lines: Sequence[str],
    num_mas: int,
    num_opes: int,
    num_ope_biases: Sequence[int],
    nums_ope: Sequence[int],
):
    """Parse processing energy, job features, and transport matrices."""
    proc_energy = np.zeros((num_opes, num_mas), dtype=np.float64)
    num_jobs = len(nums_ope)
    job_features = np.zeros((num_jobs, 5), dtype=np.float64)
    transport_time = np.zeros((num_mas, num_mas), dtype=np.float64)
    transport_energy = np.zeros((num_mas, num_mas), dtype=np.float64)

    lines = [line.strip() for line in adding_lines if line.strip()]
    if not lines:
        return proc_energy, job_features, transport_time, transport_energy

    cursor = 0
    if len(lines) < num_jobs:
        raise ValueError("Additional file is missing per-job energy rows")
    for job in range(num_jobs):
        parsed = _parse_options(
            lines[cursor],
            num_ope_biases[job],
            matrix_proc_time=np.zeros_like(proc_energy),
            matrix_proc_energy=proc_energy,
        )
        if parsed != nums_ope[job]:
            raise ValueError(
                f"Energy row {cursor + 1} has {parsed} operations; "
                f"job {job} expects {nums_ope[job]}"
            )
        cursor += 1

    if len(lines) < cursor + num_jobs:
        raise ValueError("Additional file is missing per-job feature rows")
    for job in range(num_jobs):
        parts = lines[cursor].split()
        if len(parts) < 5:
            raise ValueError(f"Job feature row {cursor + 1} has fewer than 5 values")
        job_features[job] = [float(value) for value in parts[:5]]
        cursor += 1

    remaining = []
    for line in lines[cursor:]:
        remaining.extend(int(value) for value in line.split())
    matrix_size = num_mas * num_mas
    # Some benchmark add files only contain job metadata. Match DRL-LNS by
    # leaving both transport matrices as zeros when no full matrix is present.
    if len(remaining) >= matrix_size:
        transport_time[:] = np.asarray(
            remaining[:matrix_size]
        ).reshape(num_mas, num_mas)
        energy_values = remaining[matrix_size : matrix_size * 2]
        if energy_values:
            if len(energy_values) < matrix_size:
                energy_values.extend([0] * (matrix_size - len(energy_values)))
            transport_energy[:] = np.asarray(
                energy_values
            ).reshape(num_mas, num_mas)

    return proc_energy, job_features, transport_time, transport_energy
