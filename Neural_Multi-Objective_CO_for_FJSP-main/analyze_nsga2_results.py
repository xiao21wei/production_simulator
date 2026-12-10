"""
Script to analyze NSGA-II results and select the best solution based on FIFO ratio distance.
Outputs the selected solution's objectives and HV to a CSV file.

Usage:
    python analyze_nsga2_results.py -d Brandimarte
"""

import argparse
import csv
import glob
import os
import sys

import numpy as np

# Add evolutionary_algorithms directory to path
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(project_root, 'evolutionary_algorithms'))


# ============================================
# Re-implementations of moo_metrics functions
# ============================================

_EPS = 1e-9

def fifo_ratio_distance(obj, fifo_ref):
    """Euclidean distance in FIFO-normalized ratio space."""
    mk, en, pen = obj
    fm, fe, fp = fifo_ref
    rm = mk / (fm + _EPS)
    re = en / (fe + _EPS)
    rp = pen / (fp + _EPS)
    return float(np.sqrt(rm * rm + re * re + rp * rp))


def normalize_to_fifo_ratio(obj, fifo_ref):
    """Map objectives to FIFO ratio space."""
    mk, en, pen = obj
    fm, fe, fp = fifo_ref
    return (
        mk / (fm + _EPS),
        en / (fe + _EPS),
        pen / (fp + _EPS),
    )


def hv_2d_min(points_2d, ref_2d):
    """2D hypervolume (minimum boundary)."""
    if points_2d.size == 0:
        return 0.0
    valid = points_2d[(points_2d[:, 0] < ref_2d[0]) & (points_2d[:, 1] < ref_2d[1])]
    if valid.shape[0] == 0:
        return 0.0
    valid = valid[np.argsort(valid[:, 0])]
    area = 0.0
    best_y = ref_2d[1]
    for x, y in valid:
        if y < best_y:
            area += (ref_2d[0] - x) * (best_y - y)
            best_y = y
    return float(area)


def hv_3d_min(points_3d, ref_3d):
    """3D hypervolume (minimum boundary)."""
    if points_3d.size == 0:
        return 0.0
    valid = points_3d[
        (points_3d[:, 0] < ref_3d[0])
        & (points_3d[:, 1] < ref_3d[1])
        & (points_3d[:, 2] < ref_3d[2])
    ]
    if valid.shape[0] == 0:
        return 0.0
    z_levels = sorted(set(valid[:, 2].tolist()))
    volume = 0.0
    for i_z, z_low in enumerate(z_levels):
        z_high = z_levels[i_z + 1] if i_z + 1 < len(z_levels) else ref_3d[2]
        if z_high <= z_low:
            continue
        active_xy = valid[valid[:, 2] <= z_low][:, :2]
        area_xy = hv_2d_min(active_xy, ref_3d[:2])
        volume += area_xy * (z_high - z_low)
    return float(volume)


def hv_single_ratio(obj, fifo_ref, ref_ratio=2.0):
    """Single-point 3D hypervolume in FIFO-normalized ratio space."""
    ratio = normalize_to_fifo_ratio(obj, fifo_ref)
    pts = np.array([ratio], dtype=np.float64)
    ref_point = np.array([ref_ratio, ref_ratio, ref_ratio], dtype=np.float64)
    return hv_3d_min(pts, ref_point)


# ============================================
# FIFO Scheduler and Job Shop Environment
# ============================================

def parse_fjs_file(file_path):
    print(f"  Parsing: {file_path}")
    """Parse .fjs file and return job shop data."""
    with open(file_path, 'r') as f:
        lines = f.readlines()

    # First line may have 2 or 3 values (Brandimarte format has 3)
    first_line_parts = lines[0].split()
    if len(first_line_parts) >= 2:
        n_jobs = int(first_line_parts[0])
        n_machines = int(first_line_parts[1])
    else:
        raise ValueError("Invalid FJS file format: first line must have at least 2 values")

    jobs = []
    for i in range(n_jobs):
        job_ops = []
        line_idx = 1 + i
        parts = lines[line_idx].split()
        num_ops = int(parts[0])
        op_idx = 0
        pos = 1
        while op_idx < num_ops:
            machine = int(parts[pos])
            processing_time = int(parts[pos + 1])
            job_ops.append({
                'machine': machine,
                'processing_time': processing_time,
                'alternatives': [(machine, processing_time)]
            })
            op_idx += 1
            pos += 2
        jobs.append(job_ops)

    return n_jobs, n_machines, jobs


def simulate_schedule(jobs, operation_sequence):
    """Simulate scheduling and return makespan, energy, etc."""
    n_jobs = len(jobs)
    job_op_idx = [0] * n_jobs
    machine_next_free = {}
    job_next_op_ready = [0] * n_jobs
    completion_times = [0] * n_jobs

    for job_id in operation_sequence:
        op_idx = job_op_idx[job_id]
        if op_idx >= len(jobs[job_id]):
            continue
        op = jobs[job_id][op_idx]
        machine = op['machine']
        proc_time = op['processing_time']

        start_time = machine_next_free.get(machine, 0)
        start_time = max(start_time, job_next_op_ready[job_id])

        completion = start_time + proc_time

        machine_next_free[machine] = completion
        job_next_op_ready[job_id] = completion
        completion_times[job_id] = completion
        job_op_idx[job_id] += 1

    makespan = max(completion_times) if completion_times else 0
    total_processing = sum(
        jobs[job_id][op_idx]['processing_time']
        for job_id in range(n_jobs)
        for op_idx in range(len(jobs[job_id]))
    )

    return makespan, completion_times, total_processing


def global_selection_scheduler_fifo(jobs, n_jobs, n_machines, deadline_alpha=0.5):
    """
    FIFO Scheduler: Process jobs in order with shortest processing time on each operation.
    """
    operation_sequence = []
    remaining_ops = []

    for job_id in range(n_jobs):
        remaining_ops.append((job_id, 0))

    while remaining_ops:
        best_job = None
        best_proc_time = float('inf')
        best_idx = -1

        for idx, (job_id, op_idx) in enumerate(remaining_ops):
            if op_idx < len(jobs[job_id]):
                proc_time = jobs[job_id][op_idx]['processing_time']
                if proc_time < best_proc_time:
                    best_proc_time = proc_time
                    best_job = (job_id, op_idx)
                    best_idx = idx

        if best_job is not None:
            operation_sequence.append(best_job[0])
            remaining_ops[best_idx] = (best_job[0], best_job[1] + 1)
            if remaining_ops[best_idx][1] >= len(jobs[best_job[0]]):
                del remaining_ops[best_idx]
        else:
            break

    makespan, completion_times, total_proc = simulate_schedule(jobs, operation_sequence)

    min_proc = min(
        jobs[job_id][op_idx]['processing_time']
        for job_id in range(n_jobs)
        for op_idx in range(len(jobs[job_id]))
    )
    deadline = min_proc * (1 + deadline_alpha)

    total_earliness = sum(max(0, deadline - ct) for ct in completion_times)
    total_tardiness = sum(max(0, ct - deadline) for ct in completion_times)
    et_cost = total_earliness + total_tardiness

    return makespan, et_cost, total_proc


def get_additional_data_path(instance_path, data_root="data"):
    """Get ADD file path for a given instance."""
    instance_name = os.path.basename(instance_path)
    dataset_name = os.path.basename(os.path.dirname(instance_path))
    add_filename = instance_name.replace('.fjs', '.add')
    add_path = os.path.join(data_root, 'add', dataset_name, add_filename)
    return add_path


def get_fifo_solution(instance_path, deadline_alpha=0.5):
    """Get FIFO solution objectives."""
    fjs_path = instance_path
    
    # Handle paths that start with /BenchData/ or /add/
    if instance_path.startswith('/BenchData/'):
        # Remove leading / and join with data directory
        rel_path = instance_path.lstrip('/')
        fjs_path = os.path.join(project_root, 'data', rel_path)
    elif instance_path.startswith('/add/'):
        rel_path = instance_path.lstrip('/')
        fjs_path = os.path.join(project_root, 'data', rel_path)
    elif not os.path.isabs(instance_path):
        # Relative path, assume it's relative to data/BenchData
        fjs_path = os.path.join(project_root, 'data', 'BenchData', instance_path)

    # Final fallback: check if the path exists
    if not os.path.exists(fjs_path):
        print(f"  Warning: File not found at {fjs_path}, trying original path")
        fjs_path = instance_path

    n_jobs, n_machines, jobs = parse_fjs_file(fjs_path)
    makespan, et_cost, energy = global_selection_scheduler_fifo(jobs, n_jobs, n_machines, deadline_alpha)

    return (makespan, et_cost, energy)


def find_hof_file(instance_name, algo_folder):
    """Find hof.csv file for an instance."""
    search_pattern = f"evolutionary_algorithms/results/single_runs/{algo_folder}/**/*{instance_name}*/**/*_hof.csv"
    files = glob.glob(search_pattern, recursive=True)
    return files[0] if files else None


def analyze_instance(config_file, algo_folder, deadline_alpha=0.5):
    """Analyze a single instance."""
    import json

    with open(config_file, 'r') as f:
        config = json.load(f)

    problem_instance = config.get('problem_instance', '')
    instance_name = os.path.basename(problem_instance)

    config_dir = os.path.dirname(config_file)
    parts = config_dir.split(os.sep)
    if 'makespan_tardiness_earliness' in parts:
        idx = parts.index('makespan_tardiness_earliness')
        dataset_name = parts[idx + 1] if idx + 1 < len(parts) else 'Unknown'
    else:
        dataset_name = 'Unknown'

    print(f"Processing: {instance_name}")

    # Get FIFO solution
    fifo_obj = get_fifo_solution(problem_instance, deadline_alpha)
    print(f"  FIFO: makespan={fifo_obj[0]:.2f}, ET_cost={fifo_obj[1]:.2f}, energy={fifo_obj[2]:.2f}")

    # Load Pareto front
    hof_path = find_hof_file(instance_name, algo_folder)
    if hof_path is None:
        print(f"  Warning: No hof.csv found, skipping...")
        return None

    hof_data = []
    with open(hof_path, 'r') as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            if len(row) >= 3:
                hof_data.append((float(row[0]), float(row[1]), float(row[2])))

    if not hof_data:
        print(f"  Warning: Empty hof data, skipping...")
        return None

    print(f"  Loaded {len(hof_data)} Pareto solutions")

    # Find best solution (minimum FIFO ratio distance)
    min_dist = float('inf')
    best_solution = None
    for obj in hof_data:
        dist = fifo_ratio_distance(obj, fifo_obj)
        if dist < min_dist:
            min_dist = dist
            best_solution = obj

    print(f"  Best: makespan={best_solution[0]:.2f}, ET_cost={best_solution[1]:.2f}, energy={best_solution[2]:.2f}")

    # Calculate HV
    hv = hv_single_ratio(best_solution, fifo_obj, ref_ratio=2.0)
    print(f"  HV (ref=2,2,2): {hv:.4f}")

    return {
        'instance': instance_name,
        'dataset': dataset_name,
        'makespan': best_solution[0],
        'earliness_tardiness_cost': best_solution[1],
        'energy_consumption': best_solution[2],
        'fifo_makespan': fifo_obj[0],
        'fifo_earliness_tardiness_cost': fifo_obj[1],
        'fifo_energy_consumption': fifo_obj[2],
        'hv': hv
    }


def analyze_dataset(dataset_name, algo_folder, output_file=None):
    """Analyze all instances in a dataset."""
    if output_file is None:
        output_file = f"{algo_folder.lower()}_hv_results_{dataset_name}.csv"

    # NSGA-II configs are in 'genetic_algorithm' folder
    if algo_folder.lower() == "ga":
        config_pattern = f"evolutionary_algorithms/configs/genetic_algorithm/makespan_tardiness_earliness/{dataset_name}/*.json"
    else:
        config_pattern = f"evolutionary_algorithms/configs/{algo_folder.lower()}/makespan_tardiness_earliness/{dataset_name}/*.json"
    
    config_files = sorted(glob.glob(config_pattern))

    if not config_files:
        print(f"No config files found for {dataset_name}")
        return

    print(f"Found {len(config_files)} instances")
    print("-" * 60)

    results = []
    for config_file in config_files:
        result = analyze_instance(config_file, algo_folder)
        if result:
            results.append(result)
        print()

    if results:
        fieldnames = ['instance', 'dataset', 
                      'makespan', 'earliness_tardiness_cost', 'energy_consumption',
                      'fifo_makespan', 'fifo_earliness_tardiness_cost', 'fifo_energy_consumption',
                      'hv']
        with open(output_file, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(results)
        print("=" * 60)
        print(f"Results written to {output_file}")
    else:
        print("No results to write.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze NSGA-II results")
    parser.add_argument("-d", "--dataset", type=str, required=True, help="dataset name")
    parser.add_argument("-o", "--output", type=str, default=None, help="output CSV file")
    args = parser.parse_args()

    analyze_dataset(args.dataset, "GA", args.output)
