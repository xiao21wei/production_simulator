import json
import os
import pathlib
import re

import numpy as np
import pandas as pd
from data_parsers import parser_fjsp
from scheduling_environment.jobShop import JobShop


def load_parameters(config_json):
    """Load parameters from a json file"""
    with open(config_json, "rb") as f:
        config_params = json.load(f)
    return config_params


def parse_additional_data_file(filepath, n_j, n_m, job_length):
    """
    Parse additional data from add/Brandimarte files.
    
    :param filepath: path to the additional data file
    :param n_j: number of jobs
    :param n_m: number of machines
    :param job_length: number of operations per job (list or array)
    :return: dictionary containing additional data
    """
    with open(filepath, "r") as f:
        text = f.readlines()
    
    total_ops = int(np.sum(job_length))
    
    # Parse processing energy (first n_j lines)
    processing_energy = np.zeros((total_ops, n_m), dtype="int32")
    op_idx = 0
    for i in range(n_j):
        content = np.array([int(s) for s in re.findall(r"\d+\.?\d*", text[i])])
        num_ops = content[0]
        idx = 1
        for _ in range(num_ops):
            mch_num = content[idx]
            next_idx = idx + 2 * mch_num + 1
            for k in range(mch_num):
                mch_idx = content[idx + 2 * k + 1]
                energy = content[idx + 2 * k + 2]
                processing_energy[op_idx, mch_idx - 1] = energy
            idx = next_idx
            op_idx += 1
    
    # Parse job info (next n_j lines)
    job_weights = np.zeros(n_j, dtype="int32")
    job_ready_times = np.zeros(n_j, dtype="int32")
    job_due_times = np.zeros(n_j, dtype="int32")
    job_earliness_costs = np.zeros(n_j, dtype="int32")
    job_tardiness_costs = np.zeros(n_j, dtype="int32")
    
    for i in range(n_j):
        content = np.array([int(s) for s in re.findall(r"\d+\.?\d*", text[n_j + i])])
        job_weights[i] = content[0]
        job_ready_times[i] = content[1]
        job_due_times[i] = content[2]
        job_earliness_costs[i] = content[3]
        job_tardiness_costs[i] = content[4]
    
    # Parse transport time matrix (next n_m lines)
    transport_time_matrix = np.zeros((n_m, n_m), dtype="int32")
    for i in range(n_m):
        content = np.array([int(s) for s in re.findall(r"\d+\.?\d*", text[2 * n_j + i])])
        transport_time_matrix[i] = content
    
    # Parse transport energy matrix (next n_m lines)
    transport_energy_matrix = np.zeros((n_m, n_m), dtype="int32")
    for i in range(n_m):
        content = np.array([int(s) for s in re.findall(r"\d+\.?\d*", text[2 * n_j + n_m + i])])
        transport_energy_matrix[i] = content
    
    return {
        "processing_energy": processing_energy,
        "job_weights": job_weights,
        "job_ready_times": job_ready_times,
        "job_due_times": job_due_times,
        "job_earliness_costs": job_earliness_costs,
        "job_tardiness_costs": job_tardiness_costs,
        "transport_time_matrix": transport_time_matrix,
        "transport_energy_matrix": transport_energy_matrix,
    }


def get_additional_data_path(problem_instance: str) -> str:
    """
    Get the path to the additional data file for a given problem instance.
    Converts /BenchData/Brandimarte/BrandimarteMk1.fjs to /data/add/Brandimarte/BrandimarteMk1.fjs
    """
    # Extract filename from path
    filename = os.path.basename(problem_instance)
    dirname = os.path.dirname(problem_instance)
    
    # Extract the dataset name (e.g., Brandimarte, Barnes)
    parts = dirname.split('/')
    dataset_name = None
    for part in parts:
        if part in ['Brandimarte', 'Barnes', 'SD1', 'SD2']:
            dataset_name = part
            break
    
    if dataset_name:
        # Construct ADD data path
        add_path = os.path.join("data", "add", dataset_name, filename)
        if os.path.exists(add_path):
            return add_path
    
    return None


def load_job_shop_env(problem_instance: str, from_absolute_path=False, load_additional_data=True) -> JobShop:
    jobShopEnv = JobShop()
    if (
        "test" in problem_instance
        or "train" in problem_instance
        or "SD1" in problem_instance
        or "SD2" in problem_instance
        or "BenchData" in problem_instance
        or "JSSP" in problem_instance
        or "FFSP" in problem_instance
    ):
        jobShopEnv = parser_fjsp.parse(jobShopEnv, problem_instance, from_absolute_path)
    else:
        raise NotImplementedError(
            f"""Problem instance {problem_instance} not implemented"""
        )
    
    jobShopEnv._name = problem_instance
    
    # Load additional data if available (for earliness_tardiness_cost and energy_consumption)
    if load_additional_data:
        add_path = get_additional_data_path(problem_instance)
        if add_path is not None:
            try:
                # Get job length for each job (number of operations per job)
                job_length = np.array([len(job.operations) for job in jobShopEnv.jobs])
                add_data = parse_additional_data_file(
                    add_path, 
                    jobShopEnv._nr_of_jobs, 
                    jobShopEnv._nr_of_machines, 
                    job_length
                )
                jobShopEnv.set_additional_data(add_data)
            except Exception as e:
                print(f"Warning: Failed to load additional data from {add_path}: {e}")
    
    return jobShopEnv


def create_stats_list(population, gen):
    stats_list = []
    for ind in population:
        tmp_dict = {}
        tmp_dict.update({"Generation": gen, "obj1": ind.fitness.values[0]})
        if hasattr(ind, "objectives"):
            tmp_dict.update(
                {
                    "obj1": ind.objectives[0],
                }
            )
        tmp_dict = {**tmp_dict}
        stats_list.append(tmp_dict)
    return stats_list


def record_stats(gen, population, logbook, stats, verbose, df_list, logging):
    stats_list = create_stats_list(population, gen)
    df_list.append(pd.DataFrame(stats_list))
    record = stats.compile(population) if stats is not None else {}
    logbook.record(gen=gen, **record)
    if verbose:
        logging.info(logbook.stream)


def update_operations_available_for_scheduling(env):
    scheduled_operations = set(env.scheduled_operations)
    precedence_relations = env.precedence_relations_operations

    operations_available = list(
        filter(
            lambda operation: (
                operation not in scheduled_operations
                and set(precedence_relations[operation.operation_id]).issubset(
                    scheduled_operations
                )
            ),
            env.operations,
        )
    )
    env.set_operations_available_for_scheduling(operations_available)


def dict_to_excel(dictionary, folder, filename):
    """Save outputs in files"""

    # Check if the folder exists, if not, create it
    if not os.path.exists(folder):
        os.makedirs(folder)

    # Check if the file exists, if so, give a warning
    full_path = os.path.join(folder, filename)
    if os.path.exists(full_path):
        print(f"Warning: {full_path} already exists. Overwriting file.")

    # Convert the dictionary to a DataFrame
    df = pd.DataFrame([dictionary])

    # Save the DataFrame to Excel
    df.to_excel(full_path, index=False, engine="openpyxl")


def save_results(hof, logbook, folder, exp_name, kwargs):
    output_dir = folder
    pathlib.Path(output_dir).mkdir(parents=True, exist_ok=True)

    # Ensure that exp_name includes a slash (/) if needed
    exp_name = exp_name.strip("/")
    # Specify the full path for the logbook CSV file
    logbook_csv_path = os.path.join(output_dir, f"{exp_name}_logbook.csv")
    logbook_df = pd.DataFrame(logbook)
    logbook_df.to_csv(logbook_csv_path, index=False)

    # Create a DataFrame for the hall of fame data
    hof_data = []
    for ind in hof:
        hof_data.append(ind.fitness.values)

    hof_df = pd.DataFrame(
        hof_data, columns=[f"Objective_{i + 1}" for i in range(len(hof_data[0]))]
    )
    hof_csv_path = os.path.join(output_dir, f"{exp_name}_hof.csv")
    hof_df.to_csv(hof_csv_path, index=False)

    # add best solution objectives to the parameters
    for i in range(len(hof[0].fitness.values)):
        kwargs["min_obj_{}".format(i)] = min([ind.fitness.values[i] for ind in hof])
        kwargs["max_obj_{}".format(i)] = max([ind.fitness.values[i] for ind in hof])

    kwargs["hof"] = [i.fitness.values for i in hof]

    results_csv_path = os.path.join(output_dir, f"{exp_name}_results.csv")
    df = pd.DataFrame.from_dict(kwargs, orient="index").T
    pd.DataFrame(df).to_csv(results_csv_path, index=False)


def select_first_operation_for_scheduling(operation):
    return operation.operation_options[0]
