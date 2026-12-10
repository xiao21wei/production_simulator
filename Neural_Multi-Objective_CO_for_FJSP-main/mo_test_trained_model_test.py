import copy
import os
import sys
import time
from collections import defaultdict
from typing import List, Tuple

import hvwfg
import numpy as np
import torch
from tqdm import tqdm

from common_utils import (
    das_dennis,
    find_pareto_efficient_solutions,
    greedy_select_action,
    sample_action,
    setup_seed,
)
from data_utils import pack_data_from_config
from enums import ObjectiveFn
from mo_fjsp_env_same_op_nums import MOFJSPEnvForSameOpNums
from model.PPO import PPO_initialize
from params import configs

os.environ["CUDA_VISIBLE_DEVICES"] = configs.device_id


device = torch.device(configs.device)

ppo = PPO_initialize(multi_objective=True)
test_time = time.strftime("%Y%m%d_%H%M%S", time.localtime(time.time()))

# Constants for FIFO ratio calculation
_EPS = 1e-9


def fifo_ratio_distance(
    obj: Tuple[float, float, float],
    fifo_ref: Tuple[float, float, float],
) -> float:
    """Euclidean distance in FIFO-normalized ratio space."""
    mk, en, pen = obj
    fm, fe, fp = fifo_ref
    rm = mk / (fm + _EPS)
    re = en / (fe + _EPS)
    rp = pen / (fp + _EPS)
    return float(np.sqrt(rm * rm + re * re + rp * rp))


def normalize_to_fifo_ratio(
    obj: Tuple[float, float, float],
    fifo_ref: Tuple[float, float, float]
) -> Tuple[float, float, float]:
    """Map objectives to FIFO ratio space (1.0 = same as FIFO on each axis)."""
    mk, en, pen = obj
    fm, fe, fp = fifo_ref
    return (
        mk / (fm + _EPS),
        en / (fe + _EPS),
        pen / (fp + _EPS),
    )


def hv_2d_min(points_2d: np.ndarray, ref_2d: np.ndarray) -> float:
    """Calculate 2D hypervolume using min approach."""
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
            area += max(ref_2d[0] - x, 0.0) * max(best_y - y, 0.0)
            best_y = y
    return float(area)


def hv_3d_min(points_3d: np.ndarray, ref_3d: np.ndarray) -> float:
    """Calculate 3D hypervolume using min approach."""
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


def hv_single(
    obj: Tuple[float, float, float],
    fifo_ref: Tuple[float, float, float],
    ref_ratio: float = 2.0
) -> float:
    """Single-point 3D hypervolume in FIFO-normalized ratio space.
    
    Each objective is divided by the per-instance FIFO baseline; reference point
    is (ref_ratio, ref_ratio, ref_ratio). FIFO itself yields HV = 1.0 when
    ref_ratio = 2.0; better solutions have HV > 1.
    """
    ratio = normalize_to_fifo_ratio(obj, fifo_ref)
    pts = np.array([ratio], dtype=np.float64)
    ref_point = np.array([ref_ratio, ref_ratio, ref_ratio], dtype=np.float64)
    return hv_3d_min(pts, ref_point)


def save_pareto_sets(pareto_sets, data_source, data_name, model_name, strategy):
    """
    Save Pareto sets to disk

    Args:
        pareto_sets: List of Pareto sets for each instance
        data_source: Source of the data (e.g., 'SD1', 'SD2')
        data_name: Name of the dataset
        model_name: Name of the model
        strategy: Strategy used ('greedy' or 'sampling')
    """
    save_dir = f"./pareto_sets/{data_source}/{data_name}/{model_name}_{strategy}"

    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    for i, pareto_set in enumerate(pareto_sets):
        save_path = f"{save_dir}/instance_{i}.npy"
        # Extract data from masked array if needed
        pareto_set_data = pareto_set.data if hasattr(pareto_set, "data") else pareto_set
        np.save(save_path, pareto_set_data)

    print(f"Saved {len(pareto_sets)} Pareto sets to {save_dir}")


def test_greedy_strategy(
    data_set,
    model_path,
    seed,
    objective_fn: List[ObjectiveFn],
    reference_points,
    model_name=None,
    data_source=None,
    data_name=None,
    num_preferences=101,
):
    """
        test the model on the given data using the greedy strategy
    :param data_set: test data (job_length, op_pt) or (job_length, op_pt, add_data)
    :param model_path: the path of the model file
    :param seed: the seed for testing
    :return: the test results including the makespan and time
    """
    # Handle both old format (job_length, op_pt) and new format (job_length, op_pt, add_data)
    if len(data_set) == 3:
        job_length_list = data_set[0]
        op_pt_list = data_set[1]
        add_data_list = data_set[2]
    else:
        job_length_list = data_set[0]
        op_pt_list = data_set[1]
        add_data_list = None

    test_result_list = []

    setup_seed(seed)
    ppo.policy.load_state_dict(torch.load(model_path, map_location="cuda"))
    ppo.policy.eval()

    # Detect use_lb_features from model name
    use_lb_features = "_NoLB" not in model_name if model_name else True

    n_j = job_length_list[0].shape[0]
    n_op, n_m = op_pt_list[0].shape
    env = MOFJSPEnvForSameOpNums(
        n_j=n_j,
        n_m=n_m,
        objective_fns=objective_fn,
        data_source=data_source,
        use_lb_features=use_lb_features,
    )

    performance_metrics = defaultdict(list)

    if len(objective_fn) == 2:
        preferences = np.linspace(0, 1, num_preferences)
        preferences = np.array([preferences, 1 - preferences]).T
        preferences = torch.from_numpy(preferences).float().to(device)
    elif len(objective_fn) == 3:
        if num_preferences == 105:
            preferences = das_dennis(13, 3)  # 105
        elif num_preferences == 496:
            preferences = das_dennis(30, 3)
        elif num_preferences == 1035:
            preferences = das_dennis(44, 3)
        elif num_preferences == 45:
            preferences = das_dennis(8, 3)
        elif num_preferences == 10:
            preferences = das_dennis(3, 3)
        elif num_preferences == 10011:
            preferences = das_dennis(140, 3)
        else:
            num_preferences = 105
            preferences = das_dennis(13, 3)

        preferences = torch.from_numpy(preferences).float().to(device)
    elif len(objective_fn) == 4:
        if num_preferences == 84:
            preferences = das_dennis(6, 4)  # 84
        elif num_preferences == 120:
            preferences = das_dennis(7, 4)
        elif num_preferences == 56:
            preferences = das_dennis(5, 4)  # 56
        elif num_preferences == 35:
            preferences = das_dennis(4, 4)
        elif num_preferences == 20:
            preferences = das_dennis(3, 4)
        elif num_preferences == 15:
            preferences = das_dennis(2, 4)
        else:
            num_preferences = 120
            preferences = das_dennis(7, 4)

        preferences = torch.from_numpy(preferences).float().to(device)
    else:
        raise NotImplementedError("Unsupported number of objectives.")
    original_data_set_size = len(job_length_list)
    
    # Handle additional data
    add_data_set = None
    if add_data_list is not None:
        add_data_set = [i for i in add_data_list for _ in range(num_preferences)]
    
    data_set = (
        # list(np.repeat(job_length_list, num_preferences, axis=0))
        [i for i in job_length_list for _ in range(num_preferences)],
        [i for i in op_pt_list for _ in range(num_preferences)],
    )

    pareto_sets = []

    # For HYPER_DANIEL: generate parameters once for all unique preferences
    if hasattr(ppo.policy, "assign_preferences"):
        ppo.policy.assign_preferences(preferences)
        prefs_to_pass = None
    else:
        prefs_to_pass = preferences

    for i in tqdm(
        range(original_data_set_size), file=sys.stdout, desc="progress", colour="blue"
    ):
        # Get additional data for this instance
        add_data_list = None
        if add_data_set is not None:
            add_data_list = add_data_set[i * num_preferences : (i + 1) * num_preferences]
        
        state = env.set_initial_data(
            data_set[0][i * num_preferences : (i + 1) * num_preferences],
            data_set[1][i * num_preferences : (i + 1) * num_preferences],
            deadline_alpha=configs.deadline_alpha,
            add_data_list=add_data_list,
        )
        t1 = time.time()
        while True:
            with torch.no_grad():
                pi, _ = ppo.policy(
                    fea_j=state.fea_j_tensor,  # [num_preferences, N, 8]
                    op_mask=state.op_mask_tensor,  # [num_preferences, N, N]
                    candidate=state.candidate_tensor,  # [num_preferences, J]
                    fea_m=state.fea_m_tensor,  # [num_preferences, M, 6]
                    mch_mask=state.mch_mask_tensor,  # [num_preferences, M, M]
                    comp_idx=state.comp_idx_tensor,  # [num_preferences, M, M, J]
                    dynamic_pair_mask=state.dynamic_pair_mask_tensor,
                    fea_pairs=state.fea_pairs_tensor,
                    preferences=prefs_to_pass,  # None for HYPER_DANIEL, preferences for others
                )  # [num_preferences, J, M]

            action = greedy_select_action(pi)
            state, reward, done = env.step(actions=action.cpu().numpy())
            if done.all():
                break
        t2 = time.time()
        env.current_makespan[0]
        eval_objectives = []
        reference_point_indices = []
        lb_indices = []  # Track which index in objective_lower_bounds corresponds to each eval_objective
        if ObjectiveFn.MAKESPAN in objective_fn:
            eval_objectives.append(env.current_makespan)
            reference_point_indices.append(0)
            lb_indices.append(env.objectives.index(ObjectiveFn.MAKESPAN))
            # print(f"Instance {i+1}: Makespan = {env.current_makespan[0]:.2f}")
        if ObjectiveFn.AVERAGE_FLOWTIME in objective_fn:
            eval_objectives.append(env.compute_avg_flowtime())
            reference_point_indices.append(1)
            lb_indices.append(env.objectives.index(ObjectiveFn.AVERAGE_FLOWTIME))
        if ObjectiveFn.TOTAL_TARDINESS in objective_fn:
            eval_objectives.append(env.compute_total_tardiness())
            reference_point_indices.append(2)
            lb_indices.append(env.objectives.index(ObjectiveFn.TOTAL_TARDINESS))
        if ObjectiveFn.TOTAL_EARLINESS in objective_fn:
            eval_objectives.append(env.compute_total_earliness())
            # Map deadline_alpha to appropriate earliness reference point index
            # Index 3: alpha=0.5, Index 4: alpha=0.9, Index 5: alpha=1.0
            if configs.deadline_alpha <= 0.51:
                reference_point_indices.append(3)  # alpha 0.5
            elif configs.deadline_alpha <= 0.91:
                reference_point_indices.append(4)  # alpha 0.9
            else:
                reference_point_indices.append(5)  # alpha 1.0
            lb_indices.append(env.objectives.index(ObjectiveFn.TOTAL_EARLINESS))
        if ObjectiveFn.COSTS in objective_fn:
            eval_objectives.append(env.compute_costs())
            reference_point_indices.append(len(reference_points[0]) - 1)
            lb_indices.append(env.objectives.index(ObjectiveFn.COSTS))
        if ObjectiveFn.EARLINESS_TARDINESS_COST in objective_fn:
            etc_value = env.compute_earliness_tardiness_cost()
            eval_objectives.append(etc_value)
            reference_point_indices.append(len(reference_points[0]) - 1)
            lb_indices.append(env.objectives.index(ObjectiveFn.EARLINESS_TARDINESS_COST))
            # print(f"Instance {i+1}: Earliness-Tardiness Cost = {etc_value[0]:.2f}")
        if ObjectiveFn.ENERGY_CONSUMPTION in objective_fn:
            ec_value = env.compute_energy_consumption()
            eval_objectives.append(ec_value)
            reference_point_indices.append(len(reference_points[0]) - 1)
            lb_indices.append(env.objectives.index(ObjectiveFn.ENERGY_CONSUMPTION))
            # print(f"Instance {i+1}: Energy Consumption = {ec_value[0]:.2f}")
        normalization_values = copy.deepcopy(reference_point_indices)
        if ObjectiveFn.NEGATIVE_MAKESPAN in objective_fn:
            eval_objectives.append(-env.current_makespan)
            reference_point_indices.append(-1)
            normalization_values.append(0)
            lb_indices.append(env.objectives.index(ObjectiveFn.NEGATIVE_MAKESPAN))

        eval_objectives = np.stack(eval_objectives, axis=1)
        eval_objectives = eval_objectives.reshape(1, num_preferences, -1)
        normalized_hypervolumes = []
        for j in range(eval_objectives.shape[0]):
            print(
                f"Num unique solutions: {len(np.unique(eval_objectives[j], axis=0))}; Number in pareto_set: {len(find_pareto_efficient_solutions(eval_objectives[j]))}"
            )
            pareto_set = find_pareto_efficient_solutions(eval_objectives[j])
            pareto_sets.append(pareto_set)  # Store the pareto set
            # Reorder lower bounds to match the order of objectives using lb_indices
            all_lower_bounds = env.objective_lower_bounds[0]
            lower_bounds = all_lower_bounds[lb_indices]
            normalized_hypervolume = hvwfg.wfg(
                pareto_set - lower_bounds,
                reference_points[i][reference_point_indices] - lower_bounds + 1e-8,
            ) / np.prod(reference_points[i][normalization_values] - lower_bounds + 1e-8)
            normalized_hypervolumes.append(normalized_hypervolume)
            num_solutions_in_pareto_set = len(pareto_set)
        normalized_hypervolumes = np.array(normalized_hypervolumes)
        test_result_list.append(
            [normalized_hypervolume, num_solutions_in_pareto_set, t2 - t1]
        )

    # Save the Pareto sets if model_name is provided
    if model_name and data_source and data_name:
        save_pareto_sets(pareto_sets, data_source, data_name, model_name, "greedy")

    return np.array(test_result_list), performance_metrics


def test_sampling_strategy(
    data_set,
    model_path,
    sample_times,
    seed,
    objective_fn: List[ObjectiveFn],
    reference_points,
    model_name=None,
    data_source=None,
    data_name=None,
    num_preferences=101,
    num_sampling_cycles=100,
    filenames=None,
):
    # Handle both old format (job_length, op_pt) and new format (job_length, op_pt, add_data)
    if len(data_set) == 3:
        job_length_list = data_set[0]
        op_pt_list = data_set[1]
        add_data_list = data_set[2]
    else:
        job_length_list = data_set[0]
        op_pt_list = data_set[1]
        add_data_list = None
    
    test_result_list = []
    all_cycles_pareto_sets = []  # Store pareto sets for each cycle
    all_cycles_performance_metrics = []  # Store performance metrics for each cycle

    setup_seed(seed)
    ppo.policy.load_state_dict(torch.load(model_path, map_location="cuda"))
    ppo.policy.eval()

    # Detect use_lb_features from model name
    use_lb_features = "_NoLB" not in model_name if model_name else True

    n_j = job_length_list[0].shape[0]
    n_op, n_m = op_pt_list[0].shape
    env = MOFJSPEnvForSameOpNums(
        n_j=n_j,
        n_m=n_m,
        objective_fns=objective_fn,
        data_source=data_source,
        use_lb_features=use_lb_features,
    )

    performance_metrics = defaultdict(list)

    if len(objective_fn) == 2:
        preferences = np.linspace(0, 1, num_preferences)
        preferences = np.array([preferences, 1 - preferences]).T
        preferences = preferences.repeat(sample_times, axis=0)
        preferences = torch.from_numpy(preferences).float().to(device)
    elif len(objective_fn) == 3:
        if num_preferences == 105:
            preferences = das_dennis(13, 3)  # 105
            preferences = preferences.repeat(sample_times, axis=0)
        elif num_preferences == 496:
            preferences = das_dennis(30, 3)
            preferences = preferences.repeat(sample_times, axis=0)
        elif num_preferences == 1035:
            preferences = das_dennis(44, 3)
            preferences = preferences.repeat(sample_times, axis=0)
        elif num_preferences == 45:
            preferences = das_dennis(8, 3)
            preferences = preferences.repeat(sample_times, axis=0)
        elif num_preferences == 10:
            preferences = das_dennis(3, 3)
            preferences = preferences.repeat(sample_times, axis=0)
        else:
            num_preferences = 105
            preferences = das_dennis(13, 3)
            preferences = preferences.repeat(sample_times, axis=0)

        preferences = torch.from_numpy(preferences).float().to(device)
    elif len(objective_fn) == 4:
        if num_preferences == 84:
            preferences = das_dennis(6, 4)  # 84
            preferences = preferences.repeat(sample_times, axis=0)
        elif num_preferences == 120:
            preferences = das_dennis(7, 4)
            preferences = preferences.repeat(sample_times, axis=0)
        elif num_preferences == 56:
            preferences = das_dennis(5, 4)  # 56
            preferences = preferences.repeat(sample_times, axis=0)
        elif num_preferences == 35:
            preferences = das_dennis(4, 4)
            preferences = preferences.repeat(sample_times, axis=0)
        elif num_preferences == 20:
            preferences = das_dennis(3, 4)
            preferences = preferences.repeat(sample_times, axis=0)
        elif num_preferences == 15:
            preferences = das_dennis(2, 4)
            preferences = preferences.repeat(sample_times, axis=0)
        else:
            num_preferences = 120
            preferences = das_dennis(7, 4)
            preferences = preferences.repeat(sample_times, axis=0)

        preferences = torch.from_numpy(preferences).float().to(device)
    else:
        raise NotImplementedError("Unsupported number of objectives.")
    original_data_set_size = len(job_length_list)
    
    # Handle additional data
    add_data_set = None
    if add_data_list is not None:
        add_data_set = [i for i in add_data_list for _ in range(num_preferences * sample_times)]
    
    data_set = (
        [i for i in job_length_list for _ in range(num_preferences * sample_times)],
        [i for i in op_pt_list for _ in range(num_preferences * sample_times)],
    )

    # For HYPER_DANIEL: generate parameters once for all unique preferences
    # Note: preferences tensor is repeated sample_times, but we only need unique ones
    # preferences.repeat(sample_times, axis=0) creates: [p0,p0,...,p0, p1,p1,...,p1, ...]
    # So we need to extract every sample_times-th element to get unique preferences
    if hasattr(ppo.policy, "assign_preferences"):
        # Extract unique preferences by taking every sample_times-th element
        unique_preferences = preferences[
            ::sample_times
        ]  # Takes indices 0, sample_times, 2*sample_times, ...
        ppo.policy.assign_preferences(unique_preferences)
        use_preference_indices = True
    else:
        use_preference_indices = False

    # Process each instance with all cycles before moving to next instance
    for i in tqdm(
        range(original_data_set_size),
        file=sys.stdout,
        desc="Instance progress",
        colour="blue",
    ):
        # Accumulate solutions across all cycles for this instance
        accumulated_solutions = []  # Store all solutions from all cycles

        # Run multiple sampling cycles for this instance
        for cycle in range(num_sampling_cycles):
            if num_sampling_cycles > 1:
                print(
                    f"\n--- Instance {i + 1}/{original_data_set_size}, Cycle {cycle + 1}/{num_sampling_cycles} ---"
                )

            # Get additional data for this instance and cycle
            add_data_list = None
            if add_data_set is not None:
                add_data_list = add_data_set[
                    i * num_preferences * sample_times : (i + 1)
                    * num_preferences
                    * sample_times
                ]

            state = env.set_initial_data(
                data_set[0][
                    i * num_preferences * sample_times : (i + 1)
                    * num_preferences
                    * sample_times
                ],
                data_set[1][
                    i * num_preferences * sample_times : (i + 1)
                    * num_preferences
                    * sample_times
                ],
                deadline_alpha=configs.deadline_alpha,
                add_data_list=add_data_list,
            )
            t1 = time.time()
            while True:
                with torch.no_grad():
                    if use_preference_indices:
                        # Map each environment to its unique preference index
                        # Environments ordered (after repeat): [pref0,pref0,...,pref0, pref1,pref1,...,pref1, ...]
                        # So indices are: [0,0,...,0, 1,1,...,1, 2,2,...,2, ...]
                        num_envs = state.fea_j_tensor.shape[0]
                        pref_indices = (
                            torch.arange(num_envs, device=device) // sample_times
                        )

                        pi, _ = ppo.policy(
                            fea_j=state.fea_j_tensor,
                            op_mask=state.op_mask_tensor,
                            candidate=state.candidate_tensor,
                            fea_m=state.fea_m_tensor,
                            mch_mask=state.mch_mask_tensor,
                            comp_idx=state.comp_idx_tensor,
                            dynamic_pair_mask=state.dynamic_pair_mask_tensor,
                            fea_pairs=state.fea_pairs_tensor,
                            preferences=None,  # Already assigned
                            preference_indices=pref_indices,
                        )
                    else:
                        pi, _ = ppo.policy(
                            fea_j=state.fea_j_tensor,  # [num_preferences * sample_times, N, 8]
                            op_mask=state.op_mask_tensor,
                            candidate=state.candidate_tensor,
                            fea_m=state.fea_m_tensor,
                            mch_mask=state.mch_mask_tensor,
                            comp_idx=state.comp_idx_tensor,
                            dynamic_pair_mask=state.dynamic_pair_mask_tensor,
                            fea_pairs=state.fea_pairs_tensor,
                            preferences=preferences,
                        )

                action, _ = sample_action(pi)
                state, reward, done = env.step(actions=action.cpu().numpy())
                if done.all():
                    break
            t2 = time.time()
            env.current_makespan[0]
            eval_objectives = []
            reference_point_indices = []
            lb_indices = []  # Track which index in objective_lower_bounds corresponds to each eval_objective
            if ObjectiveFn.MAKESPAN in objective_fn:
                eval_objectives.append(env.current_makespan)
                reference_point_indices.append(0)
                lb_indices.append(env.objectives.index(ObjectiveFn.MAKESPAN))
                # print(f"Instance {i+1}, Cycle {cycle+1}: Makespan = {env.current_makespan[0]:.2f}")
            if ObjectiveFn.AVERAGE_FLOWTIME in objective_fn:
                eval_objectives.append(env.compute_avg_flowtime())
                reference_point_indices.append(1)
                lb_indices.append(env.objectives.index(ObjectiveFn.AVERAGE_FLOWTIME))
            if ObjectiveFn.TOTAL_TARDINESS in objective_fn:
                eval_objectives.append(env.compute_total_tardiness())
                reference_point_indices.append(2)
                lb_indices.append(env.objectives.index(ObjectiveFn.TOTAL_TARDINESS))
            if ObjectiveFn.TOTAL_EARLINESS in objective_fn:
                eval_objectives.append(env.compute_total_earliness())
                # Map deadline_alpha to appropriate earliness reference point index
                # Index 3: alpha=0.5, Index 4: alpha=0.9, Index 5: alpha=1.0
                if configs.deadline_alpha <= 0.51:
                    reference_point_indices.append(3)  # alpha 0.5
                elif configs.deadline_alpha <= 0.91:
                    reference_point_indices.append(4)  # alpha 0.9
                else:
                    reference_point_indices.append(5)  # alpha 1.0
                lb_indices.append(env.objectives.index(ObjectiveFn.TOTAL_EARLINESS))
            if ObjectiveFn.COSTS in objective_fn:
                eval_objectives.append(env.compute_costs())
                reference_point_indices.append(len(reference_points[0]) - 1)
                lb_indices.append(env.objectives.index(ObjectiveFn.COSTS))
            if ObjectiveFn.EARLINESS_TARDINESS_COST in objective_fn:
                etc_value = env.compute_earliness_tardiness_cost()
                eval_objectives.append(etc_value)
                reference_point_indices.append(len(reference_points[0]) - 1)
                lb_indices.append(env.objectives.index(ObjectiveFn.EARLINESS_TARDINESS_COST))
                # print(f"Instance {i+1}, Cycle {cycle+1}: Earliness-Tardiness Cost = {etc_value[0]:.2f}")
            if ObjectiveFn.ENERGY_CONSUMPTION in objective_fn:
                ec_value = env.compute_energy_consumption()
                eval_objectives.append(ec_value)
                reference_point_indices.append(len(reference_points[0]) - 1)
                lb_indices.append(env.objectives.index(ObjectiveFn.ENERGY_CONSUMPTION))
                # print(f"Instance {i+1}, Cycle {cycle+1}: Energy Consumption = {ec_value[0]:.2f}")
            normalization_values = copy.deepcopy(reference_point_indices)
            if ObjectiveFn.NEGATIVE_MAKESPAN in objective_fn:
                eval_objectives.append(-env.current_makespan)
                reference_point_indices.append(-1)
                normalization_values.append(0)
                lb_indices.append(env.objectives.index(ObjectiveFn.NEGATIVE_MAKESPAN))

            eval_objectives = np.stack(eval_objectives, axis=1)
            eval_objectives = eval_objectives.reshape(
                num_preferences * sample_times, -1
            )

            # Add solutions from this cycle to accumulated solutions
            accumulated_solutions.append(eval_objectives)

            # Combine all solutions from all cycles so far
            all_solutions_so_far = np.vstack(
                accumulated_solutions
            )  # Shape: [total_solutions_so_far, num_objectives]

            print(
                f"Cycle {cycle + 1}: Added {len(eval_objectives)} solutions. "
                f"Total accumulated: {len(all_solutions_so_far)} solutions. "
                f"Unique: {len(np.unique(all_solutions_so_far, axis=0))}"
            )

            # Compute Pareto set from all accumulated solutions
            pareto_set = find_pareto_efficient_solutions(all_solutions_so_far)
            print(f"Accumulated Pareto set size: {len(pareto_set)}")

            # Compute hypervolume of accumulated Pareto set
            # Reorder lower bounds to match the order of objectives using lb_indices
            all_lower_bounds = env.objective_lower_bounds[0]
            lower_bounds = all_lower_bounds[lb_indices]
            normalized_hypervolume = hvwfg.wfg(
                pareto_set - lower_bounds,
                reference_points[i][reference_point_indices] - lower_bounds + 1e-8,
            ) / np.prod(reference_points[i][normalization_values] - lower_bounds + 1e-8)
            num_solutions_in_pareto_set = len(pareto_set)

            print(f"Accumulated Normalized Hypervolume: {-normalized_hypervolume:.6f}")

            test_result_list.append(
                [normalized_hypervolume, num_solutions_in_pareto_set, t2 - t1]
            )

            # Store results for this instance and cycle
            all_cycles_pareto_sets.append(pareto_set)
            all_cycles_performance_metrics.append(performance_metrics)

            # Save the accumulated Pareto set for this instance and cycle
            if model_name and data_source and data_name:
                # Extract data from masked array if needed
                pareto_set_data = (
                    pareto_set.data if hasattr(pareto_set, "data") else pareto_set
                )

                if num_sampling_cycles > 1:
                    # Save with cycle number in the path
                    save_dir = f"./pareto_sets/{data_source}/{data_name}/{model_name}_sampling_cycle{cycle + 1}"
                    if not os.path.exists(save_dir):
                        os.makedirs(save_dir)
                    save_path = f"{save_dir}/instance_{i}.npy"
                    np.save(save_path, pareto_set_data)
                else:
                    # Original behavior for single cycle
                    save_dir = (
                        f"./pareto_sets/{data_source}/{data_name}/{model_name}_sampling"
                    )
                    if not os.path.exists(save_dir):
                        os.makedirs(save_dir)
                    save_path = f"{save_dir}/instance_{i}.npy"
                    np.save(save_path, pareto_set_data)

        # === FIFO-based selection and HV computation ===
        # Only run if we have the three objective functions
        if (ObjectiveFn.MAKESPAN in objective_fn and
            ObjectiveFn.EARLINESS_TARDINESS_COST in objective_fn and
            ObjectiveFn.ENERGY_CONSUMPTION in objective_fn):
            
            # Get the data for this instance
            instance_job_lengths = job_length_list[i:i+1] if isinstance(job_length_list, list) else [job_length_list[i]]
            instance_op_pts = op_pt_list[i:i+1] if isinstance(op_pt_list, list) else [op_pt_list[i]]
            instance_add_data = None
            if add_data_set is not None:
                instance_add_data = add_data_set[
                    i * num_preferences * sample_times : (i + 1)
                    * num_preferences
                    * sample_times
                ]
                # Get just one copy for FIFO and candidates
                instance_add_data = [instance_add_data[0]]
            
            # Compute FIFO solution first
            print(f"\n--- Instance {i+1}: Computing FIFO solution ---")
            
            # Create a separate environment for FIFO
            env_fifo = MOFJSPEnvForSameOpNums(
                n_j=n_j,
                n_m=n_m,
                objective_fns=objective_fn,
                data_source=data_source,
                use_lb_features=use_lb_features,
            )
            
            # Set initial data for FIFO environment
            state_fifo = env_fifo.set_initial_data(
                instance_job_lengths,
                instance_op_pts,
                deadline_alpha=configs.deadline_alpha,
                add_data_list=instance_add_data,
            )
            
            # FIFO scheduling: always select the job with earliest ready time
            while True:
                # Get current job ready times
                ready_times = env_fifo.candidate_free_time[0].copy()
                
                # Find the job with minimum ready time
                chosen_job = np.argmin(ready_times)
                chosen_op = env_fifo.candidate[0, chosen_job]
                
                # Find the first available machine that can process this operation
                available_mch = -1
                min_start_time = float('inf')
                for mch in range(env_fifo.number_of_machines):
                    if env_fifo.process_relation[0, chosen_op, mch]:
                        start_time = max(env_fifo.candidate_free_time[0, chosen_job], 
                                        env_fifo.mch_free_time[0, mch])
                        if start_time < min_start_time:
                            min_start_time = start_time
                            available_mch = mch
                
                if available_mch == -1:
                    break  # No available machine
                
                # Execute action (step expects 1D array of shape [E])
                action = np.array([chosen_job * env_fifo.number_of_machines + available_mch])
                state_fifo, reward, done = env_fifo.step(actions=action)
                
                if done.all():
                    break
            
            # Extract FIFO objective values
            fifo_makespan = float(env_fifo.current_makespan[0])
            fifo_etc = float(env_fifo.compute_earliness_tardiness_cost()[0])
            fifo_energy = float(env_fifo.compute_energy_consumption()[0])
            fifo_obj = (fifo_makespan, fifo_etc, fifo_energy)
            print(f"FIFO Solution: Makespan={fifo_makespan:.2f}, ETC={fifo_etc:.2f}, Energy={fifo_energy:.2f}")
            
            # Generate 100 candidate solutions using the trained model
            num_candidates = 100
            candidate_objectives = []
            
            # Create data for 100 candidates
            candidate_data_set = (
                [instance_job_lengths[0] for _ in range(num_candidates)],
                [instance_op_pts[0] for _ in range(num_candidates)],
            )
            
            # Prepare additional data for candidates
            candidate_add_data = None
            if instance_add_data is not None:
                candidate_add_data = [instance_add_data[0] for _ in range(num_candidates)]
            
            # Initialize environment for candidates
            env_candidates = MOFJSPEnvForSameOpNums(
                n_j=n_j,
                n_m=n_m,
                objective_fns=objective_fn,
                data_source=data_source,
                use_lb_features=use_lb_features,
            )
            
            state = env_candidates.set_initial_data(
                candidate_data_set[0],
                candidate_data_set[1],
                deadline_alpha=configs.deadline_alpha,
                add_data_list=candidate_add_data,
            )
            
            # Generate preferences for candidates
            candidate_prefs = das_dennis(13, 3)[:num_candidates]
            candidate_prefs = torch.from_numpy(candidate_prefs).float().to(device)
            
            # Assign preferences if model supports it
            if hasattr(ppo.policy, "assign_preferences"):
                unique_prefs = candidate_prefs[:len(set([tuple(p.tolist()) for p in candidate_prefs]))]
                ppo.policy.assign_preferences(unique_prefs)
            
            # Run model to generate solutions
            while True:
                with torch.no_grad():
                    if hasattr(ppo.policy, "assign_preferences"):
                        num_envs = state.fea_j_tensor.shape[0]
                        pref_indices = torch.arange(num_envs, device=device)
                        pi, _ = ppo.policy(
                            fea_j=state.fea_j_tensor,
                            op_mask=state.op_mask_tensor,
                            candidate=state.candidate_tensor,
                            fea_m=state.fea_m_tensor,
                            mch_mask=state.mch_mask_tensor,
                            comp_idx=state.comp_idx_tensor,
                            dynamic_pair_mask=state.dynamic_pair_mask_tensor,
                            fea_pairs=state.fea_pairs_tensor,
                            preferences=None,
                            preference_indices=pref_indices,
                        )
                    else:
                        pi, _ = ppo.policy(
                            fea_j=state.fea_j_tensor,
                            op_mask=state.op_mask_tensor,
                            candidate=state.candidate_tensor,
                            fea_m=state.fea_m_tensor,
                            mch_mask=state.mch_mask_tensor,
                            comp_idx=state.comp_idx_tensor,
                            dynamic_pair_mask=state.dynamic_pair_mask_tensor,
                            fea_pairs=state.fea_pairs_tensor,
                            preferences=candidate_prefs,
                        )
                    
                    action, _ = sample_action(pi)
                    state, reward, done = env_candidates.step(actions=action.cpu().numpy())
                    if done.all():
                        break
            
            # Collect objective values for all candidate solutions
            for env_idx in range(num_candidates):
                mk = float(env_candidates.current_makespan[env_idx])
                etc_val = float(env_candidates.compute_earliness_tardiness_cost()[env_idx])
                energy_val = float(env_candidates.compute_energy_consumption()[env_idx])
                candidate_objectives.append((mk, etc_val, energy_val))
            
            # Calculate FIFO ratio distance for each candidate and find the best one
            print(f"\n--- Instance {i+1}: Selecting best solution using FIFO ratio distance ---")
            best_idx = 0
            best_distance = float('inf')
            for idx, obj in enumerate(candidate_objectives):
                dist = fifo_ratio_distance(obj, fifo_obj)
                if dist < best_distance:
                    best_distance = dist
                    best_idx = idx
            
            selected_obj = candidate_objectives[best_idx]
            selected_makespan, selected_etc, selected_energy = selected_obj
            print(f"Selected Solution: Makespan={selected_makespan:.2f}, ETC={selected_etc:.2f}, Energy={selected_energy:.2f}")
            print(f"FIFO Ratio Distance: {best_distance:.6f}")
            
            # Compute HV for the selected solution
            hv_value = hv_single(selected_obj, fifo_obj, ref_ratio=2.0)
            print(f"Hypervolume (ref=2,2,2): {hv_value:.6f}")
            
            # Store result for CSV
            if not hasattr(test_sampling_strategy, 'csv_results'):
                test_sampling_strategy.csv_results = []
            
            # Use actual filename from filenames list if available
            instance_filename = filenames[i] if filenames is not None and i < len(filenames) else f"{data_name}_instance_{i+1}"
            
            test_sampling_strategy.csv_results.append((
                instance_filename,
                i + 1,
                selected_makespan,
                selected_etc,
                selected_energy,
                hv_value,
                fifo_makespan,
                fifo_etc,
                fifo_energy
            ))
            
            # Save to CSV after each instance
            if hasattr(test_sampling_strategy, 'csv_results'):
                csv_results = test_sampling_strategy.csv_results
                # Create results directory
                csv_save_dir = f"./results/{data_source}/{data_name}"
                if not os.path.exists(csv_save_dir):
                    os.makedirs(csv_save_dir)
                
                import csv
                csv_path = f"{csv_save_dir}/{model_name}_fifo_selected_results.csv"
                with open(csv_path, 'w', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow([
                        'instance_id',
                        'makespan',
                        'earliness_tardiness_cost',
                        'energy_consumption',
                        'hypervolume',
                        'fifo_makespan',
                        'fifo_earliness_tardiness_cost',
                        'fifo_energy_consumption'
                    ])
                    for result in csv_results:
                        writer.writerow(result)
                print(f"Results saved to {csv_path}")

    return np.array(test_result_list), performance_metrics


def main(config, flag_sample):
    """
        test the trained model following the config and save the results
    :param flag_sample: whether using the sampling strategy
    """
    setup_seed(config.seed_test)
    objective_fn = [ObjectiveFn(str(obj_fn).lower()) for obj_fn in config.objective_fn]
    if not os.path.exists("./test_results"):
        os.makedirs("./test_results")

    # collect the path of test models
    test_model = []

    for model_name in config.test_model:
        test_model.append(
            (f"./trained_network/{config.model_source}/{model_name}.pth", model_name)
        )

    # collect the test data
    # Load additional data from add/Brandimarte if test_data contains Brandimarte
    add_data_source = None
    if "Brandimarte" in config.test_data:
        add_data_source = "./data/add"
    
    test_data, test_reference_points, test_filenames = pack_data_from_config(
        config.data_source, config.test_data, load_reference_points=True,
        add_data_source=add_data_source
    )


    if ObjectiveFn.NEGATIVE_MAKESPAN in objective_fn:
        test_reference_points[0] = (
            np.concatenate(
                (
                    np.array(test_reference_points[0][0]),
                    np.zeros((np.array(test_reference_points[0][0]).shape[0], 1)),
                ),
                axis=1,
            ),
            test_reference_points[0][1],
        )

    # Determine test mode
    if flag_sample:
        model_prefix = "DANIELS"
    else:
        model_prefix = "DANIELG"

    for data_index, data in enumerate(test_data):
        print("-" * 25 + "Test Learned Model" + "-" * 25)
        print(f"test data name: {data[1]}")
        print(f"test mode: {model_prefix}")
        save_direc = f"./test_results/{config.data_source}/{data[1]}"
        if not os.path.exists(save_direc):
            os.makedirs(save_direc)

        for model in test_model:
            save_path = save_direc + f"/Result_{model_prefix}+{model[1]}_{data[1]}.npy"
            if (not os.path.exists(save_path)) or config.cover_flag:
                print(f"Model name : {model[1]}")
                print(f"data name: ./data/{config.data_source}/{data[1]}")

                if not flag_sample:
                    print("Test mode: Greedy")
                    result_5_times = []
                    # Greedy mode, test 5 times, record average time.
                    for j in range(1):
                        result, performance_metrics = test_greedy_strategy(
                            data[0],
                            model[0],
                            config.seed_test,
                            objective_fn=objective_fn,
                            reference_points=np.array(test_reference_points[0][0]),
                            model_name=model[1],
                            data_source=config.data_source,
                            data_name=data[1],
                            num_preferences=config.num_preferences_test,
                        )
                        # result, performance_metrics = test_sampling_strategy(data[0], model[0], 10, config.seed_test, objective_fn=objective_fn, reference_points=np.array(test_reference_points[0][0]))
                        result_5_times.append(result)
                    result_5_times = np.array(result_5_times)

                    save_result = np.mean(result_5_times, axis=0)
                    print("testing results:")
                    print("Objective value (greedy): ", save_result[:, 0].mean())
                    print("Num solutions in pareto set: ", save_result[:, 1].mean())
                    print(
                        f"Performance metrics: {dict(zip(performance_metrics.keys(), map(np.mean, performance_metrics.values())))}"
                    )
                    print("time: ", save_result[:, 2].mean())

                else:
                    print("Test mode: Sampling")
                    result_5_times = []
                    # Sampling mode, test 5 times, record average time.
                    for j in range(1):
                        # Get filenames for this dataset
                        dataset_filenames = test_filenames[data_index][0] if test_filenames else None
                        result, performance_metrics = test_sampling_strategy(
                            data[0],
                            model[0],
                            config.sample_times,
                            config.seed_test,
                            objective_fn=objective_fn,
                            reference_points=np.array(test_reference_points[0][0]),
                            model_name=model[1],
                            data_source=config.data_source,
                            data_name=data[1],
                            num_preferences=config.num_preferences_test,
                            num_sampling_cycles=config.num_sampling_cycles,
                            filenames=dataset_filenames,
                        )
                        result_5_times.append(result)
                    result_5_times = np.array(result_5_times)

                    save_result = np.mean(result_5_times, axis=0)
                    print("testing results:")
                    print("Objective value (sampling): ", save_result[:, 0].mean())
                    print("Num solutions in pareto set: ", save_result[:, 1].mean())
                    print(
                        f"Performance metrics: {dict(zip(performance_metrics.keys(), map(np.mean, performance_metrics.values())))}"
                    )
                    print("time: ", save_result[:, 2].mean())


if __name__ == "__main__":
    main(configs, configs.test_mode)
