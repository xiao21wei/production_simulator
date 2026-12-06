"""LNS main solver loop with DRL repair + DRL accept (SA deprecated)."""
from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from common.instance import FJSPInstance
from eval.fast_scheduler import FastScheduleEvaluator
from eval.moo_metrics import (
    ParetoArchive,
    hv_single,
    scalarized_score,
    weighted_relative_reward,
    weighted_relative_total,
    mo_total_improved,
)
from eval.schedule_solution import ScheduleSolution
from env.lns_repair_env import LNSRepairEnv
from lns.destroy import apply_destroy, sample_destroy_operator
from lns.repair import polish_sequence_swaps, repair_ma_local_search, repair_solution


@dataclass
class LNSConfig:
    max_iters: int = 2000
    time_limit_sec: float = 60.0
    destroy_fraction: float = 0.2
    destroy_fraction_boost: float = 0.35
    weights: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    accept_mode: str = "mo_total_vs_init"
    use_simulated_annealing: bool = False
    initial_temperature: float = 0.05
    cooling_rate: float = 0.995
    elite_size: int = 8
    no_improve_restart: int = 80
    restart_mode: str = "hv"
    destroy_operators: List[str] = field(default_factory=lambda: [
        "random_ops_seq",
        "random_ops_ma",
        "critical_path_seq",
        "critical_path_ma",
        "high_penalty_seq",
        "random_jobs_ma",
    ])
    destroy_operator_weights: Dict[str, float] = field(default_factory=dict)
    polish: bool = True
    seed: int = 42
    repair_mode: str = "hybrid"
    drl_repair_sample: bool = False
    drl_repair_every: int = 10
    drl_accept_sample: bool = False
    use_drl_accept: bool = True
    accept_fastpath_eps: float = 0.005
    intensification_passes: int = 3
    intensification_max_targets: int = 20
    selection_mode: str = "hypervolume"

    @classmethod
    def from_dict(cls, d: Dict) -> "LNSConfig":
        w = d.get("weights", {})
        op_weights = d.get("destroy_operator_weights", {})
        return cls(
            max_iters=int(d.get("max_iters", 2000)),
            time_limit_sec=float(d.get("time_limit_sec", 60.0)),
            destroy_fraction=float(d.get("destroy_fraction", 0.2)),
            destroy_fraction_boost=float(d.get("destroy_fraction_boost", 0.35)),
            weights=(
                float(w.get("makespan", 1.0)),
                float(w.get("energy", 1.0)),
                float(w.get("penalty", 1.0)),
            ),
            accept_mode=str(d.get("accept_mode", "mo_total_vs_init")),
            use_simulated_annealing=bool(d.get("use_simulated_annealing", False)),
            initial_temperature=float(d.get("initial_temperature", 0.05)),
            cooling_rate=float(d.get("cooling_rate", 0.995)),
            elite_size=int(d.get("elite_size", 8)),
            no_improve_restart=int(d.get("no_improve_restart", 80)),
            restart_mode=str(d.get("restart_mode", "hv")),
            destroy_operators=list(d.get("destroy_operators", cls().destroy_operators)),
            destroy_operator_weights={str(k): float(v) for k, v in op_weights.items()},
            polish=bool(d.get("polish", True)),
            seed=int(d.get("seed", 42)),
            repair_mode=str(d.get("repair_mode", "hybrid")),
            drl_repair_sample=bool(d.get("drl_repair_sample", False)),
            drl_repair_every=max(1, int(d.get("drl_repair_every", 10))),
            drl_accept_sample=bool(d.get("drl_accept_sample", False)),
            use_drl_accept=bool(d.get("use_drl_accept", True)),
            accept_fastpath_eps=float(d.get("accept_fastpath_eps", 0.005)),
            intensification_passes=int(d.get("intensification_passes", 3)),
            intensification_max_targets=int(d.get("intensification_max_targets", 20)),
            selection_mode=str(d.get("selection_mode", "hypervolume")),
        )


@dataclass
class LNSResult:
    best: ScheduleSolution
    init_objectives: Tuple[float, float, float]
    best_objectives: Tuple[float, float, float]
    elites: List[ScheduleSolution]
    elite_objectives: List[Tuple[float, float, float]]
    iterations: int = 0
    improvements: int = 0
    elapsed_sec: float = 0.0
    history: List[Dict] = field(default_factory=list)
    accept_count: int = 0
    reject_count: int = 0
    time_limit_reached: bool = False


def _accept_candidate(
    current_obj: Tuple[float, float, float],
    cand_obj: Tuple[float, float, float],
    init_obj: Tuple[float, float, float],
    config: LNSConfig,
    lns_policy=None,
    lns_env: Optional[LNSRepairEnv] = None,
    current_sol: Optional[ScheduleSolution] = None,
    candidate_sol: Optional[ScheduleSolution] = None,
    iter_idx: int = 0,
    rng: Optional[random.Random] = None,
    use_drl_repair: bool = False,
    reference_objectives: Optional[
        Tuple[float, float, float]
    ] = None,
) -> bool:
    eps = config.accept_fastpath_eps
    if (
        config.accept_mode == "hypervolume"
        and reference_objectives is not None
    ):
        current_hv = hv_single(current_obj, reference_objectives)
        candidate_hv = hv_single(cand_obj, reference_objectives)
        if candidate_hv > current_hv + eps:
            return True
        if iter_idx % 8 != 0:
            return False
    mo_pairwise = weighted_relative_reward(current_obj, cand_obj, config.weights)
    mo_total_cand = weighted_relative_total(cand_obj, init_obj, config.weights)
    mo_total_cur = weighted_relative_total(current_obj, init_obj, config.weights)

    if mo_pairwise > eps:
        return True
    if mo_pairwise < -eps or mo_total_cand > mo_total_cur + 1e-9:
        return False

    # DRL accept only when repair was heuristic (avoid accepting bad DRL repair)
    if (
        config.use_drl_accept
        and not use_drl_repair
        and lns_policy is not None
        and lns_env is not None
    ):
        if mo_total_cand > mo_total_cur + 1e-9 or mo_pairwise < -1e-9:
            return False

        sim_c = lns_env.evaluator.simulate(current_sol)
        lns_env.resume_state(current_sol, sim_c, set(), init_baseline=init_obj)
        lns_env.state.iter_idx = iter_idx
        g_cur = lns_env.build_graph_state()
        sim_n = lns_env.evaluator.simulate(candidate_sol)
        lns_env.resume_state(candidate_sol, sim_n, set(), init_baseline=init_obj)
        lns_env.state.iter_idx = iter_idx
        g_cand = lns_env.build_graph_state(candidate_obj=cand_obj)
        delta = (
            (cand_obj[0] - current_obj[0]) / (current_obj[0] + 1e-9),
            (cand_obj[1] - current_obj[1]) / (current_obj[1] + 1e-9),
            (cand_obj[2] - current_obj[2]) / (current_obj[2] + 1e-9),
        )
        device = lns_policy.cfg.device
        from env.lns_repair_env import LNSGraphState
        g_cur = LNSGraphState(
            feat_opes=g_cur.feat_opes.to(device),
            feat_mas=g_cur.feat_mas.to(device),
            ope_ma_adj=g_cur.ope_ma_adj.to(device),
            ope_pre_adj=g_cur.ope_pre_adj.to(device),
            eligible_mask=g_cur.eligible_mask,
            context=g_cur.context.to(device),
        )
        g_cand = LNSGraphState(
            feat_opes=g_cand.feat_opes.to(device),
            feat_mas=g_cand.feat_mas.to(device),
            ope_ma_adj=g_cand.ope_ma_adj.to(device),
            ope_pre_adj=g_cand.ope_pre_adj.to(device),
            eligible_mask=g_cand.eligible_mask,
            context=g_cand.context.to(device),
        )
        drl_ok = lns_policy.should_accept(g_cur, g_cand, delta, sample=config.drl_accept_sample)
        if not drl_ok:
            return False
        return mo_total_cand <= mo_total_cur + 1e-9 and mo_pairwise >= 0

    if config.accept_mode == "scalarized":
        return scalarized_score(cand_obj, config.weights) < scalarized_score(current_obj, config.weights)
    if config.accept_mode == "relative_improvement":
        return mo_pairwise > 0
    if config.accept_mode == "mo_total_vs_init":
        return mo_total_cand < mo_total_cur - 1e-9 or mo_pairwise > 0

    return mo_total_cand < mo_total_cur - 1e-9


def run_lns(
    instance: FJSPInstance,
    init_sol: ScheduleSolution,
    evaluator: FastScheduleEvaluator,
    config: Optional[LNSConfig] = None,
    pareto: Optional[ParetoArchive] = None,
    drl_env=None,
    drl_model=None,
    lns_policy=None,
    reference_objectives: Optional[Tuple[float, float, float]] = None,
) -> LNSResult:
    config = config or LNSConfig()
    rng = random.Random(config.seed)
    pareto = pareto or ParetoArchive(max_size=config.elite_size)
    lns_env = LNSRepairEnv(instance, weights=config.weights)

    sim0 = evaluator.simulate(init_sol)
    init_obj = (sim0.makespan, sim0.energy, sim0.penalty)
    init_sol.objectives = init_obj
    init_sol.dispatch_order = sim0.dispatch_order
    pareto.add(init_sol.copy(), init_obj)

    current = init_sol.copy()
    current_obj = init_obj
    best = init_sol.copy()
    best_obj = init_obj
    hv_best = init_sol.copy()
    hv_best_obj = init_obj
    hv_best_score = (
        hv_single(init_obj, reference_objectives)
        if reference_objectives is not None
        else None
    )

    improvements = 0
    accept_count = 0
    reject_count = 0
    start = time.time()
    deadline = start + max(0.0, float(config.time_limit_sec))
    iters = 0
    time_limit_reached = False
    no_improve = 0
    destroy_frac = config.destroy_fraction
    history: List[Dict] = []
    history_sample_sec = 10.0
    last_hist_t = -history_sample_sec

    def _record_best(elapsed: float, force: bool = False) -> None:
        nonlocal last_hist_t
        if force or (elapsed - last_hist_t) >= history_sample_sec - 1e-9:
            history.append({
                "t_sec": round(elapsed, 3),
                "mk": float(best_obj[0]),
                "en": float(best_obj[1]),
                "pen": float(best_obj[2]),
                "improvements": improvements,
                "iter": iters,
            })
            last_hist_t = elapsed

    def _consider_hv(
        sol: ScheduleSolution,
        obj: Tuple[float, float, float],
    ) -> None:
        nonlocal hv_best, hv_best_obj, hv_best_score
        if reference_objectives is None:
            return
        score = hv_single(obj, reference_objectives)
        if hv_best_score is None or score > hv_best_score + 1e-12:
            hv_best = sol.copy()
            hv_best_obj = obj
            hv_best_score = score

    def _best_archive_index() -> int:
        if reference_objectives is None or not pareto.objectives:
            idx, _ = pareto.best_scalarized(config.weights)
            return idx
        scores = [
            hv_single(obj, reference_objectives)
            for obj in pareto.objectives
        ]
        return max(range(len(scores)), key=scores.__getitem__)

    _record_best(0.0, force=True)

    while iters < config.max_iters:
        if time.time() >= deadline:
            time_limit_reached = True
            break
        iters += 1
        op_name = sample_destroy_operator(
            config.destroy_operators, rng, config.destroy_operator_weights or None
        )
        partial, destroyed = apply_destroy(
            op_name, current, instance, evaluator, destroy_frac, rng
        )
        use_drl_repair = (
            config.repair_mode in ("drl", "hybrid")
            and lns_policy is not None
            and (iters % config.drl_repair_every == 1 or config.repair_mode == "drl")
        )
        repair_mode_iter = config.repair_mode if use_drl_repair else "heuristic"
        candidate = repair_solution(
            partial,
            destroyed,
            instance,
            evaluator,
            config.weights,
            rng=rng,
            polish=config.polish,
            repair_mode=repair_mode_iter,
            drl_env=drl_env,
            drl_model=drl_model,
            lns_policy=lns_policy,
            init_baseline=init_obj,
            drl_flag_sample=config.drl_repair_sample,
        )
        cand_obj = candidate.objectives or evaluator.evaluate(candidate)
        candidate.objectives = cand_obj
        _consider_hv(candidate, cand_obj)

        accept = _accept_candidate(
            current_obj,
            cand_obj,
            init_obj,
            config,
            lns_policy=lns_policy,
            lns_env=lns_env,
            current_sol=current,
            candidate_sol=candidate,
            iter_idx=iters,
            rng=rng,
            use_drl_repair=use_drl_repair,
            reference_objectives=reference_objectives,
        )

        if accept:
            current = candidate
            current_obj = cand_obj
            improvements += 1
            no_improve = 0
            accept_count += 1
            destroy_frac = config.destroy_fraction
        else:
            no_improve += 1
            reject_count += 1

        pareto.add(candidate.copy(), cand_obj)
        if scalarized_score(cand_obj, config.weights) < scalarized_score(best_obj, config.weights):
            best = candidate.copy()
            best_obj = cand_obj
        elif mo_total_improved(cand_obj, init_obj, config.weights) and not mo_total_improved(best_obj, init_obj, config.weights):
            best = candidate.copy()
            best_obj = cand_obj

        _record_best(time.time() - start)

        if time.time() >= deadline:
            time_limit_reached = True
            break

        if no_improve > config.no_improve_restart and config.elite_size > 0 and pareto.solutions:
            idx = (
                rng.randrange(len(pareto.solutions))
                if (
                    reference_objectives is not None
                    and config.restart_mode == "random"
                )
                else _best_archive_index()
            )
            current = pareto.solutions[idx].copy()
            current_obj = pareto.objectives[idx]
            no_improve = 0
            destroy_frac = min(config.destroy_fraction_boost, config.destroy_fraction + 0.1)

    # Reserve time for serializing the incumbent instead of starting another
    # expensive intensification pass after the requested budget has elapsed.
    finalization_guard_sec = min(1.0, max(0.1, config.time_limit_sec * 0.05))
    can_finalize = time.time() < deadline - finalization_guard_sec
    if can_finalize:
        best = repair_ma_local_search(
            best,
            instance,
            evaluator,
            set(range(best.num_opes)),
            config.weights,
            passes=config.intensification_passes,
            max_targets=config.intensification_max_targets,
        )
        if config.polish and time.time() < deadline - finalization_guard_sec:
            for _ in range(2):
                best = polish_sequence_swaps(
                    best,
                    evaluator,
                    config.weights,
                    max_swaps=5,
                    rng=rng,
                )
                if time.time() >= deadline - finalization_guard_sec:
                    break
        sim_b = evaluator.simulate(best)
        best.dispatch_order = sim_b.dispatch_order
        best_obj = (sim_b.makespan, sim_b.energy, sim_b.penalty)
        best.objectives = best_obj
        _consider_hv(best, best_obj)

    if can_finalize and pareto.solutions:
        idx = _best_archive_index()
        if scalarized_score(pareto.objectives[idx], config.weights) < scalarized_score(best_obj, config.weights):
            best = pareto.solutions[idx].copy()
            best_obj = pareto.objectives[idx]
            best.objectives = best_obj
            sim_p = evaluator.simulate(best)
            best.dispatch_order = sim_p.dispatch_order

    if can_finalize and not mo_total_improved(best_obj, init_obj, config.weights):
        for sol, obj in zip(pareto.solutions, pareto.objectives):
            if weighted_relative_total(obj, init_obj, config.weights) < weighted_relative_total(best_obj, init_obj, config.weights):
                best = sol.copy()
                best_obj = obj
                best.objectives = obj
                sim_alt = evaluator.simulate(best)
                best.dispatch_order = sim_alt.dispatch_order

    if reference_objectives is not None:
        best_hv = hv_single(best_obj, reference_objectives)
        if hv_best_score is not None and hv_best_score > best_hv + 1e-12:
            best = hv_best.copy()
            best_obj = hv_best_obj
            best.objectives = best_obj
            sim_hv = evaluator.simulate(best)
            best.dispatch_order = sim_hv.dispatch_order

    pareto.add(best.copy(), best_obj)

    elites = [s.copy() for s in pareto.solutions[: config.elite_size]]
    elite_objs = list(pareto.objectives[: config.elite_size])
    if hv_best_score is not None:
        hv_key = (tuple(hv_best.machines), tuple(hv_best.sequence))
        elite_keys = {
            (tuple(sol.machines), tuple(sol.sequence))
            for sol in elites
        }
        if hv_key not in elite_keys:
            elites.append(hv_best.copy())
            elite_objs.append(hv_best_obj)

    elapsed = time.time() - start
    _record_best(elapsed, force=True)

    return LNSResult(
        best=best,
        init_objectives=init_obj,
        best_objectives=best_obj,
        elites=elites,
        elite_objectives=elite_objs,
        iterations=iters,
        improvements=improvements,
        elapsed_sec=elapsed,
        history=history,
        accept_count=accept_count,
        reject_count=reject_count,
        time_limit_reached=time_limit_reached,
    )
