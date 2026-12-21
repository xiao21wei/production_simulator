import collections
from ortools.sat.python import cp_model
import time
from code.utils import *


class Limiter(cp_model.CpSolverSolutionCallback):
    """Collect intermediate solutions (starts + machine choices) from CP-SAT."""

    def __init__(self, start_vars, selection):
        cp_model.CpSolverSolutionCallback.__init__(self)
        self._start_vars = list(start_vars)
        self._selection = selection
        self._solution_list = []

    def on_solution_callback(self) -> None:
        starts = [self.Value(v) for v in self._start_vars]
        machines = {}
        for key, alts in self._selection.items():
            for presence, machine, duration in alts:
                if presence is None or self.Value(presence):
                    machines[key] = (machine, duration)
                    break
        self._solution_list.append((starts, machines))

    def solution_list(self):
        return self._solution_list


class CPSATC:
    """CP-SAT solver with solution collection for JSP/FJSP."""

    def __init__(
        self,
        instance,
        time_limit,
        seed=42,
        deterministic_time_limit=None,
    ):
        self.instance = instance
        self.time_limit = time_limit
        self.seed = int(seed)
        self.deterministic_time_limit = (
            float(time_limit)
            if deterministic_time_limit is None
            else float(deterministic_time_limit)
        )
        self.model = cp_model.CpModel()
        self.solver = cp_model.CpSolver()
        self.status = None
        self._starts = {}
        self._ends = {}
        self._selection = {}
        self._start_var_list = []
        self._configure_deterministic_solver()

    def _configure_deterministic_solver(self):
        """Keep the CP-SAT search and stopping rule reproducible."""
        parameters = self.solver.parameters
        parameters.random_seed = self.seed
        parameters.num_search_workers = 1
        parameters.randomize_search = False
        parameters.random_branches_ratio = 0.0
        parameters.random_polarity_ratio = 0.0
        parameters.permute_variable_randomly = False
        parameters.search_random_variable_pool_size = 0
        parameters.clear_max_time_in_seconds()
        parameters.max_deterministic_time = self.deterministic_time_limit

    def _build_model(self):
        horizon = 0
        for job in self.instance.tasks:
            for alternatives in job:
                horizon += max(d for _, d in alternatives)

        machine_to_intervals = collections.defaultdict(list)
        self._start_var_list = []

        for job_id, job in enumerate(self.instance.tasks):
            for task_id, alternatives in enumerate(job):
                suffix = f"_{job_id}_{task_id}"
                start = self.model.NewIntVar(0, horizon, f"start{suffix}")
                end = self.model.NewIntVar(0, horizon, f"end{suffix}")

                if len(alternatives) == 1:
                    machine, duration = alternatives[0]
                    interval = self.model.NewIntervalVar(
                        start, duration, end, f"interval{suffix}")
                    machine_to_intervals[machine].append(interval)
                    self._selection[job_id, task_id] = [(None, machine, duration)]
                else:
                    durations = [d for _, d in alternatives]
                    duration_var = self.model.NewIntVar(
                        min(durations), max(durations), f"duration{suffix}")
                    self.model.NewIntervalVar(
                        start, duration_var, end, f"interval{suffix}")
                    alts = []
                    presences = []
                    for alt_id, (machine, duration) in enumerate(alternatives):
                        alt_suffix = f"{suffix}_a{alt_id}"
                        presence = self.model.NewBoolVar(f"presence{alt_suffix}")
                        alt_start = self.model.NewIntVar(
                            0, horizon, f"start{alt_suffix}")
                        alt_end = self.model.NewIntVar(
                            0, horizon, f"end{alt_suffix}")
                        alt_interval = self.model.NewOptionalIntervalVar(
                            alt_start, duration, alt_end, presence, f"interval{alt_suffix}")
                        presences.append(presence)
                        alts.append((presence, machine, duration))
                        self.model.Add(start == alt_start).OnlyEnforceIf(presence)
                        self.model.Add(duration_var == duration).OnlyEnforceIf(presence)
                        self.model.Add(end == alt_end).OnlyEnforceIf(presence)
                        machine_to_intervals[machine].append(alt_interval)
                    self.model.AddExactlyOne(presences)
                    self._selection[job_id, task_id] = alts

                self._starts[job_id, task_id] = start
                self._ends[job_id, task_id] = end
                self._start_var_list.append(start)

        for job_id, job in enumerate(self.instance.tasks):
            for task_id in range(len(job) - 1):
                self.model.Add(
                    self._ends[job_id, task_id] <= self._starts[job_id, task_id + 1])

        for machine in range(self.instance.num_machines):
            if machine_to_intervals[machine]:
                self.model.AddNoOverlap(machine_to_intervals[machine])

        makespan = self.model.NewIntVar(0, horizon, 'makespan')
        self.model.AddMaxEquality(
            makespan,
            [self._ends[job_id, len(job) - 1]
             for job_id, job in enumerate(self.instance.tasks)]
        )
        self.model.Minimize(makespan)
        return makespan

    def _schedule_from_snapshot(self, start_values, machine_map):
        schedule = {}
        idx = 0
        for job_id, job in enumerate(self.instance.tasks):
            for task_id in range(len(job)):
                start_time = start_values[idx]
                idx += 1
                machine, duration = machine_map[job_id, task_id]
                task = Task(start_time, job_id, task_id, duration, machine)
                schedule.setdefault(machine, []).append(task)

        for machine in schedule:
            schedule[machine].sort(key=lambda x: x.start_time)
        return schedule

    def solve(self):
        start_time_t = time.time()
        makespan = self._build_model()

        solver = self.solver
        limiter = Limiter(self._start_var_list, self._selection)
        status = solver.Solve(self.model, limiter)
        self.status = status

        if status not in [cp_model.OPTIMAL, cp_model.FEASIBLE]:
            return None, None, None, None, None, None

        schedules = [
            self._schedule_from_snapshot(starts, machines)
            for starts, machines in limiter.solution_list()
        ]

        final_machines = {}
        for key, alts in self._selection.items():
            for presence, machine, duration in alts:
                if presence is None or solver.Value(presence):
                    final_machines[key] = (machine, duration)
                    break
        final_schedule = self._schedule_from_snapshot(
            [solver.Value(v) for v in self._start_var_list], final_machines)
        schedules.append(final_schedule)
        schedules = sorted(
            {
                schedule_signature(candidate): candidate
                for candidate in schedules
                if candidate
            }.values(),
            key=lambda candidate: (
                schedule_makespan(candidate),
                schedule_signature(candidate),
            ),
        )
        schedule = canonical_schedule(schedules)
        makespan_value = solver.Value(makespan)
        cp_time = time.time() - start_time_t

        return schedule, makespan_value, solver, status, cp_time, schedules
