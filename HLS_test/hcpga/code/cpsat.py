import collections
from ortools.sat.python import cp_model
import time
from code.utils import *


class CPSAT:
    """Solve JSP/FJSP using OR-Tools CP-SAT."""

    def __init__(self, instance, time_limit):
        self.instance = instance
        self.time_limit = time_limit
        self.model = cp_model.CpModel()
        self.solver = cp_model.CpSolver()
        self._starts = {}
        self._ends = {}
        self._selection = {}

    def _build_model(self):
        horizon = 0
        for job in self.instance.tasks:
            for alternatives in job:
                horizon += max(d for _, d in alternatives)

        machine_to_intervals = collections.defaultdict(list)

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

    def _extract_schedule(self, solver):
        schedule = {}
        for job_id, job in enumerate(self.instance.tasks):
            for task_id in range(len(job)):
                start_time = solver.Value(self._starts[job_id, task_id])
                machine, duration = None, None
                for presence, alt_machine, alt_duration in self._selection[job_id, task_id]:
                    if presence is None or solver.Value(presence):
                        machine, duration = alt_machine, alt_duration
                        break
                task = Task(start_time, job_id, task_id, duration, machine)
                schedule.setdefault(machine, []).append(task)

        for machine in schedule:
            schedule[machine].sort(key=lambda x: x.start_time)
        return schedule

    def solve(self):
        start_time_t = time.time()
        makespan = self._build_model()

        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = self.time_limit
        status = solver.Solve(self.model)

        if status not in [cp_model.OPTIMAL, cp_model.FEASIBLE]:
            print(f"No solution found. Status: {solver.StatusName(status)}")
            return None, None, solver, status, None

        schedule = self._extract_schedule(solver)
        makespan_value = solver.Value(makespan)
        cp_time = time.time() - start_time_t
        return schedule, makespan_value, solver, status, cp_time
