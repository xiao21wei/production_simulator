import numpy as np


class Task():
    """
    Represents a job task with timing and resource information.
    """

    def __init__(self, start_time: int, job_id: int, task_id: int, duration: int, machine: int):
        self.start_time = start_time
        self.job_id = job_id
        self.task_id = task_id
        self.duration = duration
        self.machine = machine
        self.end_time = start_time + duration

    def __repr__(self):
        return f"({self.start_time}, {self.job_id}, {self.task_id}, {self.duration})"


class Instance():
    """
    Scheduling instance (JSP or FJSP).
    Each operation is a list of (machine_id, processing_time) alternatives.
    """

    def __init__(self, name, num_jobs, num_machines, tasks, problem_type='fjsp'):
        self.name = name
        self.num_jobs = num_jobs
        self.num_machines = num_machines
        self.tasks = tasks
        self.problem_type = problem_type

    @property
    def is_fjsp(self):
        return self.problem_type == 'fjsp'

    def __str__(self):
        return f"{self.name}: {self.num_jobs} jobs, {self.num_machines} machines ({self.problem_type})"

    def __repr__(self):
        return self.__str__()


def flat_op_index(job_id, task_id, lengths_jobs):
    """Index of (job_id, task_id) in job-major operation order."""
    return sum(lengths_jobs[:job_id]) + task_id


def select_alternative(alternatives, alt_index):
    """Pick a machine alternative; clamp index to valid range."""
    return alternatives[alt_index % len(alternatives)]


def schedule_makespan(schedule):
    """Return the maximum completion time of a non-empty schedule."""
    if not schedule:
        return None
    return max(
        task.start_time + task.duration
        for tasks in schedule.values()
        for task in tasks
    )


def schedule_signature(schedule):
    """Return a stable, comparable representation of a complete schedule."""
    rows = []
    for machine_id in sorted(schedule):
        tasks = sorted(
            schedule[machine_id],
            key=lambda task: (
                task.job_id,
                task.task_id,
                task.start_time,
                task.duration,
                task.machine,
            ),
        )
        rows.extend(
            (
                task.job_id,
                task.task_id,
                task.machine,
                task.start_time,
                task.duration,
            )
            for task in tasks
        )
    return tuple(rows)


def canonical_schedule(schedules):
    """Deduplicate schedules and select by makespan then stable signature."""
    unique = {}
    for schedule in schedules:
        if schedule and schedule_makespan(schedule) is not None:
            unique.setdefault(schedule_signature(schedule), schedule)
    if not unique:
        return None
    return min(
        unique.values(),
        key=lambda schedule: (
            schedule_makespan(schedule),
            schedule_signature(schedule),
        ),
    )


def _parse_jsp_line(numbers):
    """Parse one JSP job line into operation alternatives."""
    job_tasks = []
    i = 0
    while i < len(numbers) and numbers[i] >= 0:
        machine, duration = numbers[i], numbers[i + 1]
        job_tasks.append([(machine, duration)])
        i += 2
    return job_tasks


def _parse_fjsp_line(numbers):
    """Parse one FJSP job line into operation alternatives."""
    idx = 0
    num_ops = numbers[idx]
    idx += 1
    job_tasks = []
    for _ in range(num_ops):
        num_alts = numbers[idx]
        idx += 1
        alternatives = []
        for _ in range(num_alts):
            machine, duration = numbers[idx], numbers[idx + 1]
            alternatives.append((machine, duration))
            idx += 2
        job_tasks.append(alternatives)
    return job_tasks


def load_instance(filename):
    """
    Load and parse a JSP or FJSP instance file.
    FJSP format (Brandimarte): first line has 3 integers; each job line starts
    with the number of operations, then for each operation the number of
    eligible machines and (machine, processing time) pairs.
    """
    with open(filename, 'r') as f:
        lines = [line.strip() for line in f if line.strip()
                 and not line.startswith('#')]

    header = list(map(int, lines[0].split()))
    is_fjsp = 'fjsp' in filename.lower() or len(header) >= 3

    if is_fjsp:
        num_jobs, num_machines = header[0], header[1]
        problem_type = 'fjsp'
        parse_line = _parse_fjsp_line
    else:
        num_jobs, num_machines = header[0], header[1]
        problem_type = 'jsp'
        parse_line = _parse_jsp_line

    tasks = []
    for line in lines[1:]:
        if len(tasks) >= num_jobs:
            break
        numbers = list(map(int, line.split()))
        job_tasks = parse_line(numbers)
        if job_tasks:
            tasks.append(job_tasks)

    machine_ids = [
        machine
        for job in tasks
        for alternatives in job
        for machine, _ in alternatives
    ]
    if machine_ids and min(machine_ids) >= 1:
        tasks = [
            [
                [(machine - 1, duration) for machine, duration in alternatives]
                for alternatives in job
            ]
            for job in tasks
        ]

    return Instance(filename, num_jobs, num_machines, tasks, problem_type=problem_type)
