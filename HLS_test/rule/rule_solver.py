"""Standalone solver for six priority dispatching rules for FJSP.

Rules are the six combinations implemented in ``Experiment.cpp``:

    FIFO_EET, FIFO_SPT, MOPNR_EET, MOPNR_SPT, MWKR_EET, MWKR_SPT

This file is a self-contained Python implementation suitable for deployment as
a CLI or HTTP service.  The scheduling objective is makespan.
"""

import argparse
import json
import sys


RULE_NAMES = [
    "FIFO_EET",
    "FIFO_SPT",
    "MOPNR_EET",
    "MOPNR_SPT",
    "MWKR_EET",
    "MWKR_SPT",
]


class FJSPInstance(object):
    def __init__(self, jobs, machine_count):
        self.jobs = jobs
        self.job_count = len(jobs)
        self.machine_count = machine_count
        self.total_operations = sum(len(job) for job in jobs)

    @classmethod
    def from_text(cls, text):
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if not lines:
            raise ValueError("Empty FJSP instance")

        header = lines[0].split()
        if len(header) < 2:
            raise ValueError("Invalid FJSP header")
        job_count = int(header[0])
        machine_count = int(header[1])

        if len(lines) - 1 < job_count:
            raise ValueError("Not enough job lines in FJSP instance")

        jobs = []
        for line in lines[1 : 1 + job_count]:
            tokens = [int(value) for value in line.split()]
            if not tokens:
                raise ValueError("Empty job line")
            operation_count = tokens[0]
            position = 1
            operations = []
            for _ in range(operation_count):
                if position >= len(tokens):
                    raise ValueError("Malformed operation data")
                option_count = tokens[position]
                position += 1
                options = []
                for _ in range(option_count):
                    if position + 1 >= len(tokens):
                        raise ValueError("Malformed machine/processing-time pair")
                    machine = tokens[position]
                    processing_time = tokens[position + 1]
                    position += 2
                    # Normalize to zero-based machine ids.
                    options.append((machine - 1, processing_time))
                operations.append(options)
            if position != len(tokens):
                raise ValueError("Unexpected trailing data in job line")
            jobs.append(operations)

        return cls(jobs, machine_count)


class ScheduleBuilder(object):
    def __init__(self, instance):
        self.instance = instance
        self.machine_count = instance.machine_count
        self.job_count = len(instance.jobs)
        self.next_operation = [0] * self.job_count
        self.job_ready_time = [0] * self.job_count
        self.machine_ready_time = [0] * self.machine_count
        self.operations = []
        self.global_operation_id = 0

    def remaining_operations(self, job_id):
        return len(self.instance.jobs[job_id]) - self.next_operation[job_id]

    def remaining_work(self, job_id):
        total = 0
        for operation in self.instance.jobs[job_id][self.next_operation[job_id] :]:
            if operation:
                total += sum(
                    processing_time for _, processing_time in operation
                ) / len(operation)
        return total

    def select_job(self, job_rule):
        candidates = [
            job_id
            for job_id in range(self.job_count)
            if self.remaining_operations(job_id) > 0
        ]
        if not candidates:
            return None

        if job_rule == "FIFO":
            return min(candidates, key=lambda j: (self.job_ready_time[j], j))
        if job_rule == "MOPNR":
            return min(
                candidates,
                key=lambda j: (-self.remaining_operations(j), j),
            )
        if job_rule == "MWKR":
            return min(
                candidates,
                key=lambda j: (-self.remaining_work(j), j),
            )
        raise ValueError("Unknown job rule: %s" % job_rule)

    def select_machine(self, job_id, machine_rule):
        operation = self.instance.jobs[job_id][self.next_operation[job_id]]
        if machine_rule == "EET":
            return min(
                operation,
                key=lambda option: (
                    max(self.job_ready_time[job_id], self.machine_ready_time[option[0]])
                    + option[1],
                    option[0],
                ),
            )
        if machine_rule == "SPT":
            return min(
                operation,
                key=lambda option: (
                    option[1],
                    max(self.job_ready_time[job_id], self.machine_ready_time[option[0]])
                    + option[1],
                    option[0],
                ),
            )
        raise ValueError("Unknown machine rule: %s" % machine_rule)

    def schedule_one_operation(self, job_rule, machine_rule):
        job_id = self.select_job(job_rule)
        if job_id is None:
            return False
        machine_id, processing_time = self.select_machine(job_id, machine_rule)
        start = max(self.job_ready_time[job_id], self.machine_ready_time[machine_id])
        end = start + processing_time
        self.operations.append(
            {
                "operation": self.global_operation_id,
                "job": job_id,
                "operation_in_job": self.next_operation[job_id],
                "machine": machine_id,
                "start": start,
                "end": end,
            }
        )
        self.global_operation_id += 1
        self.job_ready_time[job_id] = end
        self.machine_ready_time[machine_id] = end
        self.next_operation[job_id] += 1
        return True

    def run(self, job_rule, machine_rule):
        while self.schedule_one_operation(job_rule, machine_rule):
            pass
        return self.operations


def solve(instance_text, rule="FIFO_EET"):
    """Solve an FJSP instance with one of the six dispatching rules."""
    if rule not in RULE_NAMES:
        raise ValueError(
            "Unknown rule %s. Supported rules: %s" % (rule, ", ".join(RULE_NAMES))
        )

    instance = FJSPInstance.from_text(instance_text)
    job_rule, machine_rule = rule.split("_")
    builder = ScheduleBuilder(instance)
    schedule = builder.run(job_rule, machine_rule)
    makespan = max((item["end"] for item in schedule), default=0)

    return {
        "rule": rule,
        "job_rule": job_rule,
        "machine_rule": machine_rule,
        "objective": "makespan",
        "makespan": makespan,
        "num_jobs": instance.job_count,
        "num_machines": instance.machine_count,
        "num_operations": instance.total_operations,
        "schedule": schedule,
    }


def solve_all(instance_text):
    """Return the six rules and their makespan values."""
    return {
        "objective": "makespan",
        "results": {rule: solve(instance_text, rule) for rule in RULE_NAMES}
    }


def solve_file(path, rule=None):
    with open(path, "r", encoding="utf-8") as input_file:
        text = input_file.read()
    if rule:
        return solve(text, rule)
    return solve_all(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Solve FJSP with priority dispatching rules"
    )
    parser.add_argument("instance", help="Path to an FJSP instance file")
    parser.add_argument(
        "--rule",
        default=None,
        choices=RULE_NAMES,
        help="Rule to run; omit to run all six",
    )
    args = parser.parse_args()
    result = solve_file(args.instance, args.rule)
    print(json.dumps(result, ensure_ascii=False, indent=2))
