from typing import Dict, List

import numpy as np
from scheduling_environment.job import Job
from scheduling_environment.machine import Machine
from scheduling_environment.operation import Operation


class JobShop:
    def __init__(self) -> None:
        self._nr_of_jobs = 0
        self._nr_of_machines = 0
        self._jobs: List[Job] = []
        self._operations: List[Operation] = []
        self._machines: List[Machine] = []
        self._precedence_relations_jobs: Dict[int, List[int]] = {}
        self._precedence_relations_operations: Dict[int, List[int]] = {}
        self._sequence_dependent_setup_times: List = []
        self._operations_to_be_scheduled: List[Operation] = []
        self._operations_available_for_scheduling: List[Operation] = []
        self._scheduled_operations: List[Operation] = []
        self._name: str = ""
        # Additional data for multi-objective optimization
        self._job_due_times: np.ndarray = None
        self._job_earliness_costs: np.ndarray = None
        self._job_tardiness_costs: np.ndarray = None
        self._processing_energy: np.ndarray = None
        self._transport_time_matrix: np.ndarray = None
        self._transport_energy_matrix: np.ndarray = None

    def reset(self):
        self._scheduled_operations = []

        self._operations_to_be_scheduled = [operation for operation in self._operations]

        for machine in self._machines:
            machine.reset()

        for operation in self._operations:
            operation.reset()

    def __str__(self):
        return f"Instance {self._name}, {self.nr_of_jobs} jobs, {len(self.operations)} operations, {len(self.machines)} machines"

    def set_nr_of_jobs(self, nr_of_jobs: int) -> None:
        """Set the number of jobs."""
        self._nr_of_jobs = nr_of_jobs

    def set_nr_of_machines(self, nr_of_machines: int) -> None:
        """Set the number of jobs."""
        self._nr_of_machines = nr_of_machines

    def add_operation(self, operation) -> None:
        """Add an operation to the environment."""
        self._operations_to_be_scheduled.append(operation)
        self._operations.append(operation)

    def add_machine(self, machine) -> None:
        """Add a machine to the environment."""
        self._machines.append(machine)

    def add_job(self, job) -> None:
        """Add a job to the environment."""
        self._jobs.append(job)

    def add_precedence_relations_jobs(
        self, precedence_relations_jobs: Dict[int, List[int]]
    ) -> None:
        """Add precedence relations between jobs --> applicable for assembly scheduling problems."""
        self._precedence_relations_jobs = precedence_relations_jobs

    def add_precedence_relations_operations(
        self, precedence_relations_operations: Dict[int, List[int]]
    ) -> None:
        """Add precedence relations between operations."""
        self._precedence_relations_operations = precedence_relations_operations

    def add_sequence_dependent_setup_times(
        self, sequence_dependent_setup_times: List
    ) -> None:
        """Add sequence dependent setup times."""
        self._sequence_dependent_setup_times = sequence_dependent_setup_times

    def set_operations_available_for_scheduling(
        self, operations_available_for_scheduling: List
    ) -> None:
        """Set the operations that are available for scheduling."""
        self._operations_available_for_scheduling = operations_available_for_scheduling

    def get_job(self, job_id):
        """Return operation object with operation id."""
        return next((job for job in self.jobs if job.job_id == job_id), None)

    def get_operation(self, operation_id):
        """Return operation object with operation id."""
        return next(
            (
                operation
                for operation in self.operations
                if operation.operation_id == operation_id
            ),
            None,
        )

    def get_machine(self, machine_id):
        """Return machine object with machine id."""
        for machine in self._machines:
            if machine.machine_id == machine_id:
                return machine

    def set_max_duration(self, max_duration: int) -> None:
        """Set the max duration of the operations."""
        self._max_duration = max_duration

    def set_additional_data(self, add_data: dict) -> None:
        """Set additional data from ADD files for multi-objective optimization.
        
        :param add_data: dictionary containing:
            - job_due_times: [n_j] array of due times
            - job_earliness_costs: [n_j] array of earliness costs
            - job_tardiness_costs: [n_j] array of tardiness costs
            - processing_energy: [n_ops, n_m] array of processing energy
            - transport_time_matrix: [n_m, n_m] array of transport times
            - transport_energy_matrix: [n_m, n_m] array of transport energies
        """
        if add_data is not None:
            if 'job_due_times' in add_data and add_data['job_due_times'] is not None:
                self._job_due_times = add_data['job_due_times']
            if 'job_earliness_costs' in add_data and add_data['job_earliness_costs'] is not None:
                self._job_earliness_costs = add_data['job_earliness_costs']
            if 'job_tardiness_costs' in add_data and add_data['job_tardiness_costs'] is not None:
                self._job_tardiness_costs = add_data['job_tardiness_costs']
            if 'processing_energy' in add_data and add_data['processing_energy'] is not None:
                self._processing_energy = add_data['processing_energy']
            if 'transport_time_matrix' in add_data and add_data['transport_time_matrix'] is not None:
                self._transport_time_matrix = add_data['transport_time_matrix']
            if 'transport_energy_matrix' in add_data and add_data['transport_energy_matrix'] is not None:
                self._transport_energy_matrix = add_data['transport_energy_matrix']

    @property
    def max_duration(self) -> int:
        """Return the max duration of the operations."""
        return self._max_duration

    @property
    def jobs(self) -> List[Job]:
        """Return all the jobs."""
        return self._jobs

    @property
    def nr_of_jobs(self) -> int:
        """Return the number of jobs."""
        return self._nr_of_jobs

    @property
    def operations(self) -> List[Operation]:
        """Return all the operations."""
        return self._operations

    @property
    def nr_of_operations(self) -> int:
        """Return the number of jobs."""
        return len(self._operations)

    @property
    def machines(self) -> List[Machine]:
        """Return all the machines"""
        return self._machines

    @property
    def nr_of_machines(self) -> int:
        """Return the number of jobs."""
        return self._nr_of_machines

    @property
    def operations_to_be_scheduled(self) -> List[Operation]:
        """Return all the operations to be schedule"""
        return self._operations_to_be_scheduled

    @property
    def operations_available_for_scheduling(self) -> List[Operation]:
        """Return all the operations that are available for scheduling"""
        return self._operations_available_for_scheduling

    @property
    def scheduled_operations(self) -> List[Operation]:
        """Return all the operations that are scheduled"""
        return self._scheduled_operations

    @property
    def precedence_relations_operations(self) -> Dict[int, List[int]]:
        """Return the precedence relations between operations."""
        return self._precedence_relations_operations

    @property
    def precedence_relations_jobs(self) -> Dict[int, List[int]]:
        """Return the precedence relations between operations."""
        return self._precedence_relations_jobs

    @property
    def instance_name(self) -> str:
        """Return the name of the instance."""
        return self._name

    @property
    def makespan(self) -> float:
        """Return the total makespan needed to complete all operations."""
        return max(
            [
                operation.scheduled_end_time
                for machine in self.machines
                for operation in machine.scheduled_operations
            ]
        )

    @property
    def total_workload(self) -> float:
        """Return the total workload (sum of processing times of all scheduled operations)"""
        return sum(
            [
                operation.scheduled_duration
                for machine in self.machines
                for operation in machine.scheduled_operations
            ]
        )

    @property
    def max_workload(self) -> float:
        """Return the max workload of machines (sum of processing times of all scheduled operations on a machine)"""
        return max(
            sum(op.scheduled_duration for op in machine.scheduled_operations)
            for machine in self.machines
        )

    @property
    def average_workload(self) -> float:
        """Return the max workload of machines (sum of processing times of all scheduled operations on a machine)"""
        return np.mean(
            [
                sum(op.scheduled_duration for op in machine.scheduled_operations)
                for machine in self.machines
            ]
        )

    @property
    def balanced_workload(self) -> float:
        """Return the max workload of machines (sum of processing times of all scheduled operations on a machine)"""
        return max(
            sum(op.scheduled_duration for op in machine.scheduled_operations)
            for machine in self.machines
        ) - min(
            sum(op.scheduled_duration for op in machine.scheduled_operations)
            for machine in self.machines
        )

    @property
    def average_flowtime(self) -> float:
        total_flowtime = 0
        for job in self._jobs:
            total_flowtime += job.flow_time
        return total_flowtime / self._nr_of_jobs

    @property
    def max_flowtime(self) -> float:
        max_flowtime = 0
        for job in self._jobs:
            flow_time = job.flow_time
            if flow_time > max_flowtime:
                max_flowtime = flow_time
        return max_flowtime

    def total_tardiness(self, deadline_alpha=0.5) -> float:
        total_tardiness = 0
        for job in self._jobs:
            job_min_processing_times = 0
            for operation in job.operations:
                job_min_processing_times += min(operation.processing_times.values())
            job_completion_time = max(
                operation.scheduled_end_time for operation in job.operations
            )
            tardiness = max(
                0, job_completion_time - job_min_processing_times * (1 + deadline_alpha)
            )
            total_tardiness += tardiness
        return total_tardiness

    def total_earliness(self, deadline_alpha=0.5) -> float:
        total_earliness = 0
        for job in self._jobs:
            job_min_processing_times = 0
            for operation in job.operations:
                job_min_processing_times += min(operation.processing_times.values())
            job_completion_time = max(
                operation.scheduled_end_time for operation in job.operations
            )
            deadline = job_min_processing_times * (1 + deadline_alpha)
            earliness = max(0, deadline - job_completion_time)
            total_earliness += earliness
        return total_earliness

    def total_costs(self) -> float:
        return sum(
            self.max_duration - op.scheduled_duration
            for op in self.scheduled_operations
        )

    def earliness_tardiness_cost(self, deadline_alpha=0.5) -> float:
        """
        Compute earliness-tardiness cost for each job.
        Cost = weight * (earliness * earliness_cost + tardiness * tardiness_cost)
        Uses ADD data if available, otherwise falls back to simplified calculation.
        """
        total_cost = 0.0
        for job in self._jobs:
            job_id = job.job_id
            job_completion_time = max(
                operation.scheduled_end_time for operation in job.operations
            )
            
            # Use ADD data if available
            if (self._job_due_times is not None and 
                self._job_earliness_costs is not None and 
                self._job_tardiness_costs is not None):
                due_time = self._job_due_times[job_id]
                e_cost = self._job_earliness_costs[job_id]
                t_cost = self._job_tardiness_costs[job_id]
            else:
                # Fallback to simplified calculation
                job_min_processing_times = sum(
                    min(op.processing_times.values()) for op in job.operations
                )
                due_time = job_min_processing_times * (1 + deadline_alpha)
                e_cost = 1.0
                t_cost = 1.0
            
            earliness = max(0, due_time - job_completion_time)
            tardiness = max(0, job_completion_time - due_time)
            total_cost += earliness * e_cost + tardiness * t_cost
        return total_cost

    @property
    def energy_consumption(self) -> float:
        """
        Compute total energy consumption.
        Uses ADD data (processing_energy) if available, otherwise falls back to processing time sum.
        """
        total_energy = 0.0
        for operation in self._scheduled_operations:
            if self._processing_energy is not None:
                # Use real energy data from ADD file
                op_idx = operation.operation_id
                machine_id = operation.scheduled_machine
                total_energy += self._processing_energy[op_idx, machine_id]
            else:
                # Fallback: use processing time as proxy
                total_energy += operation.scheduled_duration
        return total_energy

    def schedule_operation_with_backfilling(
        self, operation: Operation, machine_id, duration
    ) -> None:
        """Schedule an operation"""
        if operation not in self.operations_available_for_scheduling:
            raise ValueError(
                f"Operation {operation.operation_id} is not available for scheduling"
            )
        machine = self.get_machine(machine_id)
        if not machine:
            raise ValueError(f"Invalid machine ID {machine_id}")
        self.schedule_operation_on_machine_backfilling(operation, machine_id, duration)
        self.mark_operation_as_scheduled(operation)

    def unschedule_operation(self, operation: Operation) -> None:
        """Unschedule an operation"""
        machine = self.get_machine(operation.scheduled_machine)
        machine.unschedule_operation(operation)
        self.mark_operation_as_available(operation)

    def schedule_operation_on_machine_backfilling(
        self, operation: Operation, machine_id, duration
    ) -> None:
        """Schedule an operation on a specific machine."""
        machine = self.get_machine(machine_id)
        if machine is None:
            raise ValueError(f"Invalid machine ID {machine_id}")

        machine.add_operation_to_schedule_backfilling(
            operation, duration, self._sequence_dependent_setup_times
        )

    def mark_operation_as_scheduled(self, operation: Operation) -> None:
        """Mark an operation as scheduled."""
        if operation not in self.operations_available_for_scheduling:
            raise ValueError(
                f"Operation {operation.operation_id} is not available for scheduling"
            )
        self.operations_available_for_scheduling.remove(operation)
        self.scheduled_operations.append(operation)
        self.operations_to_be_scheduled.remove(operation)

    def mark_operation_as_available(self, operation: Operation) -> None:
        """Mark an operation as available for scheduling."""
        if operation not in self.scheduled_operations:
            raise ValueError(f"Operation {operation.operation_id} is not scheduled")
        self.scheduled_operations.remove(operation)
        self.operations_available_for_scheduling.append(operation)
        self.operations_to_be_scheduled.append(operation)
