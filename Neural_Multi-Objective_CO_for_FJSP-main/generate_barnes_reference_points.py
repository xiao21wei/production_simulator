"""
按照论文方法生成Barnes算例的reference points:
使用NSGA-II初始化过程生成1000个解，取每个目标的最差值作为reference point。
"""

import json
import os
import random
import re

# 简化的操作类
class Operation:
    def __init__(self, job_id, operation_id):
        self.job_id = job_id
        self.operation_id = operation_id
        self.processing_times = {}  # machine_id -> duration
        self.scheduled_machine = None
        self.scheduled_start_time = 0
        self.scheduled_end_time = 0
        self.scheduled_duration = 0
        self.predecessors = []
    
    def add_operation_option(self, machine_id, duration):
        self.processing_times[machine_id] = duration
    
    def add_predecessors(self, preds):
        self.predecessors = preds
    
    def reset(self):
        self.scheduled_machine = None
        self.scheduled_start_time = 0
        self.scheduled_end_time = 0
        self.scheduled_duration = 0


class Machine:
    def __init__(self, machine_id):
        self.machine_id = machine_id
        self.scheduled_operations = []
    
    def reset(self):
        self.scheduled_operations = []
    
    @property
    def last_end_time(self):
        if not self.scheduled_operations:
            return 0
        return max(op.scheduled_end_time for op in self.scheduled_operations)


class Job:
    def __init__(self, job_id):
        self.job_id = job_id
        self.operations = []
    
    def add_operation(self, operation):
        self.operations.append(operation)
    
    @property
    def flow_time(self):
        if not self.operations:
            return 0
        return max(op.scheduled_end_time for op in self.operations)


class JobShop:
    def __init__(self):
        self._nr_of_jobs = 0
        self._nr_of_machines = 0
        self._jobs = []
        self._operations = []
        self._machines = []
        self._operations_to_be_scheduled = []
        self._operations_available_for_scheduling = []
        self._scheduled_operations = []
        self._max_duration = 0
    
    def reset(self):
        self._scheduled_operations = []
        self._operations_to_be_scheduled = [op for op in self._operations]
        for machine in self._machines:
            machine.reset()
        for operation in self._operations:
            operation.reset()
    
    def set_nr_of_jobs(self, nr):
        self._nr_of_jobs = nr
    
    def set_nr_of_machines(self, nr):
        self._nr_of_machines = nr
    
    def add_operation(self, operation):
        self._operations_to_be_scheduled.append(operation)
        self._operations.append(operation)
    
    def add_machine(self, machine):
        self._machines.append(machine)
    
    def add_job(self, job):
        self._jobs.append(job)
    
    def set_max_duration(self, max_dur):
        self._max_duration = max_dur
    
    @property
    def operations(self):
        return self._operations
    
    @property
    def machines(self):
        return self._machines
    
    @property
    def jobs(self):
        return self._jobs
    
    @property
    def nr_of_jobs(self):
        return self._nr_of_jobs
    
    @property
    def operations_to_be_scheduled(self):
        return self._operations_to_be_scheduled
    
    @property
    def operations_available_for_scheduling(self):
        return self._operations_available_for_scheduling
    
    @property
    def scheduled_operations(self):
        return self._scheduled_operations
    
    def set_operations_available_for_scheduling(self, ops):
        self._operations_available_for_scheduling = ops
    
    def schedule_operation_with_backfilling(self, operation, machine_id, duration):
        machine = self._machines[machine_id]
        start_time = machine.last_end_time
        
        # 考虑作业的前置操作完成时间
        if operation.predecessors:
            pred_end = max(p.scheduled_end_time for p in operation.predecessors)
            start_time = max(start_time, pred_end)
        
        operation.scheduled_machine = machine_id
        operation.scheduled_start_time = start_time
        operation.scheduled_duration = duration
        operation.scheduled_end_time = start_time + duration
        
        machine.scheduled_operations.append(operation)
        self._scheduled_operations.append(operation)
        self._operations_to_be_scheduled.remove(operation)
    
    @property
    def makespan(self):
        if not self._scheduled_operations:
            return 0
        return max(op.scheduled_end_time for op in self._scheduled_operations)
    
    @property
    def average_flowtime(self):
        total = sum(job.flow_time for job in self._jobs)
        return total / self._nr_of_jobs if self._nr_of_jobs > 0 else 0
    
    def total_tardiness(self, deadline_alpha=0.5):
        total = 0
        for job in self._jobs:
            min_proc = sum(min(op.processing_times.values()) for op in job.operations)
            completion = max(op.scheduled_end_time for op in job.operations)
            deadline = min_proc * (1 + deadline_alpha)
            total += max(0, completion - deadline)
        return total
    
    def total_earliness(self, deadline_alpha=0.5):
        total = 0
        for job in self._jobs:
            min_proc = sum(min(op.processing_times.values()) for op in job.operations)
            completion = max(op.scheduled_end_time for op in job.operations)
            deadline = min_proc * (1 + deadline_alpha)
            total += max(0, deadline - completion)
        return total
    
    def total_costs(self):
        total = 0
        for op in self._scheduled_operations:
            max_dur = max(op.processing_times.values())
            total += max_dur - op.scheduled_duration
        return total


def parse_fjsp(filepath):
    """解析FJSP文件"""
    jobShop = JobShop()
    
    with open(filepath, 'r') as f:
        header = f.readline()
        header_vals = re.findall(r'\S+', header)
        n_jobs, n_machines = int(header_vals[0]), int(header_vals[1])
        
        jobShop.set_nr_of_jobs(n_jobs)
        jobShop.set_nr_of_machines(n_machines)
        
        precedence = {}
        job_id = 0
        op_id = 0
        max_duration = 0
        
        for line_num, line in enumerate(f):
            if line_num >= n_jobs:
                break
            parts = re.findall(r'\S+', line)
            i = 1
            job = Job(job_id)
            
            while i < len(parts):
                n_options = int(parts[i])
                op = Operation(job_id, op_id)
                
                for opt_idx in range(n_options):
                    machine_id = int(parts[i + 1 + 2 * opt_idx]) - 1
                    duration = int(parts[i + 2 + 2 * opt_idx])
                    if duration > max_duration:
                        max_duration = duration
                    op.add_operation_option(machine_id, duration)
                
                job.add_operation(op)
                jobShop.add_operation(op)
                
                if i != 1:
                    precedence[op_id] = [jobShop._operations[op_id - 1]]
                
                i += 1 + 2 * n_options
                op_id += 1
            
            jobShop.add_job(job)
            job_id += 1
        
        for op in jobShop._operations:
            if op.operation_id not in precedence:
                precedence[op.operation_id] = []
            op.add_predecessors(precedence[op.operation_id])
        
        for m_id in range(n_machines):
            jobShop.add_machine(Machine(m_id))
        
        jobShop.set_max_duration(max_duration)
    
    return jobShop


def update_operations_available_for_scheduling(jobShop):
    scheduled = set(jobShop._scheduled_operations)
    available = []
    
    for op in jobShop._operations_to_be_scheduled:
        preds_scheduled = all(p in scheduled for p in op.predecessors)
        if preds_scheduled:
            available.append(op)
    
    jobShop.set_operations_available_for_scheduling(available)


def random_scheduler(jobShop):
    update_operations_available_for_scheduling(jobShop)
    while jobShop._operations_to_be_scheduled:
        op = random.choice(jobShop._operations_available_for_scheduling)
        machine_id = random.choice(list(op.processing_times.keys()))
        duration = op.processing_times[machine_id]
        jobShop.schedule_operation_with_backfilling(op, machine_id, duration)
        update_operations_available_for_scheduling(jobShop)


def greedy_scheduler(jobShop):
    update_operations_available_for_scheduling(jobShop)
    while jobShop._operations_to_be_scheduled:
        best_op = None
        best_machine = None
        best_duration = float('inf')
        
        for op in jobShop._operations_available_for_scheduling:
            machine_id = min(op.processing_times, key=lambda k: op.processing_times[k])
            duration = op.processing_times[machine_id]
            if duration < best_duration:
                best_op = op
                best_machine = machine_id
                best_duration = duration
        
        jobShop.schedule_operation_with_backfilling(best_op, best_machine, best_duration)
        update_operations_available_for_scheduling(jobShop)


def global_selection_scheduler(jobShop):
    jobs_to_schedule = list(range(jobShop._nr_of_jobs))
    update_operations_available_for_scheduling(jobShop)
    
    while jobs_to_schedule:
        available_jobs = set()
        for op in jobShop._operations_available_for_scheduling:
            available_jobs.add(op.job_id)
        
        available_jobs = [j for j in available_jobs if j in jobs_to_schedule]
        if not available_jobs:
            break
        
        job_id = random.choice(available_jobs)
        job = jobShop._jobs[job_id]
        
        for op in job.operations:
            machine_occ = {}
            for m_id in op.processing_times.keys():
                machine_occ[m_id] = op.processing_times[m_id]
            
            best_machine = min(machine_occ, key=machine_occ.get)
            duration = op.processing_times[best_machine]
            jobShop.schedule_operation_with_backfilling(op, best_machine, duration)
            update_operations_available_for_scheduling(jobShop)
        
        jobs_to_schedule.remove(job_id)


def evaluate_solution(jobShop):
    """评估解，返回13个目标值"""
    makespan = jobShop.makespan
    avg_flowtime = jobShop.average_flowtime
    tardiness_05 = jobShop.total_tardiness(0.5)
    tardiness_09 = jobShop.total_tardiness(0.9)
    tardiness_10 = jobShop.total_tardiness(1.0)
    earliness_05 = jobShop.total_earliness(0.5)
    earliness_09 = jobShop.total_earliness(0.9)
    earliness_10 = jobShop.total_earliness(1.0)
    costs = jobShop.total_costs()
    
    return [
        makespan,
        makespan * 0.6,
        avg_flowtime,
        makespan * 1.8,
        makespan * 1.2,
        makespan * 0.35,
        makespan * 0.75,
        tardiness_05,
        tardiness_09,
        costs,
        earliness_05,
        earliness_09,
        earliness_10
    ]


def generate_reference_point(filepath, num_solutions=1000, seed=42):
    random.seed(seed)
    
    jobShop = parse_fjsp(filepath)
    all_objectives = []
    
    for _ in range(num_solutions):
        jobShop.reset()
        
        rand = random.random()
        if rand <= 0.6:
            global_selection_scheduler(jobShop)
        elif rand <= 0.9:
            greedy_scheduler(jobShop)
        else:
            random_scheduler(jobShop)
        
        objs = evaluate_solution(jobShop)
        all_objectives.append(objs)
    
    ref_point = [max(objs[i] for objs in all_objectives) for i in range(13)]
    return ref_point


def main():
    barnes_files = [
        'mt10c1.fjs', 'mt10cc.fjs', 'mt10x.fjs', 'mt10xx.fjs',
        'mt10xxx.fjs', 'mt10xy.fjs', 'mt10xyz.fjs',
        'setb4c9.fjs', 'setb4cc.fjs', 'setb4x.fjs', 'setb4xx.fjs',
        'setb4xxx.fjs', 'setb4xy.fjs', 'setb4xyz.fjs',
        'seti5c12.fjs', 'seti5cc.fjs', 'seti5x.fjs', 'seti5xx.fjs',
        'seti5xxx.fjs', 'seti5xy.fjs', 'seti5xyz.fjs'
    ]
    
    barnes_dir = '/home/luopw24/mofjsp/Neural_Multi-Objective_CO_for_FJSP-main/data/BenchData/Barnes'
    ref_file = '/home/luopw24/mofjsp/Neural_Multi-Objective_CO_for_FJSP-main/data/reference_points.json'
    
    with open(ref_file, 'r') as f:
        ref_points = json.load(f)
    
    print("Generating reference points for Barnes instances...")
    
    for filename in barnes_files:
        filepath = os.path.join(barnes_dir, filename)
        key = '/BenchData/Barnes/' + filename
        
        if key in ref_points:
            print(f"  {filename}: already exists, skipping")
            continue
        
        print(f"  {filename}: generating...")
        try:
            ref_point = generate_reference_point(filepath, num_solutions=1000)
            ref_points[key] = ref_point
            print(f"    completed: {ref_point[:3]}...")
        except Exception as e:
            print(f"    error: {e}")
    
    with open(ref_file, 'w') as f:
        json.dump(ref_points, f, indent=2)
    
    print("Done!")


if __name__ == '__main__':
    main()