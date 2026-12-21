import collections
import random
from inspyred import ec
import time
import tracemalloc
from code.utils import *


class GA():
    """
    Genetic algorithm for JSP/FJSP.
    Chromosome = OS (operation sequence) + MS (machine assignment), each of length num_tasks.
    """

    def __init__(self, instance, seed, hybrid):
        self.instance = instance
        self.prng = random.Random(seed)
        self.hybrid = hybrid

        self.lengths_jobs = [len(job) for job in self.instance.tasks]
        self.num_tasks = sum(self.lengths_jobs)

        self.best_schedule = None
        self.best_makespan = float('inf')
        self.max_time = 60
        self.history = []
        self.history_best = []

    def _split_chromosome(self, chromosome):
        os_part = chromosome[:self.num_tasks]
        ms_part = chromosome[self.num_tasks:]
        return os_part, ms_part

    def _merge_chromosome(self, os_part, ms_part):
        return os_part + ms_part

    def _random_ms_gene(self, job_id, task_id):
        return self.prng.randrange(len(self.instance.tasks[job_id][task_id]))

    def _ms_part_random(self):
        ms_part = []
        for job_id, job in enumerate(self.instance.tasks):
            for task_id in range(len(job)):
                ms_part.append(self._random_ms_gene(job_id, task_id))
        return ms_part

    def is_valid_chromosome(self, chromosome):
        if len(chromosome) != 2 * self.num_tasks:
            return False

        os_part, ms_part = self._split_chromosome(chromosome)
        if len(os_part) != self.num_tasks:
            return False

        job_counts = collections.Counter(os_part)
        for job_id, expected_count in enumerate(self.lengths_jobs):
            if job_counts[job_id] != expected_count:
                return False

        for job_id, job in enumerate(self.instance.tasks):
            for task_id in range(len(job)):
                idx = flat_op_index(job_id, task_id, self.lengths_jobs)
                if ms_part[idx] < 0 or ms_part[idx] >= len(job[task_id]):
                    return False

        return True

    def decode_to_task_sequence(self, os_part):
        task_sequences = []
        job_task_tracker = [0] * self.instance.num_jobs
        for job_id in os_part:
            task_id = job_task_tracker[job_id]
            task_sequences.append((job_id, task_id))
            job_task_tracker[job_id] += 1
        return task_sequences

    def decoder(self, chromosome, args):
        if not self.is_valid_chromosome(chromosome):
            chromosome = self.repair_chromosome(chromosome)

        os_part, ms_part = self._split_chromosome(chromosome)
        task_sequences = self.decode_to_task_sequence(os_part)

        job_ends = [0] * self.instance.num_jobs
        machine_ends = [0] * self.instance.num_machines
        schedule = collections.defaultdict(list)

        for job_id, task_id in task_sequences:
            op_idx = flat_op_index(job_id, task_id, self.lengths_jobs)
            alternatives = self.instance.tasks[job_id][task_id]
            machine, duration = select_alternative(
                alternatives, ms_part[op_idx])

            start_time = max(job_ends[job_id], machine_ends[machine])
            task = Task(
                start_time=start_time,
                job_id=job_id,
                task_id=task_id,
                duration=duration,
                machine=machine,
            )

            schedule[machine].append(task)
            job_ends[job_id] = start_time + duration
            machine_ends[machine] = start_time + duration

        makespan = max(job_ends)
        return schedule, makespan

    def validate_schedule(self, schedule):
        for machine, tasks in schedule.items():
            sorted_tasks = sorted(tasks, key=lambda x: x.start_time)
            for i in range(len(sorted_tasks) - 1):
                current = sorted_tasks[i]
                next_task = sorted_tasks[i + 1]
                if current.start_time + current.duration > next_task.start_time:
                    return False

        job_task_times = collections.defaultdict(list)
        for machine, tasks in schedule.items():
            for task in tasks:
                job_task_times[task.job_id].append(
                    (task.task_id, task.start_time, task.duration))

        for job_id, task_times in job_task_times.items():
            sorted_tasks = sorted(task_times, key=lambda x: x[0])
            for i in range(len(sorted_tasks) - 1):
                current = sorted_tasks[i]
                next_task = sorted_tasks[i + 1]
                if current[1] + current[2] > next_task[1]:
                    return False

        return True

    def repair_chromosome(self, chromosome):
        os_part = chromosome[:self.num_tasks] if len(
            chromosome) >= self.num_tasks else []
        ms_part = chromosome[self.num_tasks:] if len(
            chromosome) > self.num_tasks else []

        valid_os = []
        job_added = [0] * self.instance.num_jobs
        for job_id in os_part:
            if job_added[job_id] < self.lengths_jobs[job_id] and job_id < self.instance.num_jobs:
                valid_os.append(job_id)
                job_added[job_id] += 1

        for job_id in range(self.instance.num_jobs):
            remaining = self.lengths_jobs[job_id] - job_added[job_id]
            valid_os.extend([job_id] * remaining)

        valid_ms = []
        for job_id, job in enumerate(self.instance.tasks):
            for task_id in range(len(job)):
                idx = flat_op_index(job_id, task_id, self.lengths_jobs)
                if idx < len(ms_part):
                    gene = ms_part[idx] % len(job[task_id])
                else:
                    gene = self._random_ms_gene(job_id, task_id)
                valid_ms.append(gene)

        return self._merge_chromosome(valid_os, valid_ms)

    def generator_chromosome(self, random, args):
        os_part = []
        for job_id, length in enumerate(self.lengths_jobs):
            os_part.extend([job_id] * length)
        random.shuffle(os_part)
        ms_part = self._ms_part_random()
        return self._merge_chromosome(os_part, ms_part)

    @staticmethod
    def schedule_to_chromosome(instance, schedule):
        """Build OS+MS chromosome from a feasible schedule."""
        lengths_jobs = [len(job) for job in instance.tasks]
        num_tasks = sum(lengths_jobs)

        all_tasks = []
        for tasks in schedule.values():
            all_tasks.extend(tasks)
        all_tasks.sort(key=lambda x: x.start_time)
        os_part = [task.job_id for task in all_tasks]

        ms_part = [0] * num_tasks
        for machine, tasks in schedule.items():
            for task in tasks:
                op_idx = flat_op_index(
                    task.job_id, task.task_id, lengths_jobs)
                alternatives = instance.tasks[task.job_id][task.task_id]
                for alt_idx, (m, d) in enumerate(alternatives):
                    if m == task.machine and d == task.duration:
                        ms_part[op_idx] = alt_idx
                        break

        return os_part + ms_part

    def generator(self, random, args):
        if self.hybrid and args['initial_population'] is not None:
            return args['initial_population'].pop()
        return self.generator_chromosome(random, args)

    def evaluator(self, candidates, args):
        fitness = []
        for chromosome in candidates:
            if not self.is_valid_chromosome(chromosome):
                chromosome = self.repair_chromosome(chromosome)
            _, makespan = self.decoder(chromosome, args)
            fitness.append(makespan)
        return fitness

    def observer(self, population, num_generations, num_evaluations, args):
        best = min(population, key=lambda l: l.fitness)
        schedule, makespan = self.decoder(best.candidate, args)
        if self.validate_schedule(schedule):
            if (
                makespan < self.best_makespan
                or (
                    makespan == self.best_makespan
                    and (
                        self.best_schedule is None
                        or schedule_signature(schedule)
                        < schedule_signature(self.best_schedule)
                    )
                )
            ):
                self.best_makespan = makespan
                self.best_schedule = schedule

        if num_generations % 100 == 0:
            self.history_best.append(self.best_makespan)

        self.history.append(makespan)

    def solve(self, args):
        start_time_t = time.time()

        ga = ec.GA(random=self.prng)
        ga.observer = self.observer
        ga.terminator = self.generation_terminator
        ga.replacer = ec.replacers.generational_replacement
        ga.variator = [self.multi_custom_crossover, self.custom_mutation]
        ga.selector = ec.selectors.tournament_selection

        initial_population = None
        if args is not None and 'initial_population' in args:
            initial_population = args['initial_population']

        tracemalloc.start()
        ga.evolve(
            generator=self.generator,
            evaluator=self.evaluator,
            pop_size=args['pop_size'],
            maximize=False,
            bounder=None,
            max_generations=args['max_generations'],
            mutation_rate=args['mutation_rate'],
            crossover_rate=args['crossover_rate'],
            num_selected=args['num_selected'],
            initial_population=initial_population,
            max_time=float('inf'),
            start_time=time.time(),
            num_elites=args['num_elites'],
            tournament_size=args['tournament_size'],
            patience=args['patience'],
        )

        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        ga_time = time.time() - start_time_t
        return self.best_schedule, self.best_makespan, ga_time, peak

    def multi_custom_crossover(self, random, candidates, args):
        children = []
        num_crossover_points = args.get('num_crossover_points', 3)

        for i in range(0, len(candidates) - 1, 2):
            parent1 = candidates[i]
            parent2 = candidates[i + 1]
            os1, ms1 = self._split_chromosome(parent1)
            os2, ms2 = self._split_chromosome(parent2)

            child_os1, child_os2 = self._crossover_os(
                random, os1, os2, num_crossover_points)
            child_ms1, child_ms2 = self._crossover_ms(random, ms1, ms2)

            child1 = self._merge_chromosome(child_os1, child_ms1)
            child2 = self._merge_chromosome(child_os2, child_ms2)

            if not self.is_valid_chromosome(child1):
                child1 = self.repair_chromosome(child1)
            if not self.is_valid_chromosome(child2):
                child2 = self.repair_chromosome(child2)

            children.extend([child1, child2])

        if len(candidates) % 2 == 1:
            children.append(candidates[-1])

        return children

    def _crossover_os(self, random, parent1, parent2, num_crossover_points):
        child1 = [None] * len(parent1)
        child2 = [None] * len(parent2)
        crossover_points = sorted(
            [random.randint(1, len(parent1) - 2) for _ in range(num_crossover_points)])
        crossover_points.append(len(parent1))

        start = 0
        parent_switch = False
        for point in crossover_points:
            if not parent_switch:
                child1[start:point] = parent1[start:point]
                child2[start:point] = parent2[start:point]
            else:
                child1[start:point] = parent2[start:point]
                child2[start:point] = parent1[start:point]
            parent_switch = not parent_switch
            start = point

        child1 = self._fill_os_child(child1, parent2)
        child2 = self._fill_os_child(child2, parent1)
        return child1, child2

    def _fill_os_child(self, child, donor):
        child_counts = collections.Counter(job for job in child if job is not None)
        empty_positions = [idx for idx, val in enumerate(child) if val is None]
        idx = 0
        for job_id in donor:
            if child_counts.get(job_id, 0) < self.lengths_jobs[job_id] and idx < len(empty_positions):
                position = empty_positions[idx]
                child[position] = job_id
                child_counts[job_id] += 1
                idx += 1
        return child

    def _crossover_ms(self, random, parent1, parent2):
        point = random.randint(1, len(parent1) - 1)
        child1 = parent1[:point] + parent2[point:]
        child2 = parent2[:point] + parent1[point:]
        return child1, child2

    def custom_mutation(self, random, candidates, args):
        mutants = []
        for chromosome in candidates:
            mutant = chromosome.copy()
            os_part, ms_part = self._split_chromosome(mutant)

            if random.random() < args['mutation_rate']:
                num_swaps = random.randint(1, 5)
                for _ in range(num_swaps):
                    pos1, pos2 = random.sample(range(len(os_part)), 2)
                    os_part[pos1], os_part[pos2] = os_part[pos2], os_part[pos1]
                    if not self._os_valid(os_part):
                        os_part[pos1], os_part[pos2] = os_part[pos2], os_part[pos1]

                for idx in range(len(ms_part)):
                    if random.random() < 0.1:
                        job_id, task_id = self._op_from_flat_index(idx)
                        ms_part[idx] = random.randrange(
                            len(self.instance.tasks[job_id][task_id]))

            mutant = self._merge_chromosome(os_part, ms_part)
            if not self.is_valid_chromosome(mutant):
                mutant = self.repair_chromosome(mutant)
            mutants.append(mutant)

        return mutants

    def _os_valid(self, os_part):
        job_counts = collections.Counter(os_part)
        return all(
            job_counts[job_id] == self.lengths_jobs[job_id]
            for job_id in range(self.instance.num_jobs)
        )

    def _op_from_flat_index(self, flat_idx):
        remaining = flat_idx
        for job_id, length in enumerate(self.lengths_jobs):
            if remaining < length:
                return job_id, remaining
            remaining -= length
        return self.instance.num_jobs - 1, self.lengths_jobs[-1] - 1

    def generation_terminator(
        self,
        population,
        num_generations,
        num_evaluations,
        args,
    ):
        """Stop only at the configured generation count."""
        return num_generations >= int(args['max_generations'])
