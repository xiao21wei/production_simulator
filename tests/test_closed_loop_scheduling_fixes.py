import unittest
from types import SimpleNamespace
from unittest.mock import patch

from HLS_test.hls_engine import HLSDeploymentEngine
from simulator.config import DEFAULT_CONFIG_PATH
from simulator.event import OperationStartEvent, OrderInsertEvent, TransportFinishEvent
from simulator.management_efficiency import ManagementEfficiencyRunner
from simulator.simulator import Simulator
from web_app import SimulationManager


class ClosedLoopSchedulingFixesTest(unittest.TestCase):
    @staticmethod
    def _build_default_simulator():
        sim = Simulator(
            config_path=DEFAULT_CONFIG_PATH,
            speed=10,
            realtime=False,
        )
        sim.log_tag = False
        sim.init()
        for job in sim.jobs:
            for task in job.tasks:
                if task.status == "blocked":
                    task.status = "pending"
        return sim

    def test_preferred_start_times_non_delay_dispatch_respects_solver_order(self):
        sim = self._build_default_simulator()
        for job in sim.jobs[4:]:
            job.ready_time = 200.0
        sim.jobs[0].ready_time = 0.0
        sim.jobs[1].ready_time = 0.0
        sim.jobs[2].ready_time = 0.0
        sim.jobs[3].ready_time = 20.0

        assignments = sim._greedyUnfinishedAssignments()
        assignments[(0, 0)] = 6
        assignments[(1, 0)] = 6
        assignments[(2, 0)] = 2
        assignments[(3, 0)] = 2

        sim.preferred_start_times = {
            (1, 0): 1.0,
            (0, 0): 20.0,
            (2, 0): 100.0,
            (3, 0): 1.0,
        }

        sim.reoptimizeUnfinishedOperations(
            assignments,
            current_time=0.0,
            stage_ids=None,
        )

        # Competing at t=0 on machine 6: job 1 has earlier preferred_start_time
        # than job 0, so (1, 0) must start before (0, 0) despite higher job_id.
        self.assertEqual(sim.jobs[1].tasks[0].planned_start, 0.0)
        self.assertGreaterEqual(
            sim.jobs[0].tasks[0].planned_start,
            sim.jobs[1].tasks[0].planned_end,
        )
        # Non-delay dispatch on machine 2: ready op (2, 0) at t=0 must NOT leave
        # machine 2 idle until t=20 waiting for (3, 0) even with higher pref time.
        self.assertEqual(sim.jobs[2].tasks[0].planned_start, 0.0)
        self.assertEqual(sim.jobs[3].tasks[0].planned_start, 20.0)

    def test_reoptimize_without_preferred_start_times_keeps_legacy_order(self):
        sim = self._build_default_simulator()
        for job in sim.jobs[2:]:
            job.ready_time = 200.0
        sim.jobs[0].ready_time = 0.0
        sim.jobs[1].ready_time = 0.0

        assignments = sim._greedyUnfinishedAssignments()
        assignments[(0, 0)] = 6
        assignments[(1, 0)] = 6
        sim.preferred_start_times.clear()

        sim.reoptimizeUnfinishedOperations(
            assignments,
            current_time=0.0,
            stage_ids=None,
        )

        # Without preferred_start_times, legacy ordering breaks ties by job_id.
        self.assertEqual(sim.jobs[0].tasks[0].planned_start, 0.0)
        self.assertGreaterEqual(
            sim.jobs[1].tasks[0].planned_start,
            sim.jobs[0].tasks[0].planned_end,
        )

    def test_build_merged_instance_spec_filters_unfinished_and_failed_machines(self):
        t00 = SimpleNamespace(
            operation_id=0,
            status="completed",
            actual_end=4.0,
            planned_end=4.0,
            eligible_machines=(0, 1),
            processing_times={0: 3, 1: 5},
            processing_energies={0: 2, 1: 3},
        )
        t01 = SimpleNamespace(
            operation_id=1,
            status="processing",
            actual_start=4.0,
            actual_end=None,
            planned_end=15.0,
            assigned_machine=1,
            eligible_machines=(0, 1),
            processing_times={0: 6, 1: 11},
            processing_energies={0: 4, 1: 5},
        )
        t02 = SimpleNamespace(
            operation_id=2,
            status="pending",
            eligible_machines=(0, 1),
            processing_times={0: 4, 1: 7},
            processing_energies={0: 2, 1: 3},
        )
        job0 = SimpleNamespace(
            job_id=0,
            is_canceled=False,
            operation_count=3,
            tasks=[t00, t01, t02],
            priority=1,
            ready_time=0.0,
            due_time=35.0,
            earliness_cost=1.0,
            tardiness_cost=2.0,
        )
        job1_done = SimpleNamespace(
            job_id=1,
            is_canceled=False,
            operation_count=1,
            tasks=[
                SimpleNamespace(
                    operation_id=0,
                    status="completed",
                    eligible_machines=(0,),
                    processing_times={0: 5},
                    processing_energies={0: 2},
                )
            ],
            priority=1,
            ready_time=0.0,
            due_time=10.0,
            earliness_cost=0.0,
            tardiness_cost=1.0,
        )
        job2_canceled = SimpleNamespace(
            job_id=2,
            is_canceled=True,
            operation_count=1,
            tasks=[
                SimpleNamespace(
                    operation_id=0,
                    status="pending",
                    eligible_machines=(0, 1),
                    processing_times={0: 5, 1: 6},
                    processing_energies={0: 2, 1: 2},
                )
            ],
            priority=1,
            ready_time=0.0,
            due_time=20.0,
            earliness_cost=0.0,
            tardiness_cost=1.0,
        )
        job3 = SimpleNamespace(
            job_id=3,
            is_canceled=False,
            operation_count=1,
            tasks=[
                SimpleNamespace(
                    operation_id=0,
                    status="scheduled",
                    eligible_machines=(0, 1),
                    processing_times={0: 2, 1: 8},
                    processing_energies={0: 1, 1: 4},
                )
            ],
            priority=0,
            ready_time=5.0,
            due_time=50.0,
            earliness_cost=0.0,
            tardiness_cost=3.0,
        )
        manager = SimpleNamespace(
            simulator=SimpleNamespace(
                jobs=[job0, job1_done, job2_canceled, job3],
                machines=[
                    SimpleNamespace(machine_id=0, machine_status="failed"),
                    SimpleNamespace(machine_id=1, machine_status="idle"),
                ],
                transport_time=[[0, 1], [1, 0]],
                transport_energy=[[0, 2], [2, 0]],
                _taskEffectiveEnd=lambda t: getattr(
                    t, "actual_end", getattr(t, "planned_end", None)
                )
                or getattr(t, "planned_end", None),
            )
        )

        spec = ManagementEfficiencyRunner._build_merged_instance_spec(
            manager,
            only_unfinished=True,
            exclude_unavailable_machines=True,
            current_time=10.0,
        )

        self.assertEqual(spec["job_count"], 2)
        self.assertEqual(spec["unavailable_machines"], {0})
        self.assertEqual(
            spec["operation_map"],
            {(0, 0): (0, 2), (1, 0): (3, 0)},
        )
        raw_lines = spec["raw_text"].splitlines()
        self.assertEqual(raw_lines[0], "2 2 0")
        # Both unfinished ops had machine 0 removed, keeping only 1-based machine 2.
        self.assertEqual(raw_lines[1], "1 1 2 7")
        self.assertEqual(raw_lines[2], "1 1 2 8")

        delivery_lines = [
            line
            for line in spec["delivery_text"].splitlines()
            if line.strip() and not line.startswith("#")
        ]
        # job0 op2 predecessor (t01) ends at 15.0 -> rel_ready = 15 - 10 = 5, rel_due = 25
        self.assertEqual(delivery_lines[0], "1 5 25 1 2")
        # job3 priority=0 normalized to weight >= 1; ready_time=5 < current_time=10 -> rel_ready=0
        self.assertEqual(delivery_lines[1], "1 0 40 0 3")

        add_lines = spec["additional_text"].splitlines()
        hls_add = (
            "\n".join(
                add_lines[: spec["job_count"]]
                + delivery_lines
                + add_lines[spec["job_count"] :]
            )
            + "\n"
        )
        HLSDeploymentEngine._validate_additional(
            hls_add,
            spec["job_count"],
            2,
            (1, 1),
        )

    def test_apply_merged_schedule_anomaly_maps_compressed_jobs_and_shifts_preferred_times(self):
        runner = ManagementEfficiencyRunner(DEFAULT_CONFIG_PATH)
        manager = SimulationManager(
            config_path=DEFAULT_CONFIG_PATH,
            speed=10,
            realtime=False,
        )
        source = manager.datasets_by_id["fjsp.brandimarte.Mk01.m6j10c3"]
        manager.selected_source = source
        sim = Simulator(
            config_path=DEFAULT_CONFIG_PATH,
            speed=10,
            realtime=False,
        )
        sim.log_tag = False
        sim.init(
            file_path=source["raw_file"],
            additional_file_path=source["additional_file"],
            process_sources=source.get("processes"),
            process_chain=True,
        )
        manager.simulator = sim
        manager.state.prepare(manager.speed)
        manager.state.set_running(sim)
        runner._unblock_all_stages(sim)

        # Complete job 0 entirely and mark job 1 op0 completed, op1 processing.
        for task in sim.jobs[0].tasks:
            m_id = task.eligible_machines[0]
            task.status = "completed"
            task.assigned_machine = m_id
            task.actual_start = 1.0
            task.actual_end = 5.0
            task.planned_start = 1.0
            task.planned_end = 5.0
            task.transport_completed = True
        sim.jobs[1].tasks[0].status = "completed"
        sim.jobs[1].tasks[0].assigned_machine = sim.jobs[1].tasks[0].eligible_machines[0]
        sim.jobs[1].tasks[0].actual_start = 1.0
        sim.jobs[1].tasks[0].actual_end = 6.0
        sim.jobs[1].tasks[0].planned_end = 6.0
        sim.jobs[1].tasks[0].transport_completed = True
        sim.jobs[1].tasks[1].status = "processing"
        sim.jobs[1].tasks[1].assigned_machine = sim.jobs[1].tasks[1].eligible_machines[0]
        sim.jobs[1].tasks[1].actual_start = 6.0
        sim.jobs[1].tasks[1].actual_end = None
        sim.jobs[1].tasks[1].planned_end = 25.0

        # Pick a machine to mark failed that leaves >=1 alternative for unfinished ops.
        failed_m = next(
            m.machine_id
            for m in sim.machines
            if all(
                len([c for c in t.eligible_machines if c != m.machine_id]) >= 1
                for j in sim.jobs[1:]
                for t in j.tasks
                if t.status in {"pending", "scheduled", "blocked"}
            )
        )
        sim.machines[failed_m].machine_status = "failed"
        sim.machines[failed_m].recovery_time = 60.0

        # Insert a dynamic job at t=25.0 and advance simulator clock to 25.0.
        sim.curr_time = 25.0
        sim.clock.current_simulation_time = 25.0
        sim.handleEvent(
            OrderInsertEvent(
                sim.newEventId(),
                25.0,
                job_count=1,
                source="manual",
                reschedule=False,
                seed=42,
            )
        )
        runner._unblock_all_stages(sim)

        captured_requests = []

        class FakeHLSScheduler:
            def predict(self, request):
                captured_requests.append(request)
                raw_lines = [
                    line for line in request["raw_lines"].splitlines() if line.strip()
                ]
                header = raw_lines[0].split()
                n_jobs, n_machines = int(header[0]), int(header[1])
                schedule = []
                op_counts = []
                for inst_job_id, line in enumerate(raw_lines[1:]):
                    vals = [int(v) for v in line.split()]
                    n_ops = vals[0]
                    op_counts.append(n_ops)
                    cursor = 1
                    for inst_op_id in range(n_ops):
                        opt_cnt = vals[cursor]
                        cursor += 1
                        first_m_1based = vals[cursor]
                        pt = vals[cursor + 1]
                        cursor += 2 * opt_cnt
                        self.assert_not_failed(first_m_1based - 1)
                        schedule.append(
                            {
                                "job_id": inst_job_id,
                                "operation_index": inst_op_id,
                                "machine_id": first_m_1based - 1,
                                "start_time": 4.0 + inst_op_id,
                                "end_time": 4.0 + inst_op_id + pt,
                            }
                        )
                HLSDeploymentEngine._validate_additional(
                    request["additional_lines"],
                    n_jobs,
                    n_machines,
                    tuple(op_counts),
                )
                return {
                    "success": True,
                    "objectives": {"makespan": 123},
                    "schedule": schedule,
                }

            def assert_not_failed(self, m_id):
                if m_id == failed_m:
                    raise AssertionError(
                        f"Failed machine {failed_m} leaked into HLS subproblem"
                    )

        reopt_calls = []
        with patch.object(
            manager, "_get_hls_scheduler", return_value=FakeHLSScheduler()
        ):
            res = runner._apply_merged_schedule(
                manager,
                "HLS",
                seed=2,
                reoptimization_calls=reopt_calls,
                phase="anomaly",
            )

        self.assertTrue(res["success"])
        self.assertEqual(len(captured_requests), 1)
        compressed_jobs = int(captured_requests[0]["raw_lines"].splitlines()[0].split()[0])
        # Job 0 is completed so compressed instance must omit it (< len(sim.jobs)).
        self.assertEqual(compressed_jobs, len(sim.jobs) - 1)
        # job 1's first unfinished op (op 2) maps from compressed (0, 0) -> (1, 2)
        # with preferred_start_time shifted by current_time=25.0 -> 25 + 4 = 29.0.
        self.assertEqual(sim.preferred_start_times[(1, 2)], 29.0)
        # No unfinished task was assigned to the failed machine.
        for j in sim.jobs[1:]:
            for t in j.tasks:
                if t.status in {"pending", "scheduled"}:
                    self.assertNotEqual(t.assigned_machine, failed_m)

        # Edge case: 0 unfinished ops skips HLS invocation cleanly.
        for j in sim.jobs:
            for t in j.tasks:
                t.status = "completed"
                t.actual_end = 30.0
        with patch.object(
            manager, "_get_hls_scheduler", return_value=FakeHLSScheduler()
        ):
            empty_res = runner._apply_merged_schedule(
                manager,
                "HLS",
                seed=2,
                reoptimization_calls=reopt_calls,
                phase="anomaly",
            )
        self.assertTrue(empty_res["success"])
        self.assertFalse(empty_res["applied"])
        self.assertEqual(empty_res["assignment_count"], 0)
        self.assertEqual(len(captured_requests), 1)

    def test_reoptimization_does_not_ratchet_future_unstarted_transport_segments(self):
        """Future unstarted transport segments must not lock release_time upward."""
        sim = self._build_default_simulator()
        picked = next(
            (
                (job, job.tasks[0], job.tasks[1], m0, alts)
                for job in sim.jobs
                for m0 in job.tasks[0].eligible_machines
                for alts in [
                    [
                        m
                        for m in job.tasks[1].eligible_machines
                        if m != m0 and sim.transport_time[m0][m] > 0
                    ]
                ]
                if len(alts) >= 2
            ),
            None,
        )
        self.assertIsNotNone(picked)
        target_job, op0, op1, m0, alt_op1 = picked
        jid = target_job.job_id
        # Push other jobs far into the future so target_job has clean machine ready times.
        for other in sim.jobs:
            if other.job_id != jid:
                other.ready_time = 2000.0
        m1, m2 = alt_op1[0], alt_op1[1]
        pt0 = op0.processing_times[m0]
        t01 = sim.transport_time[m0][m1]
        t02 = sim.transport_time[m0][m2]

        assignments = sim._greedyUnfinishedAssignments()
        assignments[(jid, 0)] = m0
        assignments[(jid, 1)] = m1

        # Simulate a stale future planned transport segment (500 -> 500+t01) at now=10
        # while predecessor op0 is still unstarted and will finish at t=10+pt0.
        sim.curr_time = 10.0
        target_job.ready_time = 0.0
        op0.status = "scheduled"
        op0.assigned_machine = m0
        op0.planned_start = 10.0
        op0.planned_end = 10.0 + pt0
        op1.status = "scheduled"
        op1.assigned_machine = m1
        op1.source_machine = m0
        op1.planned_start = 500.0 + t01
        op1.planned_end = 500.0 + t01 + op1.processing_times[m1]
        op1.transport_start = 500.0
        op1.transport_end = 500.0 + t01
        op1.transport_time = t01
        op1.transport_energy = sim.transport_energy[m0][m1]
        op1.transport_completed = False
        op1.transport_segments = [
            {
                "source_machine": m0,
                "target_machine": m1,
                "transport_start": 500.0,
                "transport_end": 500.0 + t01,
                "transport_time": t01,
                "transport_energy": sim.transport_energy[m0][m1],
                "completed": False,
            }
        ]

        # Reoptimize keeping op1 on m1: must pull back to (10+pt0) -> (10+pt0+t01).
        sim.reoptimizeUnfinishedOperations(assignments, current_time=10.0)
        self.assertEqual(len(op1.transport_segments), 1)
        self.assertAlmostEqual(op1.transport_start, 10.0 + pt0)
        self.assertAlmostEqual(op1.transport_end, 10.0 + pt0 + t01)
        self.assertAlmostEqual(op1.planned_start, 10.0 + pt0 + t01)

        # Reoptimize moving unstarted op1 from m1 to m2: must NOT chain a second hop.
        assignments[(jid, 1)] = m2
        sim.reoptimizeUnfinishedOperations(assignments, current_time=10.0)
        self.assertEqual(len(op1.transport_segments), 1)
        self.assertEqual(op1.transport_segments[0]["source_machine"], m0)
        self.assertEqual(op1.transport_segments[0]["target_machine"], m2)
        self.assertAlmostEqual(op1.transport_start, 10.0 + pt0)
        self.assertAlmostEqual(op1.transport_end, 10.0 + pt0 + t02)
        self.assertAlmostEqual(op1.planned_start, 10.0 + pt0 + t02)

    def test_reoptimization_preserves_completed_transport_waiting_gap(self):
        sim = self._build_default_simulator()
        job = sim.jobs[0]
        op0, op1 = job.tasks[:2]
        for other in sim.jobs[1:]:
            other.ready_time = 2000.0
        op0.status = "completed"
        op0.assigned_machine = 4
        op0.actual_start = op0.planned_start = 0.0
        op0.actual_end = op0.planned_end = 5.0
        op1.status = "scheduled"
        op1.assigned_machine = 2
        op1.source_machine = 4
        op1.current_location_machine = 2
        op1.planned_start = 20.0
        op1.planned_end = 20.0 + op1.processing_times[2]
        op1.transport_start, op1.transport_end = 5.0, 6.0
        op1.transport_time = 1.0
        op1.transport_energy = sim.transport_energy[4][2]
        op1.transport_completed = True
        op1.transport_segments = [{
            "source_machine": 4, "target_machine": 2,
            "transport_start": 5.0, "transport_end": 6.0,
            "transport_time": 1.0, "transport_energy": sim.transport_energy[4][2],
            "completed": True,
        }]
        assignments = sim._greedyUnfinishedAssignments()
        assignments[(0, 1)] = 3
        expected_energy = sim.transport_energy[4][2] + sim.transport_energy[2][3]
        for now in (11.0, 11.0, 12.0, 14.0):
            with self.subTest(now=now):
                sim.curr_time = now
                sim.reoptimizeUnfinishedOperations(assignments, current_time=now)
                self.assertEqual([
                    (seg["source_machine"], seg["target_machine"],
                     seg["transport_start"], seg["transport_end"])
                    for seg in op1.transport_segments
                ], [(4, 2, 5.0, 6.0), (2, 3, 11.0, 14.0)])
                self.assertEqual(op1.transport_completed, now >= 14.0)
                self.assertEqual(op1.current_location_machine, 3 if now >= 14.0 else 2)
                self.assertEqual(
                    op1.total_transport_energy,
                    expected_energy if now >= 14.0 else sim.transport_energy[4][2],
                )
                self.assertEqual(op1.committed_transport_energy, 0.0)
                self.assertGreaterEqual(op1.planned_start, 14.0)

        overlapping = [dict(seg) for seg in op1.transport_segments]
        overlapping[1].update(transport_start=5.5, transport_end=8.5)
        self.assertFalse(sim._transportChainMatchesPredecessor(0, overlapping, op0))
        disconnected = [dict(seg) for seg in op1.transport_segments]
        disconnected[1]["source_machine"] = 4
        self.assertFalse(sim._transportChainMatchesPredecessor(0, disconnected, op0))

    def _op0_relocation(self):
        sim = self._build_default_simulator()
        for job in sim.jobs[1:]:
            job.ready_time = 2000.0
        assignments = sim._greedyUnfinishedAssignments()
        assignments[(0, 0)] = 4
        sim.reoptimizeUnfinishedOperations(assignments, current_time=0.0)
        sim.handleEvent(next(
            event for event in sim.event_queue
            if isinstance(event, OperationStartEvent)
            and (event.job_id, event.operation_id) == (0, 0)
        ))
        task = sim.jobs[0].tasks[0]
        self.assertEqual(task.status, "processing")
        sim.curr_time = 1.0
        result = sim.startMachineAnomaly(
            4, "medium_failure", 20, current_time=1.0, disposal_method="migrate",
        )
        self.assertNotEqual(task.assigned_machine, 4)
        self.assertGreater(task.transport_time, 0)
        manager = SimulationManager(config_path=DEFAULT_CONFIG_PATH, speed=10, realtime=False)
        manager.simulator = sim
        return manager, task, result

    def test_op0_relocation_survives_unified_recalculation_and_arrival(self):
        for legacy in (False, True):
            with self.subTest(legacy=legacy):
                manager, task, result = self._op0_relocation()
                sim = manager.simulator
                target = task.assigned_machine
                segment = dict(task.transport_segments[0])
                if legacy:
                    task.transport_segments = []
                arrival = segment["transport_end"]
                energy = segment["transport_energy"]
                for now in (1.0, (1.0 + arrival) / 2, arrival):
                    sim.curr_time = now
                    ManagementEfficiencyRunner._recalculate_unfinished_times(
                        manager, now, [],
                    )
                    self.assertEqual(task.assigned_machine, target)
                    self.assertEqual(len(task.transport_segments), 1)
                    self.assertEqual(task.transport_start, segment["transport_start"])
                    self.assertEqual(task.transport_end, arrival)
                    self.assertEqual(task.transport_completed, now >= arrival)
                    self.assertEqual(task.current_location_machine, target if now >= arrival else 4)
                    self.assertEqual(task.total_transport_energy, energy if now >= arrival else 0)
                    self.assertEqual(task.committed_transport_energy, 0)
                    self.assertGreaterEqual(task.planned_start, result["recovery_time"])
                    wakeups = [
                        event for event in sim.event_queue
                        if isinstance(event, TransportFinishEvent)
                        and (event.job_id, event.operation_id) == (0, 0)
                    ]
                    self.assertEqual(len(wakeups), 0 if now >= arrival else 1)
                    if wakeups:
                        self.assertEqual(wakeups[0].timestamp, arrival)
                sim.updateEventQueue()
                while sim.event_queue and sim.event_queue[0].timestamp <= result["recovery_time"]:
                    event = sim.event_queue.pop(0)
                    sim.curr_time = event.timestamp
                    sim.handleEvent(event)
                    sim.updateEventQueue()
                self.assertEqual(task.status, "processing")
                self.assertGreaterEqual(task.actual_start, result["recovery_time"])

    def test_op0_transport_completion_and_initial_zero_transport_path(self):
        sim = self._build_default_simulator()
        self.assertFalse(sim._inboundTransportCompleted(0, 0, 1.0))
        self.assertTrue(sim._inboundTransportCompleted(0, 0, 0.0))
        sim.reoptimizeUnfinishedOperations(sim._greedyUnfinishedAssignments(), current_time=0)
        for job in sim.jobs:
            task = job.tasks[0]
            self.assertEqual(task.transport_segments, [])
            self.assertEqual(task.transport_time, 0)
            self.assertTrue(task.transport_completed)
            self.assertEqual(task.current_location_machine, task.assigned_machine)

    def test_op0_relocation_arrival_event_wakes_only_after_recovery_bound(self):
        manager, task, result = self._op0_relocation()
        sim = manager.simulator
        arrival = task.transport_end
        energy = task.transport_energy
        ManagementEfficiencyRunner._recalculate_unfinished_times(manager, 1.0, [])
        event = next(
            event for event in sim.event_queue
            if isinstance(event, TransportFinishEvent)
            and (event.job_id, event.operation_id) == (0, 0)
        )
        sim.event_queue.remove(event)
        sim.curr_time = arrival
        self.assertTrue(sim.handleTransportFinishEvent(event))
        self.assertTrue(task.transport_completed)
        self.assertEqual(task.current_location_machine, task.assigned_machine)
        self.assertEqual(task.total_transport_energy, energy)
        self.assertIsNone(task.actual_start)
        task.transport_segments = []
        ManagementEfficiencyRunner._recalculate_unfinished_times(manager, arrival, [])
        self.assertEqual(len(task.transport_segments), 1)
        self.assertEqual(task.total_transport_energy, energy)
        sim.updateEventQueue()
        while sim.event_queue and sim.event_queue[0].timestamp <= result["recovery_time"]:
            event = sim.event_queue.pop(0)
            sim.curr_time = event.timestamp
            sim.handleEvent(event)
            sim.updateEventQueue()
        self.assertEqual(task.actual_start, result["recovery_time"])

    def test_op0_transport_chain_validates_without_predecessor(self):
        sim = self._build_default_simulator()
        chain = [{
            "source_machine": 4, "target_machine": 2,
            "transport_start": 5.0, "transport_end": 6.0, "transport_time": 1.0,
        }, {
            "source_machine": 2, "target_machine": 3,
            "transport_start": 11.0, "transport_end": 14.0, "transport_time": 3.0,
        }]
        self.assertTrue(sim._transportChainMatchesPredecessor(0, chain, None))
        chain[1]["transport_end"] = 13.0
        self.assertFalse(sim._transportChainMatchesPredecessor(0, chain, None))
        chain[1].update(transport_start=5.5, transport_end=8.5)
        self.assertFalse(sim._transportChainMatchesPredecessor(0, chain, None))
        chain[1].update(transport_start=11.0, transport_end=14.0, source_machine=4)
        self.assertFalse(sim._transportChainMatchesPredecessor(0, chain, None))

    def test_reoptimization_preserves_truly_in_progress_transport_segment(self):
        """A transport already underway at now (start <= now < end) must still chain."""
        sim = self._build_default_simulator()
        picked = next(
            (
                (job, job.tasks[0], job.tasks[1], m0, alts)
                for job in sim.jobs
                for m0 in job.tasks[0].eligible_machines
                for alts in [
                    [
                        m
                        for m in job.tasks[1].eligible_machines
                        if m != m0 and sim.transport_time[m0][m] > 1.0
                    ]
                ]
                if len(alts) >= 2
            ),
            None,
        )
        self.assertIsNotNone(picked)
        target_job, op0, op1, m0, alt_op1 = picked
        jid = target_job.job_id
        for other in sim.jobs:
            if other.job_id != jid:
                other.ready_time = 2000.0
        m1, m2 = alt_op1[0], alt_op1[1]
        t01 = sim.transport_time[m0][m1]
        t12 = sim.transport_time[m1][m2]

        now = 5.0 + t01 * 0.5
        sim.curr_time = now
        op0.status = "completed"
        op0.assigned_machine = m0
        op0.actual_start = 0.0
        op0.actual_end = 5.0
        op0.planned_start = 0.0
        op0.planned_end = 5.0

        op1.status = "scheduled"
        op1.assigned_machine = m1
        op1.source_machine = m0
        op1.planned_start = 5.0 + t01
        op1.planned_end = 5.0 + t01 + op1.processing_times[m1]
        op1.transport_start = 5.0
        op1.transport_end = 5.0 + t01
        op1.transport_time = t01
        op1.transport_energy = sim.transport_energy[m0][m1]
        op1.transport_completed = False
        op1.transport_segments = [
            {
                "source_machine": m0,
                "target_machine": m1,
                "transport_start": 5.0,
                "transport_end": 5.0 + t01,
                "transport_time": t01,
                "transport_energy": sim.transport_energy[m0][m1],
                "completed": False,
            }
        ]

        assignments = sim._greedyUnfinishedAssignments()
        assignments[(jid, 1)] = m2

        sim.reoptimizeUnfinishedOperations(assignments, current_time=now)
        self.assertEqual(len(op1.transport_segments), 2)
        self.assertEqual(op1.transport_segments[0]["target_machine"], m1)
        self.assertAlmostEqual(op1.transport_segments[0]["transport_end"], 5.0 + t01)
        self.assertEqual(op1.transport_segments[1]["source_machine"], m1)
        self.assertEqual(op1.transport_segments[1]["target_machine"], m2)
        self.assertAlmostEqual(op1.transport_segments[1]["transport_start"], 5.0 + t01)
        self.assertAlmostEqual(
            op1.transport_segments[1]["transport_end"], 5.0 + t01 + t12
        )
        self.assertAlmostEqual(op1.planned_start, 5.0 + t01 + t12)


if __name__ == "__main__":
    unittest.main()
