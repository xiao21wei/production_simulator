import json
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from simulator.config import DEFAULT_CONFIG_PATH, load_simulator_config
from simulator.dataset import list_dataset_sources
from simulator.event import (
    JobFinishEvent,
    MachineRecoveryEvent,
    ProcessStageBatchScheduleEvent,
    ProcessStageFinishEvent,
    TransportFinishEvent,
)
from simulator.simulator import Simulator
from simulator.human_control import ManualControlWorkflow
from system.schedule import PlannedOperation
from web_app import SimulationManager


class ProcessChainSimulatorTest(unittest.TestCase):
    def setUp(self):
        config = load_simulator_config(DEFAULT_CONFIG_PATH)
        sources = list_dataset_sources(
            config["paths"]["dataset_root"],
            config["paths"]["input_file"],
        )
        self.source = next(
            source for source in sources if source["is_default"]
        )
        self.simulator = Simulator(realtime=False)
        self.simulator.log_tag = False
        self.simulator.init(
            file_path=self.source["raw_file"],
            additional_file_path=self.source["additional_file"],
            process_sources=self.source["processes"],
            process_chain=True,
        )

    def _advance_to_first_stage_finish(self, job_id=0):
        while self.simulator.event_queue:
            event = self.simulator.event_queue.pop(0)
            self.simulator.curr_time = event.timestamp
            self.simulator.handleEvent(event)
            self.simulator.updateEventQueue()
            if (
                isinstance(event, ProcessStageFinishEvent)
                and event.job_id == job_id
            ):
                return event
        self.fail("No process-stage finish event was generated.")

    def _advance_to_stage_batch(self, stage_id=2, job_id=None):
        while self.simulator.event_queue:
            event = self.simulator.event_queue.pop(0)
            self.simulator.curr_time = event.timestamp
            self.simulator.handleEvent(event)
            self.simulator.updateEventQueue()
            if (
                isinstance(event, ProcessStageBatchScheduleEvent)
                and event.stage_id == stage_id
                and (
                    job_id is None
                    or job_id in event.job_ids
                )
            ):
                return event
        self.fail("No process-stage batch schedule event was generated.")

    def _advance_to_first_stage_release(self, job_id=0):
        self._advance_to_first_stage_finish(job_id)
        return self._advance_to_stage_batch(2, job_id)

    def test_four_processes_are_loaded_into_one_job_route(self):
        self.assertEqual(
            [item["name"] for item in self.source["processes"]],
            ["冲压", "焊装", "涂装", "总装"],
        )
        self.assertEqual(len(self.simulator.process_datasets), 4)
        machine_counts = [
            dataset.num_machines
            for _, dataset in sorted(self.simulator.process_datasets.items())
        ]
        self.assertEqual(machine_counts, [8, 6, 5, 7])
        self.assertEqual(len(self.simulator.machines), sum(machine_counts))
        self.assertEqual(
            [
                item["machine_count"]
                for item in self.simulator.process_definitions
            ],
            machine_counts,
        )
        self.assertEqual(
            [
                item["detection_start_t"]
                for item in self.simulator.process_definitions
            ],
            [0, 1800, 3600, 5400],
        )
        job = self.simulator.jobs[0]
        stage_operation_counts = {
            stage_id: sum(
                task.stage_id == stage_id
                for task in job.tasks
            )
            for stage_id in range(1, 5)
        }
        self.assertEqual(
            stage_operation_counts,
            {1: 10, 2: 6, 3: 6, 4: 8},
        )
        self.assertEqual(job.operation_count, sum(stage_operation_counts.values()))
        self.assertEqual(
            sorted({task.stage_id for task in job.tasks}),
            [1, 2, 3, 4],
        )
        self.assertEqual(
            {
                task.stage_id
                for task in job.tasks
                if task.status != "blocked"
            },
            {1},
        )
        stage_starts = {
            task.stage_id: task
            for task in job.tasks
            if task.stage_operation_id == 0
        }
        self.assertEqual(sorted(stage_starts), [1, 2, 3, 4])
        self.assertEqual(
            {
                operation.stage_id
                for operation in self.simulator.planned_operations
            },
            {1},
        )

    def test_stage_batch_defers_single_machine_task_until_recovery(self):
        job_id = 7
        job = self.simulator.jobs[job_id]
        predecessor = job.tasks[21]
        for operation_id, task in enumerate(job.tasks[:22]):
            task.status = "completed"
            task.assigned_machine = task.eligible_machines[0]
            task.actual_start = task.planned_start = 500.0 + operation_id
            task.actual_end = task.planned_end = 501.0 + operation_id
        predecessor.actual_end = predecessor.planned_end = 555.0
        predecessor.actual_start = predecessor.planned_start = 554.0
        for task in job.tasks:
            if task.stage_id == 4:
                task.status = "blocked"

        self.simulator.curr_time = 550.0
        anomaly = self.simulator.startMachineAnomaly(
            23,
            "long_failure",
            27,
            current_time=550.0,
        )
        self.assertEqual(anomaly["machine_status"], "failed")

        self.simulator.curr_time = 565.0
        deferred = []
        planned = self.simulator.scheduleProcessStageBatch(
            {job_id: 555.0},
            4,
            timestamp=565.0,
            deferred_operations=deferred,
        )

        task = job.tasks[28]
        self.assertEqual(task.status, "pending")
        self.assertEqual(task.ready_not_before, 577.0)
        self.assertEqual(job.tasks[29].status, "blocked")
        self.assertNotIn(
            (job_id, 28),
            {
                (operation.job_id, operation.operation_id)
                for operation in planned
            },
        )
        self.assertEqual(
            deferred,
            [{
                "job_id": job_id,
                "operation_id": 28,
                "stage_id": 4,
                "machine_id": 23,
                "recovery_time": 577.0,
            }],
        )
        self.assertIn(
            (job_id, 28),
            self.simulator.deferred_process_stage_tasks,
        )

        recovery_event = next(
            event
            for event in self.simulator.event_queue
            if (
                isinstance(event, MachineRecoveryEvent)
                and event.machine_id == 23
            )
        )
        self.simulator.event_queue.remove(recovery_event)
        self.simulator.curr_time = recovery_event.timestamp
        self.assertTrue(self.simulator.handleEvent(recovery_event))

        self.assertEqual(task.status, "scheduled")
        self.assertEqual(task.assigned_machine, 23)
        self.assertNotIn(
            (job_id, 28),
            self.simulator.deferred_process_stage_tasks,
        )
        self.assertEqual(job.tasks[29].status, "scheduled")
        self.assertLess(task.planned_start, job.tasks[29].planned_start)
        self.assertFalse(any(
            isinstance(event, ProcessStageBatchScheduleEvent)
            and event.stage_id == 4 and job_id in event.job_ids
            for event in self.simulator.event_queue
        ))

    def test_global_reoptimization_defers_stage_task_without_machine(self):
        job = self.simulator.jobs[0]
        task = next(
            item
            for item in job.tasks
            if item.stage_id == 2
        )
        for later_task in job.tasks:
            if (
                later_task.stage_id == 2
                and later_task.operation_id > task.operation_id
            ):
                later_task.status = "blocked"
        task.status = "pending"
        for machine_id in task.eligible_machines:
            machine = self.simulator.machines[machine_id]
            machine.machine_status = "repairing"
            machine.recovery_time = 600.0

        self.simulator.curr_time = 500.0
        deferred = self.simulator.deferUnavailableTasks(
            current_time=500.0,
        )

        key = (job.job_id, task.operation_id)
        self.assertIn(key, deferred)
        self.assertIn(
            key,
            self.simulator.deferred_process_stage_tasks,
        )
        self.assertEqual(task.status, "blocked")
        self.simulator.reoptimizeUnfinishedOperations(
            {},
            current_time=500.0,
            stage_ids={2},
        )
        self.assertIn(
            key,
            self.simulator.deferred_process_stage_tasks,
        )

    def test_recovery_callback_sees_released_stages_and_rebuilds_once(self):
        for stage_id in (2, 3, 4):
            with self.subTest(stage_id=stage_id):
                self.setUp()
                sim = self.simulator
                job = sim.jobs[0]
                stage_tasks = [t for t in job.tasks if t.stage_id == stage_id]
                task = stage_tasks[0]
                machine_id = task.eligible_machines[0]
                key = (job.job_id, task.operation_id)
                for earlier in job.tasks[:task.operation_id]:
                    earlier.status = "completed"
                    earlier.actual_start = earlier.planned_start = 0.0
                    earlier.actual_end = earlier.planned_end = 1.0
                    earlier.assigned_machine = earlier.eligible_machines[0]
                task.status = "blocked"
                task.current_location_machine = job.tasks[task.operation_id - 1].assigned_machine
                location_before = task.current_location_machine
                sim.deferred_process_stage_tasks[key] = {
                    "target_machine": machine_id, "stage_id": stage_id,
                    "recovery_time": 20.0, "ready_time": 1.0,
                }
                sim.machines[machine_id].machine_status = "failed"
                sim.machines[machine_id].recovery_time = 20.0

                def reoptimize(recovered_machine, now):
                    self.assertEqual(recovered_machine, machine_id)
                    self.assertNotIn(key, sim.deferred_process_stage_tasks)
                    self.assertTrue(all(t.status == "pending" for t in stage_tasks))
                    self.assertEqual(task.current_location_machine, location_before)
                    return {"applied": True, **sim.reoptimizeUnfinishedOperations(
                        sim._greedyUnfinishedAssignments(stage_ids={stage_id}),
                        current_time=now, stage_ids={stage_id},
                    )}

                sim.machine_recovery_reoptimizer = reoptimize
                event = MachineRecoveryEvent(sim.newEventId(), 20.0, machine_id, "long_failure")
                sim.curr_time = 20.0
                with patch.object(sim, "reoptimizeUnfinishedOperations", wraps=sim.reoptimizeUnfinishedOperations) as rebuild:
                    self.assertTrue(sim.handleEvent(event))
                self.assertEqual(rebuild.call_count, 1)
                self.assertTrue(all(t.status == "scheduled" for t in stage_tasks))
                self.assertTrue(all(a.planned_end <= b.planned_start for a, b in zip(stage_tasks, stage_tasks[1:])))
                self.assertEqual(
                    sum(op.job_id == job.job_id and op.stage_id == stage_id for op in sim.planned_operations),
                    len(stage_tasks),
                )

                stale = ProcessStageBatchScheduleEvent(sim.newEventId(), 21.0, stage_id, 0.0)
                stale.add_job(job.job_id, 1.0)
                before = [(t.status, t.assigned_machine, t.planned_start, t.planned_end, list(t.transport_segments)) for t in stage_tasks]
                queued = list(sim.event_queue)
                with patch.object(sim, "scheduleProcessStageBatch", wraps=sim.scheduleProcessStageBatch) as batch:
                    self.assertTrue(sim.handleEvent(stale))
                batch.assert_not_called()
                self.assertTrue(stale.result["stale"])
                self.assertEqual(queued, sim.event_queue)
                self.assertEqual(before, [(t.status, t.assigned_machine, t.planned_start, t.planned_end, list(t.transport_segments)) for t in stage_tasks])

    def _prepare_inverted_recovery(self):
        sim = self.simulator
        # The recovered successor must follow its predecessor on the same machine.
        sim.jobs = sim.jobs[:1]
        sim.event_queue.clear()
        sim.planned_operations = [op for op in sim.planned_operations if op.job_id == 0]
        job = sim.jobs[0]
        for task in job.tasks[2:]:
            task.status = "blocked"
        predecessor, successor = job.tasks[:2]
        predecessor.assigned_machine = successor.assigned_machine = 3
        predecessor.status = "scheduled"
        successor.status = "pending"
        successor.current_location_machine = 2
        successor.transport_completed = False
        successor.transport_segments = []
        successor.transport_start = successor.transport_end = None
        successor.planned_start = 0.0
        sim.deferred_anomaly_tasks[(0, 1)] = 3
        sim.machines[3].machine_status = "failed"
        sim.machines[3].recovery_time = 20.0
        sim.curr_time = 20.0
        return sim, predecessor, successor, MachineRecoveryEvent(sim.newEventId(), 20.0, 3, "long_failure")

    def _assert_recovered_pair_completes(self, sim, predecessor, successor):
        self.assertLessEqual(predecessor.planned_end, successor.planned_start)
        if successor.transport_start is not None:
            self.assertGreaterEqual(successor.transport_start, predecessor.planned_end)
        for _ in range(200):
            if not sim.event_queue or successor.status == "completed":
                break
            event = sim.event_queue.pop(0)
            sim.curr_time = event.timestamp
            sim.handleEvent(event)
            sim.updateEventQueue()
        self.assertEqual(predecessor.status, "completed")
        self.assertEqual(successor.status, "completed")

    def test_recovery_unapplied_callback_falls_back_without_wait_cycle(self):
        for result in (None, {"applied": False}, {"reoptimization": {"applied": False}}):
            with self.subTest(result=result):
                self.setUp()
                sim, predecessor, successor, event = self._prepare_inverted_recovery()

                def unapplied_callback(machine_id, now):
                    self.assertNotIn((0, 1), sim.deferred_anomaly_tasks)
                    self.assertEqual(successor.current_location_machine, 2)
                    self.assertEqual(successor.planned_start, 0.0)
                    return result

                sim.machine_recovery_reoptimizer = Mock(side_effect=unapplied_callback)
                with patch.object(sim, "reoptimizeUnfinishedOperations", wraps=sim.reoptimizeUnfinishedOperations) as rebuild:
                    self.assertTrue(sim.handleEvent(event))
                self.assertEqual(rebuild.call_count, 1)
                self.assertGreater(successor.planned_start, event.timestamp)
                self._assert_recovered_pair_completes(sim, predecessor, successor)

    def test_manual_recovery_rebuilds_fixed_assignments_before_delayed_approval(self):
        sim, predecessor, successor, event = self._prepare_inverted_recovery()
        executor = Mock(return_value={"applied": True})
        workflow = ManualControlWorkflow(action_executor=executor)
        sim.manual_control_workflow = workflow
        sim.machine_recovery_reoptimizer = Mock()
        with patch.object(sim, "reoptimizeUnfinishedOperations", wraps=sim.reoptimizeUnfinishedOperations) as rebuild:
            self.assertTrue(sim.handleEvent(event))
        self.assertEqual(rebuild.call_count, 1)
        self.assertEqual(predecessor.assigned_machine, 3)
        self.assertEqual(successor.assigned_machine, 3)
        sim.machine_recovery_reoptimizer.assert_not_called()
        executor.assert_not_called()
        episode = workflow.episodes[workflow.episode_order[0]]
        self.assertIsNone(episode.t_apply)
        self._assert_recovered_pair_completes(sim, predecessor, successor)
        while sim.event_queue and sim.event_queue[0].timestamp <= 37.0:
            queued = sim.event_queue.pop(0)
            sim.curr_time = queued.timestamp
            sim.handleEvent(queued)
            sim.updateEventQueue()
        self.assertEqual(episode.t_apply, 34.0)
        self.assertEqual(episode.t_closed, 37.0)
        self.assertEqual(set(episode.phases), {"verify", "assess", "coordinate", "decide_release", "feedback"})
        executor.assert_called_once()

    def test_manual_recovery_without_deferrals_keeps_plan_until_approval(self):
        sim = self.simulator
        sim.manual_control_workflow = ManualControlWorkflow()
        sim.machine_recovery_reoptimizer = Mock()
        event = MachineRecoveryEvent(sim.newEventId(), 20.0, 3, "long_failure")
        with patch.object(sim, "_rebuildRecoveryPlan", wraps=sim._rebuildRecoveryPlan) as rebuild:
            self.assertTrue(sim.handleEvent(event))
        rebuild.assert_not_called()
        sim.machine_recovery_reoptimizer.assert_not_called()

    def test_release_deferrals_preserves_locations_other_faults_and_held_jobs(self):
        sim = self.simulator
        recovered, other_machine = 3, 2
        first = sim.jobs[0].tasks[1]
        first.current_location_machine = 2
        first.planned_start = 99.0
        first.status = "pending"
        sim.deferred_anomaly_tasks[(0, 1)] = recovered
        stage_task = sim.jobs[1].tasks[10]
        stage_task.current_location_machine = 1
        stage_task.planned_start = 101.0
        stage_task.status = "blocked"
        sim.deferred_process_stage_tasks[(1, 10)] = {
            "target_machine": recovered, "stage_id": 2,
        }
        other_task = sim.jobs[1].tasks[11]
        other_task.status = "blocked"
        sim.deferred_process_stage_tasks[(1, 11)] = {
            "target_machine": other_machine, "stage_id": 2,
        }
        sim.deferred_anomaly_tasks[(2, 0)] = other_machine
        sim.jobs[3].canceled_at = 10.0
        sim.jobs[3].tasks[0].status = "canceled"
        sim.deferred_anomaly_tasks[(3, 0)] = recovered
        sim.jobs[4].canceled_at = 10.0
        sim.jobs[4].tasks[10].status = "canceled"
        sim.deferred_process_stage_tasks[(4, 10)] = {
            "target_machine": recovered, "stage_id": 2,
        }
        sim.pending_manual_order_jobs.update({5, 6})
        sim.jobs[5].tasks[0].status = sim.jobs[6].tasks[10].status = "blocked"
        sim.deferred_anomaly_tasks[(5, 0)] = recovered
        sim.deferred_process_stage_tasks[(6, 10)] = {
            "target_machine": recovered, "stage_id": 2,
        }
        released = sim._releaseDeferredTasksForMachine(recovered, 20.0)
        self.assertEqual(released, [first, stage_task])
        self.assertEqual((first.current_location_machine, first.planned_start), (2, 99.0))
        self.assertEqual((stage_task.current_location_machine, stage_task.planned_start), (1, 101.0))
        self.assertEqual(first.ready_not_before, 20.0)
        self.assertEqual(stage_task.status, "pending")
        self.assertEqual(other_task.status, "blocked")
        self.assertEqual(sim.deferred_anomaly_tasks[(2, 0)], other_machine)
        self.assertEqual(sim.deferred_process_stage_tasks[(1, 11)]["target_machine"], other_machine)
        self.assertEqual(sim.jobs[3].tasks[0].status, "canceled")
        self.assertEqual(sim.jobs[4].tasks[10].status, "canceled")
        self.assertEqual(sim.jobs[5].tasks[0].status, "blocked")
        self.assertEqual(sim.jobs[6].tasks[10].status, "blocked")
        self.assertIn((5, 0), sim.deferred_anomaly_tasks)
        self.assertIn((6, 10), sim.deferred_process_stage_tasks)

    def test_defer_unavailable_skips_pending_manual_orders_and_release_clears_stale(self):
        sim = self.simulator
        staged = sim.stageOrderInsertForManualApproval(
            current_time=10.0,
            seed=42,
            order_source="manual",
            job_count=1,
        )
        job_id = staged["job_ids"][0]
        job = sim.jobs[job_id]
        single_machine_task = next(
            task
            for task in job.tasks
            if task.stage_id == 1 and len(task.eligible_machines) == 1
        )
        machine_id = single_machine_task.eligible_machines[0]
        sim.machines[machine_id].machine_status = "failed"
        sim.machines[machine_id].recovery_time = 25.0

        deferred = sim.deferUnavailableTasks(current_time=12.0)

        self.assertNotIn((job_id, single_machine_task.operation_id), deferred)
        self.assertNotIn(
            (job_id, single_machine_task.operation_id),
            sim.deferred_anomaly_tasks,
        )

        # Even if a stale deferral existed on a held job, releasing the order purges it.
        sim.deferred_anomaly_tasks[(job_id, single_machine_task.operation_id)] = machine_id
        sim.releasePendingManualOrderJobs([job_id], current_time=30.0)
        self.assertNotIn(job_id, sim.pending_manual_order_jobs)
        self.assertNotIn(
            (job_id, single_machine_task.operation_id),
            sim.deferred_anomaly_tasks,
        )

    def test_material_inventory_and_consumption_are_loaded(self):
        for process in self.source["processes"]:
            process_id = process["id"]
            inventory = json.loads(
                Path(process["material_inventory_file"]).read_text(
                    encoding="utf-8"
                )
            )
            consumption = json.loads(
                Path(process["material_consumption_file"]).read_text(
                    encoding="utf-8"
                )
            )
            for machine_record in inventory["machines"]:
                global_machine_id = (
                    process["machine_offset"]
                    + machine_record["machine_id"]
                    - 1
                )
                expected_materials = {
                    item["material_id"]: item["quantity"]
                    for item in machine_record["materials"]
                }
                self.assertEqual(
                    self.simulator.machines[global_machine_id].materials,
                    expected_materials,
                )

            for job_record in consumption["jobs"]:
                job = self.simulator.jobs[job_record["job_id"]]
                loaded = job.material_consumption[process_id]
                if process_id == 1:
                    expected_job_materials = {
                        item["material_id"]: item["quantity"]
                        for item in job_record["materials"]
                    }
                    self.assertEqual(
                        loaded["job_materials"],
                        expected_job_materials,
                    )
                    self.assertEqual(loaded["tasks"], {})
                    continue
                for task_record in job_record["tasks"]:
                    expected_task_materials = {
                        item["material_id"]: item["quantity"]
                        for item in task_record["materials"]
                    }
                    task = next(
                        task
                        for task in job.tasks
                        if (
                            task.stage_id == process_id
                            and task.stage_operation_id
                            == task_record["stage_operation_id"]
                        )
                    )
                    self.assertEqual(
                        task.material_consumption,
                        expected_task_materials,
                    )
                    self.assertEqual(
                        loaded["tasks"][
                            task_record["stage_operation_id"]
                        ],
                        expected_task_materials,
                    )

    def test_stage_finish_releases_next_process_lazily(self):
        job = self.simulator.jobs[0]
        stage_finish_event = self._advance_to_first_stage_finish(
            job.job_id
        )
        self.assertEqual(stage_finish_event.from_stage, 1)
        self.assertEqual(stage_finish_event.to_stage, 2)
        self.assertEqual(
            job.tasks[stage_finish_event.result[
                "released_operation_id"
            ]].status,
            "blocked",
        )
        self.assertFalse(
            any(
                operation.job_id == job.job_id
                and operation.stage_id == 2
                for operation in self.simulator.planned_operations
            )
        )

        batch_event = self._advance_to_stage_batch(2, job.job_id)
        self.assertIn(job.job_id, batch_event.job_ids)
        self.assertEqual(
            batch_event.timestamp,
            stage_finish_event.result["batch_scheduled_for"],
        )

        predecessor = job.tasks[stage_finish_event.result[
            "released_operation_id"
        ] - 1]
        first_stage2 = job.tasks[
            stage_finish_event.result["released_operation_id"]
        ]
        planned = next(
            operation
            for operation in self.simulator.planned_operations
            if (
                operation.job_id == job.job_id
                and operation.operation_id
                == first_stage2.operation_id
            )
        )
        self.assertEqual(len(first_stage2.transport_segments), 1)
        segment = first_stage2.transport_segments[0]
        self.assertTrue(segment["completed"])
        self.assertEqual(segment["transport_time"], 2)
        self.assertEqual(planned.transport_time, 2)
        self.assertEqual(planned.transport_segments, [segment])
        self.assertEqual(planned.source_machine, predecessor.assigned_machine)
        self.assertGreaterEqual(
            planned.start_time,
            predecessor.actual_end + 2,
        )
        historical_event = next(
            event
            for event in batch_event.materialized_events
            if (
                isinstance(event, TransportFinishEvent)
                and event.job_id == job.job_id
                and event.operation_id == first_stage2.operation_id
            )
        )
        self.assertTrue(historical_event.historical)
        self.assertEqual(
            historical_event.timestamp,
            first_stage2.transport_end,
        )
        self.assertEqual(
            historical_event.transport_start,
            first_stage2.transport_start,
        )

    def test_nearby_stage_finishes_share_one_schedule_batch(self):
        self.simulator.process_stage_batch_window = 1000.0

        batch_event = self._advance_to_stage_batch(2)

        self.assertGreaterEqual(batch_event.job_count, 2)
        self.assertEqual(
            batch_event.job_count,
            len(batch_event.job_ids),
        )
        self.assertGreater(
            batch_event.result["planned_operation_count"],
            batch_event.job_count,
        )
        self.assertEqual(
            {
                operation.job_id
                for operation in self.simulator.planned_operations
                if operation.stage_id == 2
            },
            set(batch_event.job_ids),
        )

    def test_process_batches_apply_to_all_following_processes(self):
        self.simulator.process_stage_batch_window = 20.0
        multi_job_stages = set()

        while self.simulator.event_queue and multi_job_stages != {2, 3, 4}:
            event = self.simulator.event_queue.pop(0)
            self.simulator.curr_time = event.timestamp
            self.simulator.handleEvent(event)
            self.simulator.updateEventQueue()
            if (
                isinstance(event, ProcessStageBatchScheduleEvent)
                and event.job_count > 1
            ):
                multi_job_stages.add(event.stage_id)

        self.assertEqual(multi_job_stages, {2, 3, 4})

    def test_reoptimization_scope_keeps_other_process_queues(self):
        self._advance_to_first_stage_release(0)
        scoped_stage = 2
        scoped_machine_ids = {
            machine.machine_id
            for machine in self.simulator.machines
            if machine.stage_id == scoped_stage
        }

        def queue_snapshot(machine_ids):
            return {
                machine_id: [
                    (
                        operation.job_id,
                        operation.operation_id,
                        operation.start_time,
                        operation.end_time,
                    )
                    for operation in self.simulator.machines[
                        machine_id
                    ].pending_operations
                ]
                for machine_id in sorted(machine_ids)
            }

        other_machine_ids = {
            machine.machine_id
            for machine in self.simulator.machines
            if machine.stage_id != scoped_stage
        }
        before = queue_snapshot(other_machine_ids)
        unrelated_finish_event = JobFinishEvent(
            self.simulator.newEventId(),
            self.simulator.curr_time + 100,
            1,
        )
        self.simulator.event_queue.append(unrelated_finish_event)
        assignments = self.simulator._greedyUnfinishedAssignments(
            stage_ids={scoped_stage}
        )

        result = self.simulator.reoptimizeUnfinishedOperations(
            assignments,
            current_time=self.simulator.curr_time,
            stage_ids={scoped_stage},
        )

        self.assertEqual(
            queue_snapshot(other_machine_ids),
            before,
        )
        self.assertIn(
            unrelated_finish_event,
            self.simulator.event_queue,
        )
        self.assertEqual(result["process_ids"], [scoped_stage])
        self.assertTrue(
            all(
                machine_id in scoped_machine_ids
                for machine_id in assignments.values()
            )
        )

    def test_drl_reoptimization_uses_selected_process_dataset(self):
        self._advance_to_first_stage_release(0)
        process = next(
            item
            for item in self.source["processes"]
            if item["id"] == 2
        )
        offset = process["machine_offset"]
        requests = []
        schedule = []
        for job in self.simulator.jobs:
            for task in job.tasks:
                if (
                    task.stage_id != 2
                    or task.status not in {"pending", "scheduled"}
                ):
                    continue
                global_machine_id = min(task.eligible_machines)
                schedule.append(
                    {
                        "job_id": job.job_id,
                        "operation_index": task.stage_operation_id,
                        "machine_id": global_machine_id - offset,
                    }
                )

        class FakeScheduler:
            def predict(self, request):
                requests.append(request)
                return {
                    "model": "fake-stage2.pt",
                    "num_samples": request["num_samples"],
                    "objectives": {"makespan": 100},
                    "schedule": schedule,
                }

        manager = SimulationManager(
            DEFAULT_CONFIG_PATH,
            speed=2,
            realtime=False,
            scheduler_factory=FakeScheduler,
        )
        manager.simulator = self.simulator
        manager.selected_source = self.source
        manager.state.prepare(2)
        manager.state.set_running(self.simulator)

        result = manager.reoptimize(
            process_id=2,
            num_samples=1,
            seed=3,
        )

        self.assertEqual(result["process_ids"], [2])
        self.assertEqual(len(requests), 1)
        self.assertEqual(
            requests[0]["raw_lines"].splitlines()[0].split()[1],
            str(process["num_machines"]),
        )

    def test_hls_reoptimization_uses_selected_process_dataset(self):
        self._advance_to_first_stage_release(0)
        process = next(
            item
            for item in self.source["processes"]
            if item["id"] == 2
        )
        offset = process["machine_offset"]
        schedule = []
        for job in self.simulator.jobs:
            for task in job.tasks:
                if (
                    task.stage_id != 2
                    or task.status not in {"pending", "scheduled"}
                ):
                    continue
                global_machine_id = min(task.eligible_machines)
                schedule.append(
                    {
                        "job_id": job.job_id,
                        "operation_index": task.stage_operation_id,
                        "machine_id": global_machine_id - offset,
                    }
                )
        requests = []

        class FakeHlsScheduler:
            def predict(self, request):
                requests.append(request)
                return {
                    "model": "fake-stage2-hls",
                    "objectives": {"makespan": 100},
                    "runtime_seconds": 0.01,
                    "seed": request["seed"],
                    "additional_data_used": False,
                    "schedule": schedule,
                }

        other_machine_ids = {
            machine.machine_id
            for machine in self.simulator.machines
            if machine.stage_id != 2
        }
        queues_before = {
            machine_id: list(
                self.simulator.machines[machine_id].pending_operations
            )
            for machine_id in other_machine_ids
        }
        manager = SimulationManager(
            DEFAULT_CONFIG_PATH,
            speed=2,
            realtime=False,
            hls_scheduler_factory=FakeHlsScheduler,
        )
        manager.simulator = self.simulator
        manager.selected_source = self.source
        manager.state.prepare(2)
        manager.state.set_running(self.simulator)

        result = manager.hls_reoptimize(
            process_id=2,
            seed=3,
        )

        self.assertEqual(result["process_ids"], [2])
        self.assertEqual(len(requests), 1)
        self.assertEqual(
            requests[0]["raw_lines"].splitlines()[0].split()[1],
            str(process["num_machines"]),
        )
        scoped_tasks = [
            task
            for job in self.simulator.jobs
            for task in job.tasks
            if (
                task.stage_id == 2
                and task.status in {"pending", "scheduled"}
            )
        ]
        self.assertTrue(scoped_tasks)
        self.assertTrue(
            all(
                offset
                <= task.assigned_machine
                < offset + process["num_machines"]
                for task in scoped_tasks
            )
        )
        self.assertEqual(
            {
                machine_id: self.simulator.machines[
                    machine_id
                ].pending_operations
                for machine_id in other_machine_ids
            },
            queues_before,
        )

    def test_drl_lns_reoptimization_uses_selected_process_dataset(self):
        self._advance_to_first_stage_release(0)
        process = next(
            item
            for item in self.source["processes"]
            if item["id"] == 2
        )
        offset = process["machine_offset"]
        schedule = []
        for job in self.simulator.jobs:
            for task in job.tasks:
                if (
                    task.stage_id != 2
                    or task.status not in {"pending", "scheduled"}
                ):
                    continue
                schedule.append(
                    {
                        "job_id": job.job_id,
                        "operation_index": task.stage_operation_id,
                        "machine_id": (
                            min(task.eligible_machines) - offset
                        ),
                    }
                )
        requests = []

        def fake_drl_lns_solver(**request):
            requests.append(request)
            return {
                "method": "DRL-LNS",
                "model": "save_best_15_8_110.pt",
                "lns_policy": "lns_policy_15_8.pt",
                "objectives": {
                    "makespan": 100,
                    "energy": 200,
                    "penalty": 30,
                },
                "delivery_cost": 30,
                "runtime_seconds": 0.1,
                "delivery_cost_used": True,
                "schedule": schedule,
            }

        other_machine_ids = {
            machine.machine_id
            for machine in self.simulator.machines
            if machine.stage_id != 2
        }
        queues_before = {
            machine_id: list(
                self.simulator.machines[machine_id].pending_operations
            )
            for machine_id in other_machine_ids
        }
        manager = SimulationManager(
            DEFAULT_CONFIG_PATH,
            speed=2,
            realtime=False,
            drl_lns_solver_factory=fake_drl_lns_solver,
        )
        manager.simulator = self.simulator
        manager.selected_source = self.source
        manager.state.prepare(2)
        manager.state.set_running(self.simulator)

        result = manager.lns_reoptimize(
            process_id=2,
            seed=7,
            num_samples=1,
            max_iters=2,
        )

        self.assertTrue(result["success"])
        self.assertEqual(result["optimizer"], "drl_lns")
        self.assertEqual(result["process_ids"], [2])
        self.assertTrue(result["delivery_cost_used"])
        self.assertEqual(
            result["drl_lns_objectives"]["makespan"],
            100,
        )
        self.assertEqual(
            result["drl_lns_assignment_count"],
            result["unfinished_task_count"],
        )
        self.assertEqual(len(requests), 1)
        self.assertEqual(requests[0]["process_id"], 2)
        self.assertEqual(
            requests[0]["raw_file"],
            process["raw_file"],
        )
        self.assertEqual(
            requests[0]["additional_file"],
            process["additional_file"],
        )
        self.assertEqual(
            requests[0]["delivery_cost_file"],
            process["delivery_cost_file"],
        )
        self.assertEqual(requests[0]["seed"], 7)
        self.assertEqual(requests[0]["num_samples"], 1)
        self.assertEqual(requests[0]["lns_options"]["max_iters"], 2)
        scoped_tasks = [
            task
            for job in self.simulator.jobs
            for task in job.tasks
            if (
                task.stage_id == 2
                and task.status in {"pending", "scheduled"}
            )
        ]
        self.assertTrue(scoped_tasks)
        self.assertTrue(
            all(
                offset
                <= task.assigned_machine
                < offset + process["num_machines"]
                for task in scoped_tasks
            )
        )
        self.assertEqual(
            {
                machine_id: self.simulator.machines[
                    machine_id
                ].pending_operations
                for machine_id in other_machine_ids
            },
            queues_before,
        )

    def test_process_prediction_maps_local_machine_to_global_pool(self):
        manager = SimulationManager(
            DEFAULT_CONFIG_PATH,
            speed=2,
            realtime=False,
            anomaly_handling_enabled=True,
        )
        manager.simulator = self.simulator
        manager.selected_source = self.source
        manager.state.prepare(2)
        manager.state.set_running(self.simulator)

        result = manager.handle_prediction_alarms(
            1800,
            [{"machine_id": 0, "is_alarm": True}],
            process_id=2,
        )

        self.assertEqual(result["injected_machine_ids"], [8])
        self.assertEqual(
            self.simulator.machines[8].stage_id,
            2,
        )
        self.assertEqual(
            self.simulator.machines[8].local_machine_id,
            1,
        )

    def test_dynamic_job_keeps_all_four_processes(self):
        result = self.simulator.submitRandomJobsAndReoptimize(
            current_time=20,
            seed=7,
            order_source="manual",
        )
        new_job = self.simulator.jobs[result["new_jobs"][-1]["job_id"]]

        self.assertEqual(len(result["new_jobs"]), 7)
        self.assertEqual(
            sorted({task.stage_id for task in new_job.tasks}),
            [1, 2, 3, 4],
        )
        self.assertEqual(
            new_job.operation_count,
            self.simulator.jobs[0].operation_count,
        )
        self.assertEqual(
            set(new_job.material_consumption),
            {1, 2, 3, 4},
        )
        self.assertTrue(
            all(
                isinstance(task.material_consumption, dict)
                for task in new_job.tasks
            )
        )

    def test_runtime_status_does_not_change_plan_revision(self):
        manager = SimulationManager(
            DEFAULT_CONFIG_PATH,
            speed=2,
            realtime=False,
        )
        manager.simulator = self.simulator
        manager.selected_source = self.source
        manager.state.prepare(2)
        manager.state.set_running(self.simulator)
        initial_revision = manager.state.plan_revision
        first_task = self.simulator.jobs[0].tasks[0]

        first_task.status = "completed"
        manager.state._update_simulator(self.simulator)
        self.assertEqual(
            manager.state.plan_revision,
            initial_revision,
        )

        first_plan = next(
            operation
            for operation in self.simulator.planned_operations
            if (
                operation.job_id == first_task.job_id
                and operation.operation_id
                == first_task.operation_id
            )
        )
        first_plan.machine_id += 1
        manager.state._update_simulator(self.simulator)
        self.assertGreater(
            manager.state.plan_revision,
            initial_revision,
        )

    def test_stale_high_ready_time_drops_and_does_not_bias_batch_machine_choice(self):
        sim = self.simulator
        task = sim.jobs[0].tasks[0]
        m0, m1 = task.eligible_machines[0], task.eligible_machines[1]
        # Force deterministic processing advantage on m0 and clear queues
        task.processing_times[m0] = 5
        task.processing_times[m1] = 6
        sim.jobs[0].operation_times[0][m0] = 5
        sim.jobs[0].operation_times[0][m1] = 6
        for m in (sim.machines[m0], sim.machines[m1]):
            m.clearPendingOperations()
        sim.machines[m0].ready_time = 1000.0
        sim.machines[m1].ready_time = 0.0

        selected = sim._estimateBatchMachine(0, 0, fallback_time=0.0, not_before=0.0)
        self.assertEqual(selected, m0)

        # Also verify _startReadyOperationIfPossible lets stale ready_time drop
        sim.curr_time = 10.0
        sim.machines[m0].machine_status = "scheduled"
        sim.jobs[0].ready_time = 0.0
        op = PlannedOperation(
            job_id=0, operation_id=0, machine_id=m0, start_time=50.0, end_time=55.0
        )
        task.status = "scheduled"
        task.actual_start = None
        task.actual_end = None
        task.ready_not_before = None
        task.assigned_machine = m0
        task.transport_completed = True
        sim.machines[m0].enqueueOperation(op)
        sim.machines[m0].ready_time = 1000.0
        self.assertTrue(sim._startReadyOperationIfPossible(m0, current_time=10.0))
        self.assertEqual(sim.machines[m0].ready_time, 15.0)

    def test_runtime_backlog_propagates_delayed_processing_and_respects_degraded(self):
        sim = self.simulator
        m_id = sim.jobs[0].tasks[0].eligible_machines[0]
        sim.machines[m_id].clearPendingOperations()
        for j in sim.jobs:
            for t in j.tasks:
                t.status = "pending"
                t.actual_start = None
                t.actual_end = None
                t.assigned_machine = None

        # Op (0,0) is currently processing on m_id and delayed until t=100
        active_task = sim.jobs[0].tasks[0]
        active_task.status = "processing"
        active_task.assigned_machine = m_id
        active_task.actual_start = 0.0
        active_task.planned_end = 100.0

        # Op (1,0) is queued behind it with stale plan [10, 20] and dur=10
        queued_task = sim.jobs[1].tasks[0]
        queued_task.processing_times[m_id] = 10
        queued_task.status = "scheduled"
        queued_task.assigned_machine = m_id
        sim.machines[m_id].enqueueOperation(
            PlannedOperation(
                job_id=1, operation_id=0, machine_id=m_id, start_time=10.0, end_time=20.0
            )
        )
        sim.machines[m_id].ready_time = 20.0

        backlog = sim._machineRuntimeBacklogTime(m_id, current_time=50.0)
        self.assertEqual(backlog, 110.0)

        # Degraded machine does not stall until recovery_time; scales active duration before recovery
        sim.machines[m_id].clearPendingOperations()
        active_task.status = "pending"
        active_task.actual_start = None
        active_task.planned_end = None
        sim.machines[m_id].machine_status = "degraded"
        sim.machines[m_id].recovery_time = 200.0
        queued_task.status = "scheduled"
        sim.machines[m_id].enqueueOperation(
            PlannedOperation(
                job_id=1, operation_id=0, machine_id=m_id, start_time=50.0, end_time=60.0
            )
        )
        degraded_backlog = sim._machineRuntimeBacklogTime(m_id, current_time=50.0)
        self.assertGreater(degraded_backlog, 60.0)
        self.assertLess(degraded_backlog, 200.0)

    def test_cross_batch_stage_scheduling_maintains_monotonic_fifo_and_schedule_operation_consistency(self):
        sim = self.simulator
        for job in sim.jobs[:4]:
            for t in job.tasks:
                if t.stage_id == 1:
                    t.status = "completed"
                    t.actual_start = 0.0
                    t.actual_end = 10.0
                    t.assigned_machine = t.eligible_machines[0]
                elif t.stage_id == 2:
                    t.status = "blocked"
        # First batch at t=20 schedules job 0 & 1 into stage 2
        sim.scheduleProcessStageBatch({0: 20.0, 1: 20.0}, stage_id=2, timestamp=20.0)
        # Start heads at their planned start times (previously overwrote ready_time!)
        for m in sim.machines:
            if m.stage_id == 2 and len(m.pending_operations) >= 1:
                head = m.pending_operations[0]
                t_head = sim.jobs[head.job_id].tasks[head.operation_id]
                t_head.transport_completed = True
                sim._startReadyOperationIfPossible(
                    m.machine_id, current_time=max(20.0, float(head.start_time))
                )
        # Second batch at t=30 schedules job 2 & 3 into stage 2
        sim.scheduleProcessStageBatch({2: 30.0, 3: 30.0}, stage_id=2, timestamp=30.0)

        for m in sim.machines:
            if m.stage_id != 2:
                continue
            starts = [op.start_time for op in m.pending_operations]
            self.assertEqual(starts, sorted(starts))
            for prev_op, next_op in zip(m.pending_operations, m.pending_operations[1:]):
                self.assertGreaterEqual(next_op.start_time + 1e-9, prev_op.end_time)
            self.assertEqual(
                [[op.job_id, op.operation_id] for op in m.pending_operations],
                list(sim.scheduled_operations[m.machine_id]),
            )

        # Even if head starts late (overlapping its stale follower), next batch appends past propagated tail
        delayed_machine = next(
            m for m in sim.machines if m.stage_id == 2 and len(m.pending_operations) >= 2
        )
        delayed_head = delayed_machine.pending_operations[0]
        delayed_tail = delayed_machine.pending_operations[-1]
        late_start = float(delayed_tail.start_time) + 5.0
        delayed_head.start_time = late_start
        delayed_head.end_time = late_start + (
            sim.jobs[delayed_head.job_id].tasks[delayed_head.operation_id].processing_times[delayed_machine.machine_id]
        )
        backlog_after_delay = sim._machineRuntimeBacklogTime(
            delayed_machine.machine_id, current_time=late_start
        )
        self.assertGreater(backlog_after_delay, delayed_tail.end_time)

        # Direct scheduleOperation also obeys live FIFO backlog even if ready_time is stale low
        target_task = sim.jobs[4].tasks[0]
        m_id = target_task.eligible_machines[0]
        for other_m in target_task.eligible_machines:
            sim.jobs[4].operation_times[0][other_m] = 100
        sim.jobs[4].operation_times[0][m_id] = 7
        sim.machines[m_id].clearPendingOperations()
        sim.scheduled_operations[m_id] = []
        queued = sim.jobs[5].tasks[0]
        queued.status = "scheduled"
        queued.assigned_machine = m_id
        queued.ready_not_before = 50.0
        queued.processing_times[m_id] = 15
        sim.machines[m_id].enqueueOperation(
            PlannedOperation(job_id=5, operation_id=0, machine_id=m_id, start_time=50.0, end_time=65.0)
        )
        sim.scheduled_operations[m_id].append([5, 0])
        sim.machines[m_id].ready_time = 10.0  # stale low!
        sim.scheduleOperation(4, 0, timestamp=5.0)
        self.assertGreaterEqual(target_task.planned_start, 65.0 - 1e-9)
        self.assertEqual(
            [[op.job_id, op.operation_id] for op in sim.machines[m_id].pending_operations],
            [[5, 0], [4, 0]],
        )


if __name__ == "__main__":
    unittest.main()
