"""Unit tests for Mode L2 state machine, dual-metric evaluator, and V3.2 redlines."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import unittest
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from simulator import management_efficiency_feat_1c66547 as feat_me
from simulator.anomaly_tracking import (
    DEFAULT_KPI_DEBOUNCE_STEPS,
    DEFAULT_MISS_DETECTION_DELAY,
    AnomalyEvalTrack,
    AnomalyLifecycleRecord,
    DualMetricEvaluator,
    serialize_records_csv,
    serialize_records_json,
)
from simulator.config import DEFAULT_CONFIG_PATH
from simulator.detection_data import MachineDetectionDataProvider
from simulator.event import (
    AnomalyDetectedEvent,
    ClosedLoopCommandApplyEvent,
    EventType,
    MachinePhysicalAnomalyEvent,
    MachineRecoveryEvent,
    ManualCommandApplyEvent,
    OperationFinishEvent,
    OperationStartEvent,
    OrderInsertEvent,
)
from simulator.human_control import ManualControlWorkflow
from simulator.simulator import EVENT_QUEUE_PRIORITIES, Simulator
from system.machine import ANOMALY_PRESERVED_STATUSES, Machine


class TestStageThreePreSolve(unittest.TestCase):
    def _bind(self, deterministic_mode=True):
        result = TestStage2Contracts._bind(
            self,
            deterministic_mode=deterministic_mode,
        )
        result[1].state.plan_revision = 0
        result[1].state.status = "running"
        result[1].state.plan = []
        return result

    @staticmethod
    def _scheduler(sim):
        from HLS_test.hls_engine import HLSDeploymentEngine
        engine = object.__new__(HLSDeploymentEngine)

        def predict(request):
            _, dimensions = engine._normalize_raw(request["raw_lines"])
            schedule = []
            now = 0
            for jid, operations in enumerate(dimensions["jobs"]):
                for oid, options in enumerate(operations):
                    machine, duration = options[0]
                    schedule.append({"job_id": jid, "operation_index": oid,
                                     "machine_id": machine - 1, "start_time": now,
                                     "end_time": now + duration})
                    now += duration
            return {"success": True, "schedule": schedule, "objectives": {"makespan": now}}
        return SimpleNamespace(predict=Mock(side_effect=predict))

    def test_real_solver_time_enters_apply_timestamp_without_second_solve(self):
        runner, manager, sim, task, mid, state, _ = self._bind(
            deterministic_mode=False
        )
        scheduler = self._scheduler(sim)
        manager._get_hls_scheduler = lambda: scheduler
        manager.long_failure_reoptimization_method = "HLS"
        manager.reoptimize_command = Mock(side_effect=AssertionError("must not solve at apply"))
        manager._record_prepared_closed_loop_apply = Mock()
        now = float(sim.curr_time)
        sim.handleEvent(MachinePhysicalAnomalyEvent(
            sim.newEventId(), now, mid, "long_failure", 30, source_anomaly_id="timed"))
        with patch.object(feat_me.time, "perf_counter", side_effect=[10.0, 10.06]):
            sim.handleEvent(AnomalyDetectedEvent(
                sim.newEventId(), now + 1, mid, source_anomaly_id="timed",
                payload={"pred_anomaly_type": "long_failure", "pred_recommended_duration": 30,
                         "pred_disposal_method": "reoptimize", "measured_inference_ms": 30, "kg_ms": 10}))
        event = next(e for e in sim.event_queue if isinstance(e, ClosedLoopCommandApplyEvent))
        plan = sim.pending_closed_loop_commands["timed"]["prepared_plan"]
        self.assertTrue(event.payload["pre_solved"])
        self.assertNotIn("prepared_plan", event.payload)
        from simulator.run_log import SimulationRunLogger
        json.dumps(SimulationRunLogger._event_data(None, event), allow_nan=False)
        self.assertNotIn("applied", plan)
        self.assertAlmostEqual(event.payload["solver_ms"], 60)
        self.assertAlmostEqual(event.payload["wall_ms"], 100)
        self.assertAlmostEqual(event.timestamp, now + 1 + 100 / 60000)
        before_apply = {key: sim.jobs[key[0]].tasks[key[1]].assigned_machine
                        for key in plan["assignments"]}
        self.assertEqual(before_apply, plan["original_assignments"])
        sim.event_queue.remove(event)
        sim.curr_time = event.timestamp
        sim.handleEvent(event)
        self.assertTrue(event.result["applied"], event.result)
        self.assertEqual(scheduler.predict.call_count, 1)
        manager.reoptimize_command.assert_not_called()
        manager._record_prepared_closed_loop_apply.assert_called_once()
        self.assertAlmostEqual(state["anomaly_records"]["timed"].t_action, event.timestamp)
        self.assertFalse(sim.pending_closed_loop_commands)

    def test_deterministic_timing_preserves_wall_evidence_without_moving_schedule(self):
        runner, manager, sim, task, mid, state, _ = self._bind()
        scheduler = self._scheduler(sim)
        manager._get_hls_scheduler = lambda: scheduler
        manager.long_failure_reoptimization_method = "HLS"
        manager._record_prepared_closed_loop_apply = Mock()
        now = float(sim.curr_time)
        sim.handleEvent(MachinePhysicalAnomalyEvent(
            sim.newEventId(), now, mid, "long_failure", 30,
            source_anomaly_id="deterministic-timing",
        ))
        with patch.object(feat_me.time, "perf_counter", side_effect=[10.0, 10.06]):
            sim.handleEvent(AnomalyDetectedEvent(
                sim.newEventId(), now + 1, mid,
                source_anomaly_id="deterministic-timing",
                payload={
                    "pred_anomaly_type": "long_failure",
                    "pred_recommended_duration": 30,
                    "pred_disposal_method": "reoptimize",
                    "measured_inference_ms": 30,
                    "kg_ms": 10,
                },
            ))
        event = next(
            event
            for event in sim.event_queue
            if isinstance(event, ClosedLoopCommandApplyEvent)
        )
        self.assertAlmostEqual(event.timestamp, now + 1)
        self.assertAlmostEqual(event.payload["wall_ms"], 100)
        self.assertAlmostEqual(event.payload["delay_sim"], 0)
        self.assertTrue(event.payload["deterministic_timing"])
        record = state["anomaly_records"]["deterministic-timing"]
        self.assertAlmostEqual(record.measured_inference_ms, 30)
        self.assertAlmostEqual(record.kg_ms, 10)
        self.assertAlmostEqual(record.solver_ms, 60)

    def test_same_time_detections_share_one_solve_and_one_application(self):
        runner, manager, sim, task, mid, state, _ = self._bind()
        scheduler = self._scheduler(sim)
        manager._get_hls_scheduler = lambda: scheduler
        manager.long_failure_reoptimization_method = "HLS"
        manager._record_prepared_closed_loop_apply = Mock()
        other = sim.jobs[1].tasks[0].assigned_machine
        self.assertNotEqual(other, mid)
        now = float(sim.curr_time)
        detections = []
        for machine, source in ((mid, "batch-a"), (other, "batch-b")):
            sim.handleEvent(MachinePhysicalAnomalyEvent(
                sim.newEventId(), now, machine, "long_failure", 30, source_anomaly_id=source))
            if machine == other:
                blocked = sim.jobs[1].tasks[0]
                sim.handleEvent(OperationStartEvent(sim.newEventId(), now, blocked.job_id,
                                                    blocked.operation_id, other))
            event = AnomalyDetectedEvent(
                sim.newEventId(), now + 1, machine, source_anomaly_id=source,
                payload={"pred_anomaly_type": "long_failure", "pred_recommended_duration": 30,
                         "pred_disposal_method": "reoptimize"})
            detections.append(event)
            sim.addEvent(event)
        for index, event in enumerate(detections):
            sim.event_queue.remove(event)
            sim.curr_time = event.timestamp
            sim.handleEvent(event)
            self.assertEqual(scheduler.predict.call_count, index)
        commands = [e for e in sim.event_queue if isinstance(e, ClosedLoopCommandApplyEvent)]
        self.assertEqual(len(commands), 2)
        self.assertTrue(all(event.target_task_keys for event in commands))
        self.assertIs(sim.pending_closed_loop_commands["batch-a"]["prepared_plan"],
                      sim.pending_closed_loop_commands["batch-b"]["prepared_plan"])
        with patch.object(runner, "_apply_all_process_assignments",
                          wraps=runner._apply_all_process_assignments) as apply:
            for event in commands:
                sim.event_queue.remove(event)
                sim.curr_time = event.timestamp
                sim.handleEvent(event)
                self.assertTrue(event.result["applied"], event.result)
            self.assertEqual(apply.call_count, 1)
        self.assertEqual(scheduler.predict.call_count, 1)
        manager._record_prepared_closed_loop_apply.assert_called_once()
        self.assertFalse(sim.pending_closed_loop_commands)

    def test_prepare_preserves_processing_and_live_event_queue(self):
        runner, manager, sim, task, _, _, _ = self._bind()
        scheduler = self._scheduler(sim)
        deterministic_predict = Mock(side_effect=scheduler.predict.side_effect)
        scheduler = SimpleNamespace(
            predict=Mock(side_effect=AssertionError("wall-clock HLS must not be used")),
            predict_deterministic=deterministic_predict,
        )
        manager._get_hls_scheduler = lambda: scheduler
        before = (task.status, task.assigned_machine, task.actual_start, task.planned_end,
                  list(sim.event_queue), list(sim.planned_operations),
                  dict(sim.preferred_start_times), dict(sim.preferred_machine_assignments))
        plan = runner._prepare_closed_loop_plan(manager, "HLS", {}, sim.curr_time)
        after = (task.status, task.assigned_machine, task.actual_start, task.planned_end,
                 list(sim.event_queue), list(sim.planned_operations),
                 dict(sim.preferred_start_times), dict(sim.preferred_machine_assignments))
        self.assertEqual(before, after)
        self.assertNotIn((task.job_id, task.operation_id), plan["assignments"])
        self.assertEqual(
            deterministic_predict.call_args.args[0]["total_time_seconds"],
            5,
        )
        self.assertEqual(
            deterministic_predict.call_args.args[0]["seed"],
            42,
        )
        self.assertEqual(
            deterministic_predict.call_args.args[0]["max_iter_count"],
            runner.hls_iterations,
        )
        self.assertTrue(
            deterministic_predict.call_args.args[0]["deterministic_mode"],
        )
        scheduler.predict.assert_not_called()
        result = runner._apply_prepared_closed_loop_plan(manager, plan, sim.curr_time + .01)
        self.assertTrue(result["success"])
        self.assertEqual(before[:4], (task.status, task.assigned_machine,
                                     task.actual_start, task.planned_end))

    def test_failed_pre_solve_is_not_retried_and_releases_lock(self):
        _, manager, sim, _, mid, state, _ = self._bind()
        scheduler = SimpleNamespace(predict=Mock(return_value={"success": False}))
        manager._get_hls_scheduler = lambda: scheduler
        manager.long_failure_reoptimization_method = "HLS"
        manager.reoptimize_command = Mock(side_effect=AssertionError("no retry at apply"))
        now = sim.curr_time
        sim.handleEvent(MachinePhysicalAnomalyEvent(
            sim.newEventId(), now, mid, "long_failure", 30, source_anomaly_id="failed-plan"))
        sim.handleEvent(AnomalyDetectedEvent(
            sim.newEventId(), now + 1, mid, source_anomaly_id="failed-plan",
            payload={"pred_anomaly_type": "long_failure", "pred_recommended_duration": 30,
                     "pred_disposal_method": "reoptimize"}))
        event = next(e for e in sim.event_queue if isinstance(e, ClosedLoopCommandApplyEvent))
        sim.event_queue.remove(event)
        sim.handleEvent(event)
        self.assertIs(event.result["applied"], False)
        self.assertIn("successful plan", event.result["action_failed_reason"])
        self.assertIsNone(state["anomaly_records"]["failed-plan"].t_action)
        self.assertEqual(scheduler.predict.call_count, 1)
        manager.reoptimize_command.assert_not_called()
        self.assertFalse(sim.pending_closed_loop_commands)

    def test_shared_plan_cannot_accept_completed_targets(self):
        _, _, sim, task, mid, state, _ = self._bind()
        source = "completed-target"
        key = (task.job_id, task.operation_id)
        task.status = "completed"
        sim.machines[mid].machine_status = "failed"
        sim.machines[mid]._active_anomaly_id = source
        state["anomaly_records"][source] = AnomalyLifecycleRecord(
            machine_id=mid, source_anomaly_id=source, outcome="tp")
        plan = {"success": True, "applied": True, "original_assignments": {key: mid},
                "applied_assignments": {key: task.assigned_machine}, "receipt": {"success": True}}
        event = ClosedLoopCommandApplyEvent(sim.newEventId(), sim.curr_time + 1,
                                            source, mid, "reoptimize", [key], "reoptimize")
        sim.pending_closed_loop_commands[source] = {"machine_id": mid, "prepared_plan": plan}
        sim.handleEvent(event)
        self.assertIs(event.result["applied"], False)
        self.assertEqual(event.result["action_failed_reason"], "no_eligible_tasks_after_revalidation")
        self.assertFalse(sim.pending_closed_loop_commands)

    def test_missing_cached_plan_cannot_trigger_a_second_solver(self):
        _, manager, sim, task, mid, state, _ = self._bind()
        source = "missing-cache"
        sim.machines[mid].machine_status = "failed"
        sim.machines[mid]._active_anomaly_id = source
        state["anomaly_records"][source] = AnomalyLifecycleRecord(
            machine_id=mid, source_anomaly_id=source, outcome="tp")
        manager.reoptimize_command = Mock(side_effect=AssertionError("must not retry"))
        event = ClosedLoopCommandApplyEvent(sim.newEventId(), sim.curr_time + 1,
                                            source, mid, "reoptimize",
                                            [(task.job_id, task.operation_id)], "reoptimize",
                                            payload={"pre_solved": True})
        sim.handleEvent(event)
        self.assertIs(event.result["applied"], False)
        self.assertEqual(event.result["action_failed_reason"], "missing_pre_solved_plan")
        manager.reoptimize_command.assert_not_called()

    def test_malformed_mode_is_pending_instead_of_crashing_aggregation(self):
        result = feat_me.aggregate_comparison_results([
            {"success": False, "dataset_id": "invalid", "manual": {},
             "closed_loop": ["invalid mode result"]},
        ], expected_dataset_ids=["invalid"])
        self.assertIs(result["success"], False)
        self.assertEqual(result["status"], "pending_review")
        self.assertIs(result["target_met"], False)
        self.assertIs(result["overall_target_met"], False)

    def test_apply_preserves_locked_transport_commitment(self):
        from web_app import SimulationManager
        sim = Simulator(config_path=DEFAULT_CONFIG_PATH, speed=10, realtime=False)
        sim.log_tag = False
        sim.init()
        for job in sim.jobs:
            for pending in job.tasks:
                if pending.status == "blocked":
                    pending.status = "pending"
        for job in sim.jobs[1:]:
            job.ready_time = 2000
        assignments = sim._greedyUnfinishedAssignments()
        assignments[(0, 0)] = 4
        sim.reoptimizeUnfinishedOperations(assignments, current_time=0)
        sim.handleEvent(next(e for e in sim.event_queue if isinstance(e, OperationStartEvent)
                             and (e.job_id, e.operation_id) == (0, 0)))
        sim.curr_time = 1
        sim.startMachineAnomaly(4, "medium_failure", 20, current_time=1, disposal_method="migrate")
        task = sim.jobs[0].tasks[0]
        self.assertGreater(task.transport_end, sim.curr_time)
        manager = SimulationManager(config_path=DEFAULT_CONFIG_PATH, speed=10, realtime=False)
        manager.simulator = sim
        manager._get_hls_scheduler = lambda: self._scheduler(sim)
        runner = feat_me.ManagementEfficiencyRunner(DEFAULT_CONFIG_PATH)
        plan = runner._prepare_closed_loop_plan(manager, "HLS", {}, 1)
        plan["assignments"][(0, 0)] = next(m for m in task.eligible_machines
                                           if m not in {4, task.assigned_machine})
        before = (task.assigned_machine, task.transport_start, task.transport_end,
                  [dict(segment) for segment in task.transport_segments], task.committed_transport_energy)
        runner._apply_prepared_closed_loop_plan(manager, plan, 1.001)
        self.assertEqual(before, (task.assigned_machine, task.transport_start, task.transport_end,
                                 task.transport_segments, task.committed_transport_energy))


class TestStage2Contracts(unittest.TestCase):
    def _bind(self, kg_client=None, deterministic_mode=True):
        sim = _build_simple_simulator()
        task, machine_id = _find_processing_or_start_first(sim)
        manager = SimpleNamespace(simulator=sim, kg_client=kg_client,
                                  state=SimpleNamespace(lock=__import__("threading").Lock(),
                                                        _update_simulator=lambda _: None))
        runner = feat_me.ManagementEfficiencyRunner(DEFAULT_CONFIG_PATH)
        state = {"anomaly_records": {}}
        config = feat_me.default_comparison_config("AMJS.T2.001")
        config["method_options"]["HLS"]["deterministic_mode"] = bool(
            deterministic_mode
        )
        runner._bind_l2_handlers(manager, sim, config, "closed_loop", state, None)
        return runner, manager, sim, task, machine_id, state, config

    def test_ai_wrong_class_uses_prediction_and_real_kg_not_truth(self):
        for kg_decision, expected_type, expected_duration in (
            (None, "short_failure", 10),
            ({"decision": {"anomaly_type": "long_failure", "disposal_method": "reoptimize",
                           "recommended_duration": 30}}, "long_failure", 30),
        ):
            with self.subTest(kg_decision=kg_decision):
                kg = SimpleNamespace(enabled=True, infer=Mock(return_value=kg_decision))
                runner, manager, sim, task, mid, state, _ = self._bind(kg)
                now = float(sim.curr_time)
                with patch.object(runner, "_recalculate_unfinished_times", return_value={"applied": True}):
                    sim.handleEvent(MachinePhysicalAnomalyEvent(
                        sim.newEventId(), now, mid, "medium_failure", 9,
                        source_anomaly_id="truth", raw_true_class="hidden_truth",
                    ))
                    sim.handleEvent(AnomalyDetectedEvent(
                        sim.newEventId(), now + 1, mid, source_anomaly_id="truth",
                        anomaly_type="medium_failure", duration=20, raw_pred_class="Cooler_3",
                        payload={"pred_anomaly_type": "short_failure",
                                 "pred_recommended_duration": 10, "pred_disposal_method": "wait"},
                    ))
                rec = state["anomaly_records"]["truth"]
                self.assertEqual(rec.true_duration, 9)
                self.assertEqual(rec.repair_duration, expected_duration)
                self.assertEqual(sim.machines[mid].anomaly_type, expected_type)
                self.assertIsNone(rec.t_verified)
                self.assertIsNotNone(rec.t_plan)
                self.assertTrue(rec.batch_id)
                self.assertTrue(rec.scenario_id)
                self.assertNotIn("hidden_truth", json.dumps(kg.infer.call_args.args[0]))

    def test_failed_migrate_and_reoptimize_roll_back_and_unlock(self):
        for action, receipt in (("migrate", {"applied": False}),
                                ("reoptimize", {"success": False}), ("reoptimize", {})):
            with self.subTest(action=action, receipt=receipt):
                runner, manager, sim, task, mid, state, _ = self._bind()
                task.status = "pending"
                task.assigned_machine = mid
                task.ready_not_before = 99
                sim.machines[mid].machine_status = "failed"
                sim.machines[mid]._active_anomaly_id = "s"
                sim.machines[mid].recovery_time = 100
                state["anomaly_records"]["s"] = AnomalyLifecycleRecord(
                    source_anomaly_id="s", machine_id=mid, outcome="tp")
                sim.migrateInterruptedTasksSPT = Mock(return_value=receipt)
                manager.reoptimize_command = Mock(return_value=receipt)
                event = ClosedLoopCommandApplyEvent(sim.newEventId(), sim.curr_time + 1, "s", mid,
                                                    action, target_task_keys=[(task.job_id, task.operation_id)],
                                                    disposal_method=action)
                sim.pending_closed_loop_commands["s"] = {"machine_id": mid}
                sim.handleEvent(event)
                self.assertIs(event.result["applied"], False)
                self.assertIs(state["anomaly_records"]["s"].execution_accepted, False)
                self.assertIs(state["anomaly_records"]["s"].end_to_end_success, False)
                self.assertEqual(task.ready_not_before, 99)
                self.assertFalse(sim.pending_closed_loop_commands)

    def test_scheduler_and_web_mask_latent_physical_extension(self):
        from web_app import DashboardState
        _, _, sim, task, mid, _, _ = self._bind()
        original_end = task.planned_end
        sim.startUnnoticedMachineAnomaly(mid, "degraded", 10, "s", current_time=sim.curr_time)
        self.assertGreater(task.planned_end, original_end)
        view = sim.get_scheduler_visible_machine_view(mid)
        self.assertEqual(view["machine_status"], "processing")
        self.assertEqual(view["performance_factor"], 1)
        self.assertEqual(view["processing_task_planned_end"], original_end)
        dashboard = DashboardState()
        dashboard._update_simulator(sim)
        operation = next(p for p in dashboard.plan if
                         (p["job_id"], p["operation_id"]) == (task.job_id, task.operation_id))
        self.assertEqual(operation["end_time"], original_end)
        self.assertEqual(dashboard.machine_states[mid]["status"], "processing")

    def test_actual_recovery_callback_writes_verified_not_forecast(self):
        _, _, sim, _, mid, state, _ = self._bind()
        record = AnomalyLifecycleRecord(source_anomaly_id="s", machine_id=mid, outcome="tp",
                                        execution_accepted=True, t_recover=999)
        state["anomaly_records"]["s"] = record
        self.assertIsNone(record.t_verified)
        sim.machines[mid].machine_status = "repairing"
        sim.machines[mid]._active_anomaly_id = "s"
        event = MachineRecoveryEvent(sim.newEventId(), sim.curr_time + 5, mid, "short_failure",
                                     source_anomaly_id="s")
        sim.handleEvent(event)
        self.assertEqual(record.t_verified, event.timestamp)
        self.assertTrue(record.end_to_end_success)

    def test_horizon_fn_retained_and_queue_exhaustion_cleans_latent_state(self):
        provider = SimpleNamespace(
            events=lambda _: {"T": 100, "resolved_machine_id": 0, "events": [
                {"start": 8, "end": 15, "anomaly_type": "short_failure",
                 "recommended_duration": 10, "truth_event_id_template": "p1_m0_c{cycles}_8_15"}]},
            predict=lambda t, machine_count=1, **_: {"predictions": [
                {"machine_id": m, "is_alarm": False} for m in range(machine_count)]},
            kpi_thresholds=lambda: {"debounce_steps": 1},
        )
        fake = SimpleNamespace(default_dataset_id="AMJS.T2.001",
                               datasets_by_id={"AMJS.T2.001": {"processes": [{"id": 1, "machine_count": 1}]}},
                               detection_data_for_process=lambda _: provider)
        runner = feat_me.ManagementEfficiencyRunner(DEFAULT_CONFIG_PATH)
        config = feat_me.default_comparison_config("AMJS.T2.001")
        config["max_simulation_time"] = 10
        config["scenario"]["order_anomaly"]["insert_enabled"] = False
        with patch("web_app.SimulationManager", return_value=fake):
            manual, closed, meta, error = runner._build_l2_paired_event_plans(config, 20)
        self.assertIsNone(error)
        fns = [e for e in closed if e["type"] == "l2_anomaly_detected"]
        self.assertEqual(len(fns), 1)
        self.assertGreater(fns[0]["time"], 10)
        self.assertTrue(fns[0]["payload"]["truncated_at_horizon"])
        sim = _build_simple_simulator()
        state = {"anomaly_records": {}}
        manager = SimpleNamespace(simulator=sim)
        runner._bind_l2_handlers(manager, sim, config, "closed_loop", state, None)
        result = runner._run_scenario(manager, config, state, [], event_plan=closed)
        record = next(r for r in state["anomaly_records"].values() if r.source_anomaly_id == "p1_m0_c0_8_15")
        self.assertEqual(record.outcome, "fn")
        self.assertEqual(record.timeout_or_obsolete_reason, "truncated_by_max_simulation_time")
        self.assertFalse(result["completed"])
        self.assertFalse(sim.has_unnoticed_anomalies())
        self.assertFalse(sim.unnoticed_suspended_task_keys)
        sim2 = _build_simple_simulator()
        sim2.startUnnoticedMachineAnomaly(0, "short_failure", 10, "left")
        sim2.event_queue.clear()
        result2 = runner._run_scenario(SimpleNamespace(simulator=sim2), config, {}, [])
        self.assertEqual(result2["termination_reason"], "incomplete_queue_exhausted")
        self.assertFalse(sim2.has_unnoticed_anomalies())

    def test_mfddt_inference_header_and_legal_insufficient_evidence(self):
        provider = MachineDetectionDataProvider()
        provider.protocol = "mfddt"
        provider._get_json = Mock(return_value={"total_inference_ms": 7.5, "results": [
            {"machine_id": 0, "is_alarm": False, "data_quality": "insufficient_evidence"}]})
        batch = provider.predict()
        self.assertEqual(batch["total_inference_ms"], 7.5)
        self.assertEqual(batch["insufficient_evidence_count"], 1)
        self.assertIs(batch["predictions"][0]["is_alarm"], False)
        self.assertNotIn("detector", provider._get_json.call_args.args[1])

    def test_l2_quality_counter_warns_threshold_mismatch_but_only_unavailability_disables(self):
        provider = SimpleNamespace(events=lambda _: {"T": 100, "events": []},
                                   kpi_thresholds=lambda: {"debounce_steps": 2})
        fake = SimpleNamespace(default_dataset_id="AMJS.T2.001",
                               datasets_by_id={"AMJS.T2.001": {"processes": [{"id": 1, "machine_count": 1}]}},
                               detection_data_for_process=lambda _: provider)
        runner = feat_me.ManagementEfficiencyRunner(DEFAULT_CONFIG_PATH)
        config = feat_me.default_comparison_config("AMJS.T2.001")
        config["scenario"]["order_anomaly"]["insert_enabled"] = False
        provider.predict = lambda *_args, **_kwargs: {
            "insufficient_evidence_count": 1, "predictions": [{
                "machine_id": 0, "is_alarm": False, "data_quality": "insufficient_evidence",
            }]}
        with patch("web_app.SimulationManager", return_value=fake):
            _, _, metadata, error = runner._build_l2_paired_event_plans(config, 20)
        self.assertIsNone(error)
        self.assertTrue(metadata["summary"]["l2_mode_active"])
        self.assertTrue(metadata["summary"]["threshold_warnings"])
        self.assertGreater(metadata["summary"]["insufficient_evidence_counts"]["ai"], 0)
        provider.predict = lambda *_args, **_kwargs: {
            "available": False, "predictions": [{"available": False, "is_alarm": None, "error": "HTTP 503"}]}
        with patch("web_app.SimulationManager", return_value=fake):
            _, _, metadata, error = runner._build_l2_paired_event_plans(config, 20)
        self.assertIsNone(metadata)
        self.assertIn("detector_unavailable", error)

    def test_same_backend_source_keeps_global_ledgers_and_suspended_tasks_isolated(self):
        runner, manager, sim, task, mid, state, _ = self._bind()
        for machine_id in range(len(sim.machines), 51):
            sim.machines.append(Machine(machine_id, "idle", 0, {}, {}))
        source_id = "p1_m0_c0_1_4"
        other = sim.jobs[0].tasks[0]
        self.assertIsNot(other, task)
        other.assigned_machine = 50
        other.status = "pending"
        for machine_id in (mid, 50):
            sim.handleEvent(MachinePhysicalAnomalyEvent(
                sim.newEventId(), sim.curr_time, machine_id, "short_failure", 4,
                source_anomaly_id=source_id,
            ))
        sim.handleOperationStartEvent(OperationStartEvent(
            sim.newEventId(), sim.curr_time, other.job_id, other.operation_id, 50,
        ))
        self.assertEqual(len(state["anomaly_records"]), 2)
        self.assertTrue(other.suspended_unnoticed)
        with patch.object(runner, "_recalculate_unfinished_times", return_value={"applied": True}):
            sim.handleEvent(AnomalyDetectedEvent(
                sim.newEventId(), sim.curr_time + 1, mid, source_anomaly_id=source_id,
                payload={"pred_anomaly_type": "short_failure", "pred_recommended_duration": 10},
            ))
        self.assertTrue(other.suspended_unnoticed)
        self.assertIn((other.job_id, other.operation_id), sim.unnoticed_suspended_task_keys)
        self.assertIsNone(state["anomaly_records"][(50, source_id)].t_detected)

    def test_physical_preemption_cancels_old_manual_command_with_labor_retained(self):
        sim = _build_simple_simulator()
        workflow = ManualControlWorkflow(action_executor=Mock(return_value={"applied": True}))
        sim.manual_control_workflow = workflow
        sim.machines[0].machine_status = "degraded"
        sim.machines[0]._active_anomaly_id = "old"
        episode = workflow.on_machine_anomaly(sim, {
            "machine_id": 0, "anomaly_type": "degraded", "disposal_method": "degraded_continue",
            "source_anomaly_id": "old",
        }, 0)
        self.assertIn("verify", episode.phases)
        runner = feat_me.ManagementEfficiencyRunner(DEFAULT_CONFIG_PATH)
        runner._bind_l2_handlers(SimpleNamespace(simulator=sim), sim,
                                 feat_me.default_comparison_config("AMJS.T2.001"), "manual",
                                 {"anomaly_records": {}}, workflow)
        sim.handleEvent(MachinePhysicalAnomalyEvent(sim.newEventId(), 1, 0, "short_failure", 10,
                                                    source_anomaly_id="new"))
        self.assertEqual(episode.outcome, "obsolete")
        self.assertEqual(episode.preempted_by, "new")
        self.assertFalse(workflow._open_causes)
        self.assertTrue(any(getattr(e, "episode_id", None) == episode.episode_id and
                            type(e).__name__ == "ManualPhaseFinishEvent" for e in sim.event_queue))
        command = ManualCommandApplyEvent(sim.newEventId(), 2, episode.episode_id, episode.action_type)
        workflow.handle_event(sim, command)
        workflow.action_executor.assert_not_called()
        self.assertIs(command.result["applied"], False)

    def test_legacy_anomaly_and_full_plan_reject_without_mutation(self):
        sim = _build_simple_simulator()
        sim.startUnnoticedMachineAnomaly(0, "short_failure", 10, "s", current_time=0)
        before = [(e.id, e.timestamp, type(e)) for e in sim.event_queue]
        task_before = [(t.status, t.planned_start, t.planned_end) for j in sim.jobs for t in j.tasks]
        with self.assertRaises(ValueError):
            sim.startMachineAnomaly(0, "short_failure", 10, current_time=0)
        with self.assertRaises(RuntimeError):
            sim.applyModelSchedule([{"job_id": 0, "operation_id": 0}])
        with self.assertRaises(RuntimeError):
            sim.generatePlan()
        self.assertEqual(before, [(e.id, e.timestamp, type(e)) for e in sim.event_queue])
        self.assertEqual(task_before, [(t.status, t.planned_start, t.planned_end) for j in sim.jobs for t in j.tasks])
        recovery = MachineRecoveryEvent(999, 1, 0, "short_failure")
        self.assertIs(sim.handleMachineRecoveryEvent(recovery), False)
        self.assertEqual(sim.machines[0].machine_status, "unnoticed_stopped")

    def test_manual_empty_receipt_fails_and_preemption_obsoletes(self):
        sim = _build_simple_simulator()
        workflow = ManualControlWorkflow(action_executor=lambda *_: {})
        sim.machines[0]._active_anomaly_id = "old"
        ep = workflow.on_machine_anomaly(sim, {
            "machine_id": 0, "anomaly_type": "short_failure", "disposal_method": "wait",
            "source_anomaly_id": "old",
        }, 0)
        self.assertIsNotNone(ep)
        event = ManualCommandApplyEvent(99, 1, ep.episode_id, ep.action_type)
        workflow.handle_event(sim, event)
        self.assertIsNone(ep.t_apply)
        self.assertEqual(ep.outcome, "action_failed")
        self.assertFalse(workflow._open_causes)
        ep2 = workflow.on_machine_anomaly(sim, {
            "machine_id": 0, "anomaly_type": "short_failure", "disposal_method": "wait",
            "source_anomaly_id": "old", "anomaly_started_at": 2,
        }, 2)
        workflow.cancel_source_anomaly(sim, "old", "new", 3, machine_id=0)
        self.assertEqual(ep2.outcome, "obsolete")
        self.assertEqual(ep2.preempted_by, "new")
        self.assertFalse(workflow._open_causes)

    def test_manual_none_and_false_receipts_release_cause(self):
        for receipt in (None, {}, {"applied": False}):
            with self.subTest(receipt=receipt):
                sim = _build_simple_simulator()
                sim.machines[0]._active_anomaly_id = "s"
                workflow = ManualControlWorkflow(action_executor=lambda *_: receipt)
                episode = workflow.on_machine_anomaly(sim, {
                    "machine_id": 0, "anomaly_type": "short_failure", "disposal_method": "wait",
                    "source_anomaly_id": "s",
                }, 0)
                workflow.handle_event(sim, ManualCommandApplyEvent(sim.newEventId(), 1,
                                                                  episode.episode_id, episode.action_type))
                self.assertIsNone(episode.t_apply)
                self.assertIsNone(episode.t_action)
                self.assertTrue(episode.action_failed_reason)
                self.assertFalse(workflow._open_causes)

    def test_max_events_termination_also_cleans_unnoticed_state(self):
        sim = _build_simple_simulator()
        sim.startUnnoticedMachineAnomaly(0, "short_failure", 10, "s")
        runner = feat_me.ManagementEfficiencyRunner(DEFAULT_CONFIG_PATH)
        config = feat_me.default_comparison_config("AMJS.T2.001")
        with patch.object(feat_me, "MAX_SIMULATION_EVENTS", 0):
            result = runner._run_scenario(SimpleNamespace(simulator=sim), config, {}, [])
        self.assertEqual(result["termination_reason"], "max_events_exceeded")
        self.assertFalse(sim.has_unnoticed_anomalies())
        self.assertFalse(result["completed"])

    def test_reversed_creation_same_time_keeps_event_type_order(self):
        sim = _build_simple_simulator()
        command = ClosedLoopCommandApplyEvent(1, 5, "s", 0, "wait")
        detected = AnomalyDetectedEvent(2, 5, 0, source_anomaly_id="s")
        physical = MachinePhysicalAnomalyEvent(3, 5, 0, "short_failure", 10, source_anomaly_id="s")
        order = OrderInsertEvent(4, 5, 0)
        sim.event_queue = [command, detected, physical, order]
        sim.updateEventQueue()
        self.assertEqual(sim.event_queue, [order, physical, detected, command])

    def test_cache_complete_key_and_single_flight(self):
        provider = SimpleNamespace(predict=Mock(side_effect=lambda t, count=1, **kw: (
            time.sleep(0.02) or {"predictions": [{"machine_id": 0, "count": count, **kw}]}
        )))
        track = AnomalyEvalTrack()
        with ThreadPoolExecutor(max_workers=6) as pool:
            results = list(pool.map(lambda _: track.cached_predict(provider, 1, None, 5, 1), range(6)))
        self.assertEqual(provider.predict.call_count, 1)
        self.assertEqual(len(results), 6)
        track.cached_predict(provider, 1, None, 5, 2)
        track.cached_predict(provider, 1, None, 5, 2, include_truth=True)
        self.assertEqual(provider.predict.call_count, 3)
        other = SimpleNamespace(predict=Mock(return_value={"predictions": []}))
        track.cached_predict(other, 1, None, 5, 1)
        other.predict.assert_called_once()

    def test_reused_machine_truth_id_keeps_logical_matching_domain(self):
        track = AnomalyEvalTrack()
        raw = [{"start": 1, "end": 4, "resolved_machine_id": 0,
                "truth_event_id_template": "p1_m0_c{cycles}_1_4"}]
        truth = track.expand_truth_events(raw, 10, 10, 1, 50)
        truth += track.expand_truth_events(raw, 10, 10, 1, 0)
        reused = truth[0]
        self.assertEqual(reused["source_anomaly_id"], "p1_m0_c0_1_4")
        self.assertEqual((reused["requested_machine_id"], reused["global_machine_id"],
                          reused["resolved_machine_id"]), (50, 50, 0))
        result = track.evaluate_track(truth, [1], [{
            "process_id": 1, "machine_id": 50, "t": 1, "is_alarm": True,
            "fault_event_id": "p1_m0_c0_1_4",
        }], 10)
        self.assertEqual((result["tp_count"], result["fn_count"]), (1, 1))

    def test_legacy_preserves_payload_and_unavailable_is_not_normal(self):
        provider = MachineDetectionDataProvider()
        provider.protocol = "legacy"
        provider._get_json = Mock(side_effect=[
            {"is_alarm": False, "raw_pred_class": "normal", "custom": {"a": 1},
             "total_inference_ms": 4.5, "data_quality": "insufficient_evidence"},
            RuntimeError("HTTP 503"),
        ])
        batch = provider.predict(1, 2)
        self.assertEqual(batch["predictions"][0]["custom"], {"a": 1})
        self.assertEqual(batch["insufficient_evidence_count"], 1)
        failed = batch["predictions"][1]
        self.assertIs(failed["available"], False)
        self.assertIsNone(failed["is_alarm"])
        self.assertIn("503", failed["error"])


def _build_simple_simulator():
    """Create a deterministic small FJSP simulator with 3 jobs sharing machine 0."""
    sim = Simulator(config_path=DEFAULT_CONFIG_PATH, speed=10, realtime=False)
    sim.log_tag = False
    sim.init(
        file_path=str(DEFAULT_CONFIG_PATH.parent / "datasets/raw/AMJS.T2.001.fjs"),
        additional_file_path=str(
            DEFAULT_CONFIG_PATH.parent / "datasets/add/AMJS.T2.001.fjs"
        ),
    )
    return sim


def _find_processing_or_start_first(sim):
    """Advance simulator until one operation starts processing on some machine."""
    sim.updateEventQueue()
    for _ in range(50):
        if not sim.event_queue:
            break
        ev = sim.event_queue.pop(0)
        sim.curr_time = ev.timestamp
        sim.handleEvent(ev)
        sim.updateEventQueue()
        for job in sim.jobs:
            for task in job.tasks:
                if task.status == "processing" and task.actual_end is None:
                    return task, task.assigned_machine
    raise AssertionError("Failed to start any operation in simulator.")


class TestModeL2AndDualMetric(unittest.TestCase):
    def test_event_types_and_priorities_registered(self):
        self.assertEqual(EVENT_QUEUE_PRIORITIES[MachinePhysicalAnomalyEvent], 1)
        self.assertEqual(EVENT_QUEUE_PRIORITIES[AnomalyDetectedEvent], 1)
        self.assertEqual(EVENT_QUEUE_PRIORITIES[ClosedLoopCommandApplyEvent], 1)
        self.assertEqual(EVENT_QUEUE_PRIORITIES[MachineRecoveryEvent], 3)

        p_ev = MachinePhysicalAnomalyEvent(1, 10.0, 0, "short_failure", 10, source_anomaly_id="s1")
        d_ev = AnomalyDetectedEvent(2, 12.0, 0, source_anomaly_id="s1")
        c_ev = ClosedLoopCommandApplyEvent(3, 12.1, "s1", 0, "wait")
        r_ev = MachineRecoveryEvent(4, 22.0, 0, "short_failure", source_anomaly_id="s1")
        self.assertEqual(p_ev.getEventType(), EventType.MACHINE_PHYSICAL_ANOMALY)
        self.assertEqual(d_ev.getEventType(), EventType.ANOMALY_DETECTED)
        self.assertEqual(c_ev.getEventType(), EventType.CLOSED_LOOP_COMMAND_APPLY)
        self.assertEqual(r_ev.getEventType(), EventType.MACHINE_RECOVERY)
        self.assertEqual(r_ev.source_anomaly_id, "s1")

    def test_machine_three_methods_preserve_anomaly_statuses(self):
        for status in ANOMALY_PRESERVED_STATUSES:
            mach = Machine(0, status, 0.0, {}, {})
            mach.scheduleOperation(12.0)
            self.assertEqual(mach.machine_status, status)
            mach.addOperation(12.0)
            self.assertEqual(mach.machine_status, status)
            mach.finishOperation(15.0, 0)
            self.assertEqual(mach.machine_status, status)
            mach.finishOperation(15.0, 2)
            self.assertEqual(mach.machine_status, status)

        normal = Machine(1, "idle", 0.0, {}, {})
        normal.scheduleOperation(5.0)
        self.assertEqual(normal.machine_status, "scheduled")
        normal.addOperation(5.0)
        self.assertEqual(normal.machine_status, "busy")
        normal.finishOperation(10.0, 1)
        self.assertEqual(normal.machine_status, "scheduled")
        normal.finishOperation(12.0, 0)
        self.assertEqual(normal.machine_status, "idle")

    def test_unnoticed_stopped_blocks_new_task_and_reopt_preserves_state_and_order(self):
        sim = _build_simple_simulator()
        # Advance until a machine with >= 2 other pending op0 tasks has a processing task.
        sim.updateEventQueue()
        task0 = None
        m_id = None
        other_tasks = []
        for _ in range(100):
            if not sim.event_queue:
                break
            ev = sim.event_queue.pop(0)
            sim.curr_time = ev.timestamp
            sim.handleEvent(ev)
            sim.updateEventQueue()
            for job in sim.jobs:
                for task in job.tasks:
                    if task.status != "processing" or task.actual_end is not None:
                        continue
                    cand_m = task.assigned_machine
                    cands = [
                        t
                        for j in sim.jobs
                        for t in j.tasks
                        if (j.job_id, t.operation_id) != (task.job_id, task.operation_id)
                        and t.status in {"pending", "scheduled"}
                        and cand_m in t.eligible_machines
                        and t.operation_id == 0
                    ]
                    if len(cands) >= 2:
                        task0, m_id, other_tasks = task, cand_m, cands
                        break
                if task0 is not None:
                    break
            if task0 is not None:
                break
        self.assertIsNotNone(task0, "Expected a processing task on a machine with >=2 other op0 tasks")
        now = float(sim.curr_time) + 1.0
        sim.curr_time = now
        interrupted_key = (task0.job_id, task0.operation_id)

        # Intentionally place a HIGHER job_id before a LOWER job_id to verify arrival order!
        self.assertGreaterEqual(len(other_tasks), 2)
        other_tasks.sort(key=lambda t: t.job_id, reverse=True)
        arrived_first, arrived_second = other_tasks[0], other_tasks[1]
        k1 = (arrived_first.job_id, arrived_first.operation_id)
        k2 = (arrived_second.job_id, arrived_second.operation_id)

        res = sim.startUnnoticedMachineAnomaly(
            m_id,
            "medium_failure",
            15,
            source_anomaly_id="p1_m0_c0_10_24",
            current_time=now,
        )
        self.assertTrue(res["accepted"])
        self.assertFalse(res["physical_conflict"])
        self.assertEqual(sim.machines[m_id].machine_status, "unnoticed_stopped")
        self.assertIn(interrupted_key, sim.unnoticed_suspended_task_keys)
        self.assertTrue(task0.suspended_unnoticed)
        self.assertIsNone(task0.ready_not_before)
        self.assertTrue(math.isfinite(task0.planned_end))
        self.assertEqual(sim.machines[m_id].unnoticed_interrupted_task_key, interrupted_key)

        # View must mask unnoticed anomaly.
        view = sim.get_scheduler_visible_machine_view(m_id)
        self.assertIsNone(view["anomaly_type"])
        self.assertIsNone(view["recovery_time"])
        self.assertNotIn("unnoticed", view["machine_status"])

        # Arriving tasks must be intercepted (no穿模开工) and appended in arrival order (deduped).
        for arriving in (arrived_first, arrived_second, arrived_first):
            arriving.assigned_machine = m_id
            arriving.transport_completed = True
            started = sim.handleOperationStartEvent(
                OperationStartEvent(
                    sim.newEventId(),
                    now + 1.0,
                    arriving.job_id,
                    arriving.operation_id,
                    m_id,
                )
            )
            self.assertFalse(started)
            self.assertNotEqual(arriving.status, "processing")
            self.assertTrue(arriving.suspended_unnoticed)
            self.assertIsNone(arriving.ready_not_before)
            self.assertIn((arriving.job_id, arriving.operation_id), sim.unnoticed_suspended_task_keys)

        self.assertEqual(sim.machines[m_id].unnoticed_blocked_task_order, [k1, k2])

        # reoptimizeUnfinishedOperations must NOT raise ValueError and must NOT flatten unnoticed_*!
        assignments = sim._greedyUnfinishedAssignments()
        sim.reoptimizeUnfinishedOperations(assignments, current_time=now + 1.0)
        self.assertEqual(sim.machines[m_id].machine_status, "unnoticed_stopped")
        self.assertEqual(sim.machines[m_id].unnoticed_interrupted_task_key, interrupted_key)
        self.assertEqual(sim.machines[m_id].unnoticed_blocked_task_order, [k1, k2])
        self.assertIn(interrupted_key, sim.unnoticed_suspended_task_keys)

        # _unblock_all_stages must NOT unblock deferred/suspended tasks.
        task0.status = "blocked"
        feat_me.ManagementEfficiencyRunner._unblock_all_stages(sim)
        self.assertEqual(task0.status, "blocked")
        task0.status = "scheduled"

        # Verify stage-2 takeover NEVER calls replanRemainingOperations (V3.2-P1-1).
        det_time = now + 5.0
        with patch.object(
            sim, "replanRemainingOperations", side_effect=AssertionError("Must not call replanRemainingOperations")
        ):
            ack = sim.acknowledgeUnnoticedAnomaly(
                m_id,
                source_anomaly_id="p1_m0_c0_10_24",
                detected_at=det_time,
            )
        self.assertTrue(ack["accepted"])
        self.assertEqual(ack["ordered_released_keys"], [interrupted_key, k1, k2])
        self.assertFalse(sim.has_unnoticed_anomalies())
        self.assertEqual(sim.machines[m_id].machine_status, "repairing")
        self.assertIsNone(sim.machines[m_id].unnoticed_interrupted_task_key)
        self.assertEqual(sim.machines[m_id].unnoticed_blocked_task_order, [])
        t_recover = ack["recovery_time"]
        self.assertTrue(math.isfinite(t_recover))
        for k in (interrupted_key, k1, k2):
            t = sim.jobs[k[0]].tasks[k[1]]
            self.assertFalse(t.suspended_unnoticed)
            self.assertEqual(t.ready_not_before, t_recover)

        # Rebuild queue via _recalculate_unfinished_times keeping exact priority order!
        manager = SimpleNamespace(
            simulator=sim,
            state=SimpleNamespace(
                lock=__import__("threading").Lock(),
                plan=[],
                plan_revision=0,
                status="running",
                _update_simulator=lambda _s: None,
            ),
        )
        # Ensure k1, k2 stay assigned to m_id for queue order assertion
        sim.jobs[k1[0]].tasks[k1[1]].assigned_machine = m_id
        sim.jobs[k2[0]].tasks[k2[1]].assigned_machine = m_id
        sim.jobs[interrupted_key[0]].tasks[interrupted_key[1]].assigned_machine = m_id
        recalc = feat_me.ManagementEfficiencyRunner._recalculate_unfinished_times(
            manager,
            current_time=det_time,
            injected_events=[
                {
                    "machine_id": m_id,
                    "disposal_method": "wait",
                    "recovery_time": t_recover,
                }
            ],
            ordered_released_keys=ack["ordered_released_keys"],
        )
        self.assertTrue(recalc["applied"])
        queue_keys = [
            (op.job_id, op.operation_id)
            for op in sim.machines[m_id].pending_operations
            if (op.job_id, op.operation_id) in {interrupted_key, k1, k2}
        ]
        self.assertEqual(queue_keys, [interrupted_key, k1, k2])

        # Verify no Inf/NaN in serialized machine/task state.
        snapshot = {
            "ready_time": sim.machines[m_id].ready_time,
            "recovery_time": sim.machines[m_id].recovery_time,
            "tasks": [
                {
                    "planned_start": sim.jobs[k[0]].tasks[k[1]].planned_start,
                    "planned_end": sim.jobs[k[0]].tasks[k[1]].planned_end,
                    "ready_not_before": sim.jobs[k[0]].tasks[k[1]].ready_not_before,
                }
                for k in (interrupted_key, k1, k2)
            ],
        }
        encoded = json.dumps(snapshot, allow_nan=False)
        self.assertIn("ready_not_before", encoded)

    def test_physical_conflict_does_not_raise_value_error(self):
        sim = _build_simple_simulator()
        _, m_id = _find_processing_or_start_first(sim)
        now = float(sim.curr_time) + 1.0
        r1 = sim.startUnnoticedMachineAnomaly(
            m_id, "short_failure", 10, source_anomaly_id="a1", current_time=now
        )
        self.assertTrue(r1["accepted"])
        r2 = sim.startUnnoticedMachineAnomaly(
            m_id, "long_failure", 30, source_anomaly_id="a2", current_time=now + 1.0
        )
        self.assertFalse(r2["accepted"])
        self.assertTrue(r2["physical_conflict"])
        self.assertEqual(sim.machines[m_id].machine_status, "unnoticed_stopped")

    def test_unnoticed_degraded_branches_and_three_masked_end_clears(self):
        # Branch 1 + Clear (a): in-flight continuous 1.5x, ack clears without double 1.5x
        sim = _build_simple_simulator()
        task, m_id = _find_processing_or_start_first(sim)
        t_orig_end = float(task.planned_end)
        now = float(task.actual_start) + 1.0
        sim.curr_time = now
        expected_phys_end = now + max(0.0, t_orig_end - now) * 1.5

        res = sim.startUnnoticedMachineAnomaly(
            m_id, "degraded", 15, source_anomaly_id="deg1", current_time=now
        )
        self.assertTrue(res["accepted"])
        self.assertEqual(sim.machines[m_id].machine_status, "unnoticed_degraded")
        self.assertAlmostEqual(task.planned_end, expected_phys_end, places=6)
        self.assertAlmostEqual(task._masked_planned_end, t_orig_end, places=6)
        view = sim.get_scheduler_visible_machine_view(m_id)
        self.assertEqual(view["machine_status"], "processing")
        self.assertAlmostEqual(view["processing_task_planned_end"], t_orig_end, places=6)

        ack = sim.acknowledgeUnnoticedAnomaly(
            m_id, source_anomaly_id="deg1", detected_at=now + 2.0
        )
        self.assertTrue(ack["accepted"])
        self.assertEqual(sim.machines[m_id].machine_status, "degraded")
        self.assertIsNone(task._masked_planned_end)
        self.assertAlmostEqual(task.planned_end, expected_phys_end, places=6)

        # Clear (c): public degraded preempted by unnoticed L2~L4 removes old recovery event
        old_recs = [
            ev
            for ev in sim.event_queue
            if isinstance(ev, MachineRecoveryEvent) and ev.machine_id == m_id
        ]
        self.assertEqual(len(old_recs), 1)
        task._masked_planned_end = t_orig_end
        pre = sim.startUnnoticedMachineAnomaly(
            m_id, "short_failure", 10, source_anomaly_id="stop1", current_time=now + 3.0
        )
        self.assertTrue(pre["accepted"])
        self.assertEqual(pre["preempted_source_anomaly_id"], "deg1")
        self.assertIsNone(task._masked_planned_end)
        remaining_recs = [
            ev
            for ev in sim.event_queue
            if isinstance(ev, MachineRecoveryEvent) and ev.machine_id == m_id
        ]
        self.assertEqual(len(remaining_recs), 0)

        # Branch 2 + Clear (b): new task starting in unnoticed_degraded uses math.floor
        # and handleOperationFinishEvent clears _masked_planned_end.
        sim2 = _build_simple_simulator()
        task2, m2 = _find_processing_or_start_first(sim2)
        sim2.handleOperationFinishEvent(
            OperationFinishEvent(
                sim2.newEventId(),
                task2.planned_end,
                task2.job_id,
                task2.operation_id,
                m2,
            )
        )
        sim2.curr_time = float(task2.actual_end)
        sim2.startUnnoticedMachineAnomaly(
            m2, "degraded", 15, source_anomaly_id="deg2", current_time=sim2.curr_time
        )
        old_det = AnomalyDetectedEvent(
            sim2.newEventId(), sim2.curr_time + 5.0, m2, source_anomaly_id="deg2"
        )
        sim2.addEvent(old_det)
        ntask = next((job.tasks[0] for job in sim2.jobs
                      if job.tasks[0].actual_start is None and m2 in job.tasks[0].eligible_machines), None)
        self.assertIsNotNone(ntask)
        nxt = next(operation for operation in sim2.planned_operations if
                   (operation.job_id, operation.operation_id) == (ntask.job_id, ntask.operation_id))
        sim2.machines[nxt.machine_id].pending_operations.remove(nxt)
        nxt.machine_id = m2
        ntask.assigned_machine = m2
        sim2.machines[m2].pending_operations.insert(0, nxt)
        ntask.transport_completed = True
        ntask.ready_not_before = None
        base_dur = sim2.jobs[nxt.job_id].operation_times[nxt.operation_id][m2]
        start_t = sim2.curr_time
        started = sim2.handleOperationStartEvent(
            OperationStartEvent(sim2.newEventId(), start_t, nxt.job_id, nxt.operation_id, m2)
        )
        self.assertTrue(started)
        self.assertEqual(ntask.planned_end, start_t + math.floor(base_dur * 1.5))
        self.assertEqual(ntask._masked_planned_end, start_t + base_dur)
        sim2.handleOperationFinishEvent(
            OperationFinishEvent(
                sim2.newEventId(), ntask.planned_end, nxt.job_id, nxt.operation_id, m2
            )
        )
        self.assertIsNone(ntask._masked_planned_end)

        # Preemption of unnoticed_degraded cancels old AnomalyDetectedEvent.
        pre2 = sim2.startUnnoticedMachineAnomaly(
            m2, "medium_failure", 20, source_anomaly_id="stop2", current_time=sim2.curr_time + 1.0
        )
        self.assertTrue(pre2["accepted"])
        self.assertIn(int(old_det.id), pre2["preempted_detected_event_ids"])
        self.assertEqual(old_det.preempted_by, "stop2")

    def test_fp_recovery_does_not_clear_real_anomaly_and_no_miss_speedup(self):
        sim = _build_simple_simulator()
        _, m_id = _find_processing_or_start_first(sim)
        now = float(sim.curr_time) + 1.0
        sim.startUnnoticedMachineAnomaly(
            m_id, "medium_failure", 20, source_anomaly_id="real_1", current_time=now
        )
        stale_fp_rec = MachineRecoveryEvent(
            sim.newEventId(), now + 2.0, m_id, "short_failure", source_anomaly_id="fp_9"
        )
        handled = sim.handleMachineRecoveryEvent(stale_fp_rec)
        self.assertFalse(handled)
        self.assertEqual(sim.machines[m_id].machine_status, "unnoticed_stopped")

        # Missed detection (t_detected = t_occ + 5) must NOT recover earlier than immediate detection.
        sim_tp = _build_simple_simulator()
        _, mtp = _find_processing_or_start_first(sim_tp)
        t0 = float(sim_tp.curr_time) + 1.0
        sim_tp.startUnnoticedMachineAnomaly(mtp, "short_failure", 10, "s", current_time=t0)
        ack_tp = sim_tp.acknowledgeUnnoticedAnomaly(mtp, "s", detected_at=t0)

        sim_fn = _build_simple_simulator()
        _, mfn = _find_processing_or_start_first(sim_fn)
        sim_fn.startUnnoticedMachineAnomaly(mfn, "short_failure", 10, "s", current_time=t0)
        ack_fn = sim_fn.acknowledgeUnnoticedAnomaly(mfn, "s", detected_at=t0 + 5.0)
        self.assertGreater(ack_fn["recovery_time"], ack_tp["recovery_time"])

    def test_closed_loop_command_apply_three_branches_and_lock_release(self):
        runner = feat_me.ManagementEfficiencyRunner(DEFAULT_CONFIG_PATH)
        sim = _build_simple_simulator()
        task, m_id = _find_processing_or_start_first(sim)
        now = float(sim.curr_time) + 1.0
        manager = SimpleNamespace(
            simulator=sim,
            state=SimpleNamespace(
                lock=__import__("threading").Lock(),
                plan=[],
                plan_revision=0,
                status="running",
                _update_simulator=lambda _s: None,
            ),
        )
        state = {"anomaly_records": {}}
        config = feat_me.default_comparison_config("Mk01")
        runner._bind_l2_handlers(manager, sim, config, "closed_loop", state, None)

        # Branch 2: active with valid target task -> applied=True, lock released
        key = (task.job_id, task.operation_id)
        sim.handleEvent(
            MachinePhysicalAnomalyEvent(
                sim.newEventId(), now, m_id, "medium_failure", 20, source_anomaly_id="cl_b2"
            )
        )
        sim.handleEvent(
            AnomalyDetectedEvent(
                sim.newEventId(), now + 1.0, m_id, source_anomaly_id="cl_b2", detected_by="ai"
            )
        )
        self.assertIn("cl_b2", sim.pending_closed_loop_commands)
        ev_b2 = next(
            ev
            for ev in sim.event_queue
            if isinstance(ev, ClosedLoopCommandApplyEvent) and ev.source_anomaly_id == "cl_b2"
        )
        sim.event_queue.remove(ev_b2)
        sim.handleEvent(ev_b2)
        self.assertNotIn("cl_b2", sim.pending_closed_loop_commands)
        self.assertTrue(state["anomaly_records"]["cl_b2"].execution_accepted)
        self.assertIsNotNone(state["anomaly_records"]["cl_b2"].execution_receipt)

        # Branch 3: active L3/L4, target task already completed -> no_eligible_tasks_after_revalidation, lock released
        m_other = (m_id + 1) % len(sim.machines)
        sim.handleEvent(
            MachinePhysicalAnomalyEvent(
                sim.newEventId(), now + 2.0, m_other, "long_failure", 30, source_anomaly_id="cl_b3"
            )
        )
        sim.handleEvent(
            AnomalyDetectedEvent(
                sim.newEventId(), now + 2.5, m_other, source_anomaly_id="cl_b3", detected_by="ai"
            )
        )
        state["anomaly_records"]["cl_b3"].t_recover = now + 32.5
        task.status = "completed"
        ev_b3 = ClosedLoopCommandApplyEvent(
            sim.newEventId(),
            now + 2.6,
            "cl_b3",
            m_other,
            "reoptimize",
            target_task_keys=[key],
            disposal_method="reoptimize",
        )
        sim.pending_closed_loop_commands["cl_b3"] = {"event_id": int(ev_b3.id)}
        sim.handleEvent(ev_b3)
        self.assertNotIn("cl_b3", sim.pending_closed_loop_commands)
        self.assertFalse(state["anomaly_records"]["cl_b3"].execution_accepted)
        self.assertIsNone(state["anomaly_records"]["cl_b3"].t_action)
        self.assertEqual(
            state["anomaly_records"]["cl_b3"].action_failed_reason,
            "no_eligible_tasks_after_revalidation",
        )
        self.assertIsNone(state["anomaly_records"]["cl_b3"].t_verified)

        # Branch 1: machine already recovered -> obsolete & lock released
        sim.machines[m_other].machine_status = "idle"
        sim.machines[m_other]._active_anomaly_id = None
        state["anomaly_records"]["cl_b1"] = AnomalyLifecycleRecord(
            source_anomaly_id="cl_b1",
            machine_id=m_other,
            group="closed_loop",
            t_occ=now,
            t_recover=now + 10.0,
        )
        sim.pending_closed_loop_commands["cl_b1"] = {"event_id": 999}
        ev_b1 = ClosedLoopCommandApplyEvent(
            sim.newEventId(), now + 11.0, "cl_b1", m_other, "wait", disposal_method="wait"
        )
        sim.handleEvent(ev_b1)
        self.assertNotIn("cl_b1", sim.pending_closed_loop_commands)
        self.assertFalse(state["anomaly_records"]["cl_b1"].execution_accepted)
        self.assertEqual(
            state["anomaly_records"]["cl_b1"].timeout_or_obsolete_reason,
            "machine_recovered_or_preempted_before_apply",
        )

    def test_manual_episode_applied_false_and_source_id_matching(self):
        sim = _build_simple_simulator()
        _, m_id = _find_processing_or_start_first(sim)
        wf = ManualControlWorkflow(
            action_executor=lambda _s, _ep, _t: {
                "applied": False,
                "action_failed_reason": "no_candidate_machine",
            }
        )
        ep = wf.on_machine_anomaly(
            sim,
            {
                "machine_id": m_id,
                "anomaly_type": "short_failure",
                "disposal_method": "wait",
                "source_anomaly_id": "src_ep_1",
                "t_occ": 10.0,
                "t_detected": 12.0,
                "true_anomaly_type": "medium_failure",
                "true_duration": 20,
                "true_disposal_method": "migrate",
            },
            now=12.0,
        )
        self.assertIn(ep.cause_id, wf._open_causes)
        sim.machines[m_id]._active_anomaly_id = ep.source_anomaly_id
        cmd_ev = ManualCommandApplyEvent(sim.newEventId(), 20.0, ep.episode_id, ep.action_type)
        wf.handle_event(sim, cmd_ev)
        self.assertIsNone(ep.t_apply)
        self.assertIsNone(ep.t_action)
        self.assertEqual(ep.action_failed_reason, "no_candidate_machine")
        self.assertEqual(ep.obsolete_reason, "no_candidate_machine")
        self.assertNotIn(ep.cause_id, wf._open_causes)

        # Source anomaly id exact match must NOT close another episode on the same machine.
        ep2 = wf.on_machine_anomaly(
            sim,
            {
                "machine_id": m_id,
                "anomaly_type": "short_failure",
                "disposal_method": "wait",
                "source_anomaly_id": "src_ep_2",
                "t_occ": 30.0,
                "t_detected": 31.0,
            },
            now=31.0,
        )
        wf.on_machine_recovery(
            sim, m_id, 40.0, "short_failure", "wait", source_anomaly_id="src_ep_1"
        )
        self.assertIsNone(ep2.t_recover)
        self.assertEqual(ep.t_recover, 40.0)

    def test_anomaly_eval_track_cycles_boundary_and_cache(self):
        track = AnomalyEvalTrack(miss_detection_delay=5.0)
        raw = [{"start": 10, "end": 15, "anomaly_type": "short_failure", "raw_fault_class": "f1"}]
        expanded = track.expand_truth_events(raw, period_t=100, horizon_h=250, process_id=1, machine_id=0)
        self.assertEqual(len(expanded), 3)  # cycles 0, 1, 2
        self.assertEqual(expanded[1]["source_anomaly_id"], "p1_m0_c1_10_15")
        self.assertEqual(expanded[0]["duration"], 6)

        # Coincident boundary: t_occ + 5 == t_end == 15 -> detector alarm at t=15 wins as TP!
        truth = [expanded[0]]
        result = track.evaluate_track(
            truth_events=truth,
            poll_times=[5, 10, 15, 20, 25],
            alarms=[
                {"process_id": 1, "machine_id": 0, "t": 15, "is_alarm": True},
                {"process_id": 1, "machine_id": 0, "t": 25, "is_alarm": True},
            ],
            horizon_h=250,
            miss_detection_delay=5.0,
        )
        self.assertEqual(result["tp_count"], 1)
        self.assertEqual(result["fn_count"], 0)
        self.assertEqual(result["fp_count"], 1)
        self.assertEqual(result["tp_events"][0]["t_detected"], 15.0)

        # Cache hit avoids duplicate provider calls.
        provider = Mock()
        provider.predict.return_value = {"predictions": [{"machine_id": 0, "is_alarm": False}]}
        track.cached_predict(provider, 1, 0, 10, machine_count=1)
        track.cached_predict(provider, 1, 0, 10, machine_count=1)
        self.assertEqual(provider.predict.call_count, 1)

    def test_horizon_timeout_cleanup_and_dual_metric_macro_pending_review(self):
        sim = _build_simple_simulator()
        _, m_id = _find_processing_or_start_first(sim)
        sim.startUnnoticedMachineAnomaly(
            m_id, "short_failure", 10, source_anomaly_id="trunc_1", current_time=float(sim.curr_time) + 1.0
        )
        cleaned = sim.clear_unnoticed_anomalies_on_horizon_timeout()
        self.assertEqual(cleaned, ["trunc_1"])
        self.assertFalse(sim.has_unnoticed_anomalies())

        evaluator = DualMetricEvaluator()
        # Divide-by-zero (truth_count=0) must mark pending_review, not raise.
        zero_pair = evaluator.evaluate_dataset_pair(
            "Mk01", 100.0, 70.0, [], [], truth_count=0, total_polls=10
        )
        self.assertEqual(zero_pair["efficiency_status"], "pending_review")
        self.assertIsNone(zero_pair["g_k"])

        # Valid pair + Macro-only + sensitivity + allow_nan=False export.
        rec_h = [
            AnomalyLifecycleRecord(
                dataset_id="Mk01", group="manual", outcome="tp", t_occ=10.0, t_detected=15.0,
                t_action=29.0, t_recover=30.0, execution_accepted=True, end_to_end_success=True,
                true_anomaly_type="short_failure", pred_anomaly_type="short_failure",
            ),
            AnomalyLifecycleRecord(
                dataset_id="Mk01", group="manual", outcome="fn", t_occ=50.0, t_detected=55.0,
                t_recover=65.0, timeout_or_obsolete_reason="machine_recovered_before_decision",
            ),
        ]
        rec_a = [
            AnomalyLifecycleRecord(
                dataset_id="Mk01", group="closed_loop", outcome="tp", t_occ=10.0, t_detected=10.0,
                t_action=10.1, t_recover=20.0, execution_accepted=True, end_to_end_success=True,
                true_anomaly_type="short_failure", pred_anomaly_type="short_failure",
            ),
            AnomalyLifecycleRecord(
                dataset_id="Mk01", group="closed_loop", outcome="tp", t_occ=50.0, t_detected=50.0,
                t_action=50.1, t_recover=60.0, execution_accepted=True, end_to_end_success=True,
                true_anomaly_type="short_failure", pred_anomaly_type="short_failure",
            ),
        ]
        pair = evaluator.evaluate_dataset_pair(
            "Mk01", 100.0, 70.0, rec_h, rec_a, truth_count=2, total_polls=20,
            l2_mode_active=True,
        )
        macro = evaluator.aggregate_macro([pair])
        self.assertEqual(macro["aggregation_mode"], "macro")
        self.assertEqual(macro["efficiency_improvement_macro"]["value"], 100.0)
        self.assertEqual(macro["response_metric_1_makespan_macro"]["value"], 30.0)
        self.assertTrue(macro["efficiency_target_met"])
        self.assertTrue(macro["response_metric_1_target_met"])
        self.assertTrue(macro["overall_target_met"])
        self.assertEqual(len(macro["sensitivity_1s_10s_60s_macro"]), 3)
        json.dumps(macro, allow_nan=False)
        json_text = serialize_records_json(rec_h + rec_a)
        self.assertEqual(len(json.loads(json_text)), 4)
        csv_text = serialize_records_csv(rec_h + rec_a)
        self.assertIn("source_anomaly_id", csv_text.splitlines()[0])

    def test_fp_mapping_and_config_defaults_and_ignored_fields(self):
        self.assertEqual(
            feat_me.ManagementEfficiencyRunner._map_fp_anomaly(
                "kpi", {"anomaly_type": "long_failure", "duration": 30}
            ),
            ("short_failure", 10, "wait"),
        )
        self.assertEqual(
            feat_me.ManagementEfficiencyRunner._map_fp_anomaly(
                "ai", {"anomaly_type": "medium_failure", "duration": 20}
            ),
            ("medium_failure", 20, "migrate"),
        )
        cfg = feat_me.default_comparison_config()
        self.assertEqual(cfg["closed_loop"]["initial_scheduling_method"], "HLS")
        self.assertEqual(cfg["closed_loop"]["order_anomaly_method"], "HLS")
        self.assertEqual(cfg["closed_loop"]["equipment_anomaly_method"], "HLS")
        self.assertEqual(cfg["makespan_optimization_target"], 30.0)
        self.assertEqual(cfg["response_time_reduction_target"], 25.0)
        self.assertEqual(cfg["efficiency_improvement_target"], 25.0)
        self.assertEqual(cfg["miss_detection_delay"], DEFAULT_MISS_DETECTION_DELAY)
        self.assertEqual(cfg["kpi_debounce_steps"], DEFAULT_KPI_DEBOUNCE_STEPS)

        cfg["reoptimization_cooldown"] = 10
        cfg["scenario"]["material_anomaly"]["enabled"] = False
        validated = feat_me.validate_comparison_config(cfg)
        self.assertIn("reoptimization_cooldown", validated["ignored_config_fields"])
        self.assertIn(
            "scenario.material_anomaly.enabled", validated["ignored_config_fields"]
        )

    def test_detection_data_events_unlocked_and_detector_query_omitted_for_ai(self):
        provider = MachineDetectionDataProvider("http://example.test", protocol="mfddt")
        captured = []

        def fake_get(path, query=None):
            captured.append((path, dict(query or {})))
            if path == "/api/v1/events":
                return {"events": []}
            if path == "/api/v1/kpi/thresholds":
                return {"thresholds": {}}
            return {"t": 10, "results": []}

        provider._get_json = fake_get
        provider.events(0)
        provider.kpi_thresholds()
        provider.predict(10, machine_count=2, detector="ai")
        provider.predict(10, machine_count=2, detector="kpi")
        self.assertNotIn("detector", captured[2][1])
        self.assertEqual(captured[3][1]["detector"], "kpi")

    def test_runner_paired_l2_end_to_end_with_fake_providers(self):
        class _FakeProvider:
            def __init__(self, pid):
                self.pid = pid
                self.base_url = f"http://fake.local:{8075 + pid}"

            def kpi_thresholds(self):
                return {"process_id": self.pid, "debounce_steps": DEFAULT_KPI_DEBOUNCE_STEPS[self.pid]}

            def events(self, machine_id=0):
                if self.pid == 1 and int(machine_id) == 0:
                    return {
                        "T": 2000,
                        "events": [
                            {
                                "start": 10,
                                "end": 18,
                                "anomaly_type": "medium_failure",
                                "recommended_duration": 20,
                                "fault_type": "cooler=3",
                            }
                        ],
                    }
                return {"T": 2000, "events": []}

            def predict(self, t=0, machine_count=1, include_truth=False, detector="ai"):
                preds = []
                for m in range(int(machine_count)):
                    is_alarm = False
                    raw_cls = None
                    atype = None
                    rec_dur = None
                    truth_id = None
                    if self.pid == 1 and m == 0 and int(t) == 10 and detector == "ai":
                        is_alarm = True
                        raw_cls = "Cooler_3"
                        atype = "medium_failure"
                        rec_dur = 20
                        truth_id = "p1_m0_c0_10_18"
                    elif self.pid == 4 and m == 0 and int(t) == 25 and detector == "ai":
                        is_alarm = True
                        raw_cls = "S1:Torque"
                        atype = "short_failure"
                        rec_dur = 10
                    preds.append(
                        {
                            "machine_id": m,
                            "t": int(t),
                            "is_alarm": is_alarm,
                            "anomaly_type": atype,
                            "recommended_duration": rec_dur,
                            "raw_fault_class": raw_cls,
                            "measured_inference_ms": 5.0 if is_alarm else 0.5,
                            "truth": {"truth_event_id": truth_id} if truth_id else {},
                        }
                    )
                return {"t": int(t), "measured_inference_ms": 5.0, "predictions": preds}

        fake_providers = {pid: _FakeProvider(pid) for pid in (1, 2, 3, 4)}
        runner = feat_me.ManagementEfficiencyRunner(DEFAULT_CONFIG_PATH)
        with patch(
            "web_app.SimulationManager.detection_data_for_process",
            side_effect=lambda pid=1: fake_providers[int(pid)],
        ), patch(
            "simulator.kg_client.KnowledgeGraphClient.infer",
            return_value=None,
        ):
            result = runner.run(
                {
                    "dataset_id": "AMJS.T2.001",
                    "seed": 42,
                    "anomaly_seed": 42,
                    "test_mode": "event_driven",
                    "max_simulation_time": 2000,
                    "scenario": {
                        "order_anomaly": {"insert_enabled": False},
                        "equipment_anomaly": {"enabled": True, "prediction_interval": 5},
                    },
                    "closed_loop": {
                        "initial_scheduling_method": "Greedy",
                        "order_anomaly_method": "Greedy",
                        "equipment_anomaly_method": "Greedy",
                    },
                }
            )
        self.assertTrue(result["success"], msg=result.get("error"))
        self.assertTrue(result["eval_track_summary"]["l2_mode_active"])
        self.assertEqual(result["eval_track_summary"]["truth_count"], 1)
        self.assertEqual(result["eval_track_summary"]["kpi_track"]["fn_count"], 1)
        self.assertEqual(result["eval_track_summary"]["ai_track"]["tp_count"], 1)
        self.assertEqual(result["eval_track_summary"]["ai_track"]["fp_count"], 1)
        self.assertEqual(result["dual_metrics"]["manual"]["fn_count"], 1)
        self.assertEqual(result["dual_metrics"]["closed_loop"]["tp_count"], 1)
        self.assertEqual(result["dual_metrics"]["closed_loop"]["fp_count"], 1)
        model_checks = result["eval_track_summary"]["model_check_count"]
        self.assertGreater(model_checks, 0)
        self.assertEqual(
            result["manual"]["equipment_model_check_count"],
            model_checks,
        )
        self.assertEqual(
            result["closed_loop"]["equipment_model_check_count"],
            model_checks,
        )
        self.assertEqual(
            result["manual"]["equipment_model_alarm_count"],
            0,
        )
        self.assertEqual(
            result["closed_loop"]["equipment_model_alarm_count"],
            2,
        )
        self.assertEqual(result["manual"]["machine_anomaly_count"], 1)
        self.assertEqual(result["closed_loop"]["machine_anomaly_count"], 1)
        aggregate = feat_me.aggregate_comparison_results(
            [result],
            expected_dataset_count=1,
            expected_dataset_ids=["AMJS.T2.001"],
            comparison_config=result["config_snapshot"],
        )
        self.assertEqual(
            aggregate["manual"]["equipment_model_check_count"],
            model_checks,
        )
        self.assertEqual(
            aggregate["manual"]["equipment_model_alarm_count"],
            0,
        )
        self.assertEqual(
            aggregate["closed_loop"]["equipment_model_alarm_count"],
            2,
        )
        self.assertEqual(aggregate["manual"]["machine_anomaly_count"], 1)
        self.assertEqual(
            aggregate["closed_loop"]["machine_anomaly_count"],
            1,
        )
        self.assertIn("1", result["kpi_thresholds"])
        manual_fn = next(
            r for r in result["manual"]["anomaly_records"] if r["source_anomaly_id"] == "p1_m0_c0_10_18"
        )
        self.assertAlmostEqual(manual_fn["t_sense"], 5.0, places=4)
        self.assertIsNotNone(manual_fn["t_recover"])
        json.dumps(result["dual_metrics"], allow_nan=False)


class TestStageOneMetricContract(unittest.TestCase):
    @staticmethod
    def metric(dataset_id="AMJS.T2.001", value=30.0):
        return {
            "dataset_id": dataset_id,
            "g_k": value,
            "r1_k": value,
            "efficiency_status": "ok",
            "response_metric_1_status": "ok",
            "execution_success": True,
            "l2_mode_active": True,
            "status": "ok",
        }

    @staticmethod
    def raw_pair(dataset_id, manual, closed):
        records_h = [{"outcome": "tp"}] * 10
        records_a = [{"outcome": "tp"}] * 13
        return {
            "success": True,
            "dataset_id": dataset_id,
            "eval_track_summary": {"l2_mode_active": True, "truth_count": 13},
            "manual": {
                "makespan": manual, "energy": manual, "penalty": manual,
                "anomaly_records": records_h,
            },
            "closed_loop": {
                "makespan": closed, "energy": closed, "penalty": closed,
                "anomaly_records": records_a,
            },
            "comparison": {
                "makespan_optimization_rate": 999,
                "energy_optimization_rate": 999,
                "penalty_optimization_rate": 999,
            },
        }

    def test_strict_unrounded_targets(self):
        evaluator = DualMetricEvaluator()
        for value, expected in ((25.0, False), (25.0001, True)):
            with self.subTest(value=value):
                result = evaluator.aggregate_macro([self.metric(value=value)])
                self.assertEqual(result["efficiency_target_met"], expected)
                self.assertEqual(result["response_metric_1_target_met"], expected)
                self.assertEqual(result["overall_target_met"], expected)
                self.assertEqual(result["response_metric_1_makespan_macro"]["value"], value)

    def test_incomplete_failed_or_non_l2_cannot_meet_targets(self):
        evaluator = DualMetricEvaluator()
        for invalid in (
            {**self.metric("AMJS.T2.002"), "g_k": None, "r1_k": None},
            {**self.metric("AMJS.T2.002"), "execution_success": False},
            {**self.metric("AMJS.T2.002"), "l2_mode_active": False},
            {**self.metric("AMJS.T2.002"), "status": "pending_review"},
        ):
            result = evaluator.aggregate_macro(
                [self.metric(), invalid], expected_dataset_count=2
            )
            self.assertEqual(result["status"], "pending_review")
            self.assertIs(result["target_met"], False)
            self.assertIs(result["overall_target_met"], False)
            self.assertIsNone(result["response_metric_1_makespan_macro"]["value"])
            self.assertIsNotNone(result["response_metric_1_makespan_macro"]["exploratory"])
        for metrics, ids in (([self.metric()], ["AMJS.T2.001", "AMJS.T2.002"]),
                             ([], [])):
            result = evaluator.aggregate_macro(metrics, expected_dataset_ids=ids)
            self.assertEqual(result["status"], "pending_review")
            self.assertIsNone(result["response_metric_1_makespan_macro"]["value"])
            self.assertIs(result["overall_target_met"], False)
        duplicate = evaluator.aggregate_macro(
            [self.metric(), self.metric()], expected_dataset_count=2
        )
        self.assertEqual(duplicate["status"], "pending_review")
        self.assertIs(duplicate["overall_target_met"], False)
        zero_expected = evaluator.aggregate_macro([self.metric()], expected_dataset_count=0)
        self.assertEqual(zero_expected["status"], "pending_review")
        self.assertIs(zero_expected["overall_target_met"], False)

    def test_macro_recomputes_raw_and_never_uses_cached_or_pooled_rates(self):
        results = [
            self.raw_pair("AMJS.T2.001", 100, 90),
            self.raw_pair("AMJS.T2.002", 300, 240),
        ]
        aggregate = feat_me.aggregate_comparison_results(results)
        for name in ("makespan", "energy", "penalty"):
            self.assertEqual(aggregate["comparison"][name + "_optimization_rate"], 15.0)
        self.assertEqual(aggregate["dual_metrics"]["response_metric_1_makespan_macro"]["value"], 15.0)
        partial = feat_me.aggregate_comparison_results(
            [results[0]], expected_dataset_ids=["AMJS.T2.001", "AMJS.T2.002"]
        )
        self.assertEqual(partial["status"], "pending_review")
        self.assertIs(partial["overall_target_met"], False)
        self.assertIsNone(partial["comparison"]["makespan_optimization_rate"])
        del results[1]["manual"]["makespan"]
        aggregate = feat_me.aggregate_comparison_results(results)
        self.assertIsNone(aggregate["comparison"]["makespan_optimization_rate"])
        self.assertIsNone(aggregate["dual_metrics"]["response_metric_1_makespan_macro"]["value"])
        self.assertEqual(aggregate["status"], "pending_review")
        self.assertIs(aggregate["overall_target_met"], False)
        for invalid in (None, 0, float("nan"), float("inf")):
            results = [
                self.raw_pair("AMJS.T2.001", 100, 90),
                self.raw_pair("AMJS.T2.002", invalid, 240),
            ]
            aggregate = feat_me.aggregate_comparison_results(results)
            self.assertIsNone(aggregate["comparison"]["makespan_optimization_rate"])
            self.assertEqual(aggregate["status"], "pending_review")
            json.dumps(aggregate, allow_nan=False)
        for key in ("energy", "penalty"):
            results = [self.raw_pair("AMJS.T2.001", 100, 70)]
            results[0]["manual"][key] = float("inf")
            aggregate = feat_me.aggregate_comparison_results(results)
            self.assertIsNone(aggregate["comparison"][key + "_optimization_rate"])
            self.assertEqual(aggregate["status"], "pending_review")
            json.dumps(aggregate, allow_nan=False)
        failed = self.raw_pair("AMJS.T2.001", None, None)
        failed["success"] = False
        failed["anomaly_ledger"] = [{"t_action": float("nan")}]
        aggregate = feat_me.aggregate_comparison_results([failed])
        self.assertEqual(aggregate["status"], "pending_review")
        self.assertIsNone(aggregate["anomaly_ledger"][0]["t_action"])
        json.dumps(aggregate, allow_nan=False)

    def test_non_integer_horizon_keeps_last_valid_poll(self):
        tracker = AnomalyEvalTrack()
        truth = [{
            "process_id": 1, "machine_id": 0, "t_occ": 10.0, "t_end": 15.0,
            "source_anomaly_id": "event",
        }]
        alarm = [{"process_id": 1, "machine_id": 0, "t": 10.0, "is_alarm": True}]
        result = tracker.evaluate_track(truth, [10.0], alarm, horizon_h=10.5)
        self.assertEqual(result["tp_count"], 1)
        excluded = tracker.evaluate_track(truth, [10.0], alarm, horizon_h=10.0)
        self.assertEqual(excluded["tp_count"], 0)

    def test_non_finite_metrics_are_pending_and_csv_rejects_non_finite(self):
        evaluator = DualMetricEvaluator()
        for invalid in (float("nan"), float("inf"), -float("inf")):
            pair = evaluator.evaluate_dataset_pair(
                "AMJS.T2.001", invalid, 70,
                [{"outcome": "tp"}], [{"outcome": "tp"}], 1,
                l2_mode_active=True,
            )
            self.assertIsNone(pair["manual_makespan"])
            self.assertIsNone(pair["r1_k"])
            self.assertEqual(pair["status"], "pending_review")
            aggregate = evaluator.aggregate_macro([pair])
            self.assertEqual(aggregate["status"], "pending_review")
            json.dumps(aggregate, allow_nan=False)
            with self.assertRaisesRegex(ValueError, "Non-finite"):
                serialize_records_csv([{"t_occ": invalid}])
            with self.assertRaises(ValueError):
                serialize_records_csv([AnomalyLifecycleRecord(t_occ=invalid)])
        import numpy as np

        with self.assertRaisesRegex(ValueError, "Non-finite"):
            serialize_records_csv([{"t_occ": np.float32("nan")}])

    def test_efficiency_keeps_detection_as_success_and_command_count_is_independent(self):
        evaluator = DualMetricEvaluator()
        manual = [{"outcome": "tp", "execution_accepted": False}] * 10
        closed = [{"outcome": "tp", "execution_accepted": False}] * 13
        closed += [
            {"outcome": "fp", "execution_accepted": True, "t_action": 2.0},
            {"category": "order_insert", "outcome": "tp",
             "execution_accepted": True, "t_action": 3.0},
        ]
        pair = evaluator.evaluate_dataset_pair(
            "AMJS.T2.001", 100, 70, manual, closed, 13, l2_mode_active=True,
        )
        self.assertAlmostEqual(pair["g_k"], 30.0)
        self.assertEqual(pair["closed_loop"]["applied_tp_count"], 0)
        self.assertEqual(pair["closed_loop"]["applied_command_count"], 2)
        self.assertAlmostEqual(
            pair["sensitivity_1s_10s_60s"][-1]["r1_makespan_reduction_pct"], 28.0
        )
        raw = self.raw_pair("AMJS.T2.001", 100, 70)
        raw["eval_track_summary"]["total_polls_ai"] = 20
        raw["closed_loop"]["anomaly_records"].append({"outcome": "fp"})
        aggregate = feat_me.aggregate_comparison_results([raw])
        self.assertEqual(aggregate["dual_metrics"]["per_dataset"][0]["closed_loop"]["step_fpr"], 0.05)

    def test_json_export_contains_frozen_evidence_layers(self):
        from web_app import SimulationManager

        manager = SimulationManager.__new__(SimulationManager)
        pairs = [
            self.raw_pair("AMJS.T2.001", 100, 90),
            self.raw_pair("AMJS.T2.002", 300, 240),
        ]
        aggregate = feat_me.aggregate_comparison_results(pairs)
        frozen = feat_me.default_comparison_config()
        frozen["dataset_ids"] = [pair["dataset_id"] for pair in pairs]
        manager._last_management_efficiency_result = {
            **aggregate,
            "config_snapshot": frozen,
            "kpi_thresholds": {"AMJS.T2.001": {"kpi_debounce_steps": {"1": 1}}},
            "results": pairs,
            "anomaly_ledger": [{"dataset_id": "AMJS.T2.001", "t_sense": 3.0}],
        }
        manager._last_management_efficiency_result["dual_metrics"] = {
            "response_metric_1_makespan_macro": {"value": 999.0},
            "response_metric_2_anomaly_macro": {"value": 999.0},
            "r2_k": 999.0,
        }
        content_type, filename, text = manager.export_management_efficiency_ledger("json")
        evidence = json.loads(text)
        self.assertIn("json", content_type)
        self.assertTrue(filename.endswith(".json"))
        for key in ("config_snapshot", "kpi_thresholds", "version_information",
                    "raw_pairs", "dual_metrics", "anomaly_ledger"):
            self.assertIn(key, evidence)
        self.assertEqual(evidence["config_snapshot"], json.loads(json.dumps(frozen)))
        self.assertEqual(evidence["raw_pairs"][1]["manual"]["makespan"], 300)
        self.assertEqual(evidence["dual_metrics"]["response_metric_1_makespan_macro"]["value"], 15.0)
        self.assertNotIn("response_metric_2_anomaly_macro", evidence["dual_metrics"])
        self.assertNotIn("r2_k", evidence["dual_metrics"])
        self.assertEqual(evidence["anomaly_ledger"][0]["t_sense"], 3.0)
        json.dumps(evidence, allow_nan=False)
        csv_text = manager.export_management_efficiency_ledger("csv")[2]
        self.assertIn("t_sense", csv_text.splitlines()[0])
        manager._last_management_efficiency_result["results"][0]["manual"]["energy"] = float("nan")
        with self.assertRaises(ValueError):
            manager.export_management_efficiency_ledger("json")

    @unittest.skipUnless(shutil.which("node"), "Node.js is required for frontend contract checks.")
    def test_frontend_two_cards_use_raw_strict_dynamic_targets_and_neutral_pending(self):
        source_path = Path(__file__).resolve().parents[1] / "web" / "app.js"
        script = r"""
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const source = fs.readFileSync(process.argv[1], "utf8");
function element() {
  const classes = new Set();
  return {
    children: [], textContent: "", className: "",
    classList: { add: (name) => classes.add(name), contains: (name) => classes.has(name) },
    addEventListener() {},
    append(...items) { this.children.push(...items); },
    replaceChildren(...items) { this.children = items; },
  };
}
const cards = element();
const deltas = element();
const datasetResults = element();
const eventCounts = element();
const context = {
  document: { createElement: element },
  app: {},
  datasetDisplayLabel: ({ id }) => id,
  elements: {
    managementDualMetricCards: cards,
    managementComparisonDeltas: deltas,
    managementDatasetResults: datasetResults,
    managementEventCounts: eventCounts,
  },
};
vm.runInNewContext(
  source.slice(source.indexOf("function managementFiniteNumber"),
               source.indexOf("function managementGanttRows")), context,
);
for (const [value, target, status, tone] of [
  [25, 25, "ok", "bad"],
  [25.0001, 25, "ok", "good"],
  [30, 40, "ok", "bad"],
  [30, 25, "pending_review", "pending"],
  [NaN, 25, "ok", "pending"],
  [Infinity, 25, "ok", "pending"],
]) {
  context.renderManagementDualMetricCards({
    config_snapshot: { response_time_reduction_target: target, efficiency_improvement_target: target },
    dual_metrics: {
      status, targets: {},
      response_metric_1_makespan_macro: { value, status: "ok" },
      efficiency_improvement_macro: { value, status: "ok" },
      response_metric_1_target_met: true, efficiency_target_met: true,
      per_dataset: [{ dataset_id: "<img src=x onerror=alert(1)>", closed_loop: { tp_count: 999 } }],
    },
  });
  assert.equal(cards.children.length, 2);
  for (const card of cards.children) {
    assert.ok(card.classList.contains("management-core-metric-card"));
    assert.ok(card.classList.contains(tone));
    assert.ok(card.children[0].textContent.includes("> " + target + "%"));
    assert.ok(!card.children[1].textContent.includes("NaN"));
    assert.ok(!card.children[1].textContent.includes("Infinity"));
    assert.ok(!card.children[0].textContent.includes("<img"));
    assert.equal(card.children.length, 3);
    assert.ok(!card.children[0].textContent.includes("有效"));
    assert.ok(!card.children[0].textContent.includes("中位数"));
    if (tone === "pending") {
      assert.ok(!card.classList.contains("good"));
      assert.ok(!card.classList.contains("bad"));
    }
  }
}
assert.ok(cards.children[0].children[0].textContent.includes("异常响应时间降低"));
assert.ok(cards.children[1].children[0].textContent.includes("异常管控效率提升"));
context.renderManagementDualMetricCards({
  config_snapshot: { response_time_reduction_target: 25, efficiency_improvement_target: 25 },
  results: [{ dataset_id: "AMJS.T2.001", eval_track_summary: { l2_mode_active: false } }],
  dual_metrics: {
    status: "pending_review",
    expected_dataset_count: 3,
    pending_review_reasons: ["non_l2_dataset", "incomplete_metrics"],
    response_metric_1_makespan_macro: {
      value: null, status: "pending_review", valid_count: 3,
      exploratory: { value: 26.57 },
    },
    efficiency_improvement_macro: {
      value: null, status: "pending_review", valid_count: 0,
    },
    response_metric_1_target_met: false,
    efficiency_target_met: false,
    per_dataset: [],
  },
});
assert.equal(cards.children.length, 2);
assert.ok(cards.children.every((card) => card.classList.contains("pending")));
for (const invalid of [null, undefined, NaN, Infinity]) {
  assert.equal(context.formatManagementMetric(invalid), "--");
}
context.renderManagementComparison({
  status: "ok",
  dataset_count: 10,
  comparison: {
    energy_optimization_rate: 15,
    penalty_optimization_rate: 16,
  },
  results: [{ success: true, manual: { makespan: 100 }, closed_loop: { makespan: 1 } }],
});
assert.equal(deltas.children[0].children[1].textContent, "+15.00%");
assert.equal(deltas.children[0].children[0].textContent, "平均能耗优化率");
assert.equal(deltas.children[1].children[0].textContent, "平均交付成本优化率");
context.renderManagementDatasetResults({
  results: [{
    success: true,
    dataset_id: "AMJS.T2.006",
    manual: { makespan: 100 },
    closed_loop: { makespan: 80 },
    comparison: {
      energy_optimization_rate: 5,
      penalty_optimization_rate: 12,
    },
    eval_track_summary: { l2_mode_active: true },
    dual_metrics: {
      truth_count: 4,
      l2_mode_active: true,
      status: "ok",
      r1_k: 20,
      g_k: 30,
      manual: { tp_count: 3, efficiency_rate: 0.75 },
      closed_loop: { tp_count: 4, efficiency_rate: 1 },
    },
  }],
});
const table = datasetResults.children[0];
const body = table.children[1];
const cells = body.children[0].children.map((cell) => cell.textContent);
assert.equal(cells[1], "启用");
assert.equal(cells[2], "4");
assert.equal(cells[3], "3/4（75.0%）");
assert.equal(cells[4], "4/4（100.0%）");
assert.equal(cells[7], "+20.00%");
assert.equal(cells[8], "+30.00%");
assert.equal(cells[11], "指标完整");
context.renderManagementEventCounts({
  manual: {
    equipment_model_check_count: 0,
    equipment_model_alarm_count: 0,
    machine_anomaly_count: 0,
  },
  closed_loop: {
    equipment_model_check_count: 0,
    equipment_model_alarm_count: 0,
    machine_anomaly_count: 0,
  },
  results: [{
    dataset_id: "AMJS.T2.001",
    eval_track_summary: {
      l2_mode_active: true,
      poll_count_per_machine: 10,
      truth_count: 4,
    },
    manual: { process_definitions: [{}, {}, {}, {}] },
    dual_metrics: {
      truth_count: 4,
      manual: { tp_count: 3, fp_count: 1 },
      closed_loop: { tp_count: 4, fp_count: 2 },
    },
  }],
});
function eventValue(group, label) {
  const row = group.children.find((child) => (
    child.children?.[0]?.textContent === label
  ));
  return row?.children?.[1]?.textContent;
}
assert.equal(eventValue(eventCounts.children[0], "检测批次"), "40");
assert.equal(eventValue(eventCounts.children[0], "模型告警"), "4");
assert.equal(eventValue(eventCounts.children[0], "真实设备异常"), "4");
assert.equal(eventValue(eventCounts.children[1], "检测批次"), "40");
assert.equal(eventValue(eventCounts.children[1], "模型告警"), "6");
assert.equal(eventValue(eventCounts.children[1], "真实设备异常"), "4");
assert.equal(eventValue(eventCounts.children[0], "物料补料"), undefined);
assert.equal(eventValue(eventCounts.children[0], "物料恢复"), undefined);
"""
        completed = subprocess.run(
            [shutil.which("node"), "-e", script, str(source_path)],
            capture_output=True, text=True, encoding="utf-8", timeout=15, check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)

    def test_empty_evidence_keeps_frozen_thresholds_and_is_pending(self):
        from web_app import SimulationManager

        manager = SimulationManager.__new__(SimulationManager)
        config = feat_me.default_comparison_config()
        config["response_time_reduction_target"] = 40.0
        config["efficiency_improvement_target"] = 35.0
        config["dataset_ids"] = ["AMJS.T2.001", "AMJS.T2.002"]
        manager._last_management_efficiency_result = {
            "config_snapshot": config, "requested_datasets": 2, "results": [],
        }
        evidence = json.loads(manager.export_management_efficiency_ledger("json")[2])
        self.assertEqual(evidence["dual_metrics"]["targets"]["response_time_reduction_target"], 40.0)
        self.assertEqual(evidence["dual_metrics"]["targets"]["efficiency_improvement_target"], 35.0)
        self.assertEqual(evidence["dual_metrics"]["status"], "pending_review")
        self.assertIs(evidence["dual_metrics"]["overall_target_met"], False)

    def test_formal_metrics_exclude_retired_response_fields(self):
        evaluator = DualMetricEvaluator()
        manual = [AnomalyLifecycleRecord(outcome="tp")]
        closed = [
            AnomalyLifecycleRecord(outcome="tp"),
            AnomalyLifecycleRecord(outcome="tp"),
        ]
        pair = evaluator.evaluate_dataset_pair(
            "AMJS.T2.001", 100.0, 70.0, manual, closed, truth_count=2
        )
        macro = evaluator.aggregate_macro([pair])

        def check_fields(value):
            if isinstance(value, dict):
                for key, child in value.items():
                    self.assertFalse(key.startswith("r2_"), key)
                    self.assertFalse(key.startswith("response_metric_2"), key)
                    self.assertNotIn(
                        key,
                        {
                            "response_time_mean", "response_time_p50",
                            "response_time_p95", "response_time_max",
                            "t_sense_mean", "t_decision_mean",
                            "response_sample_count",
                        },
                    )
                    check_fields(child)
            elif isinstance(value, list):
                for child in value:
                    check_fields(child)

        check_fields(pair)
        check_fields(macro)
        self.assertIn("response_metric_1_makespan_macro", macro)
        self.assertIn("efficiency_improvement_macro", macro)
        self.assertIn("t_sense", AnomalyLifecycleRecord().to_dict())
        self.assertIn("t_decision", AnomalyLifecycleRecord().to_dict())


if __name__ == "__main__":
    unittest.main()
