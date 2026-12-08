import copy
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from simulator.config import DEFAULT_CONFIG_PATH
from simulator.event import (
    ManualCommandApplyEvent,
    ManualFeedbackFinishEvent,
    MaterialRecoveryEvent,
    MaterialReplenishmentEvent,
)
from simulator.human_control import (
    DEFAULT_MANUAL_PHASE_DURATIONS,
    ManualControlWorkflow,
    PRIORITY_BLOCKING,
    PRIORITY_ORDER,
)
from simulator.management_efficiency import (
    ManagementEfficiencyRunner,
    default_comparison_config,
)
from simulator.simulator import Simulator
from web_app import SimulationManager


def _single_process_dataset():
    from simulator.dataset import list_dataset_sources

    return {
        src["id"]: src
        for src in list_dataset_sources(
            str(Path(__file__).resolve().parents[1] / "datasets")
        )
    }


class ManualControlWorkflowTest(unittest.TestCase):
    def test_dataset_sources_resolve_from_current_checkout(self):
        relocated_file = Path(__file__).resolve().parents[1] / "relocated-checkout" / "tests" / Path(__file__).name
        for source_file in (Path(__file__).resolve(), relocated_file):
            with self.subTest(source_file=str(source_file)):
                with (
                    patch.dict(_single_process_dataset.__globals__, {"__file__": str(source_file)}),
                    patch("simulator.dataset.list_dataset_sources", return_value=[{"id": "fixture"}]) as sources,
                ):
                    self.assertEqual(_single_process_dataset(), {"fixture": {"id": "fixture"}})
                sources.assert_called_once_with(str(source_file.parents[1] / "datasets"))

    def _build_chain_sim(self, dataset_id="fjsp.brandimarte.Mk01.m6j10c3"):
        sources = _single_process_dataset()
        source = sources[dataset_id]
        sim = Simulator(config_path=DEFAULT_CONFIG_PATH, speed=10, realtime=False)
        sim.log_tag = False
        sim.init(
            file_path=source["raw_file"],
            additional_file_path=source["additional_file"],
            process_sources=source.get("processes"),
            process_chain=True,
        )
        return sim

    def test_old_material_feedback_keeps_new_episode_open_for_merging(self):
        sim = self._build_chain_sim()
        workflow = ManualControlWorkflow()
        task, machine = sim.jobs[0].tasks[0], sim.machines[0]
        first = workflow.on_material_shortage(sim, task, machine, {"M1": 5}, {"M1": 5}, 0.0)
        self.assertEqual(first.episode_id, "EP-0001")
        applied = ManualCommandApplyEvent(sim.newEventId(), 14.0, first.episode_id, first.action_type)
        self.assertTrue(workflow.handle_event(sim, applied))
        second = workflow.on_material_shortage(sim, task, machine, {"M1": 5}, {"M1": 5}, 15.0)
        self.assertEqual(second.episode_id, "EP-0002")
        feedback = ManualFeedbackFinishEvent(sim.newEventId(), 17.0, first.episode_id)
        self.assertTrue(workflow.handle_event(sim, feedback))
        self.assertEqual(workflow._open_causes["material:0"], second.episode_id)
        merged = workflow.on_material_shortage(sim, task, machine, {"M1": 5}, {"M1": 5}, 18.0)
        self.assertIs(merged, second)
        self.assertEqual(second.merged_count, 1)
        self.assertEqual(len(workflow.episodes), 2)

    def test_old_material_command_keeps_new_episode_cause_index(self):
        for obsolete in (False, True):
            with self.subTest(obsolete=obsolete):
                sim = self._build_chain_sim()
                workflow = ManualControlWorkflow()
                task, machine = sim.jobs[0].tasks[0], sim.machines[0]
                first = workflow.on_material_shortage(sim, task, machine, {}, {}, 0.0)
                if obsolete:
                    first.obsolete_reason = "superseded"
                else:
                    workflow.handle_event(sim, ManualCommandApplyEvent(
                        sim.newEventId(), 14.0, first.episode_id, first.action_type,
                    ))
                second = workflow.on_material_shortage(sim, task, machine, {}, {}, 15.0)
                late_command = ManualCommandApplyEvent(sim.newEventId(), 16.0, first.episode_id, first.action_type)
                self.assertTrue(workflow.handle_event(sim, late_command))
                self.assertEqual(workflow._open_causes["material:0"], second.episode_id)
                self.assertIs(workflow.on_material_shortage(sim, task, machine, {}, {}, 17.0), second)
                self.assertEqual(len(workflow.episodes), 2)
                self.assertEqual(late_command.result["applied"], not obsolete)

    def test_machine_anomaly_does_not_merge_into_applied_or_obsolete_episode(self):
        for retired_state in ("applied", "obsolete"):
            with self.subTest(retired_state=retired_state):
                sim = self._build_chain_sim()
                workflow = ManualControlWorkflow()
                info = {
                    "machine_id": 0, "anomaly_type": "short_failure",
                    "disposal_method": "wait", "anomaly_started_at": 0.0,
                }
                first = workflow.on_machine_anomaly(sim, info, 0.0)
                if retired_state == "applied":
                    first.t_apply = 9.0
                else:
                    first.obsolete_reason = "machine_recovered_before_decision"
                second = workflow.on_machine_anomaly(sim, info, 10.0)
                self.assertIsNot(second, first)
                self.assertEqual(second.episode_id, "EP-0002")
                self.assertEqual(first.merged_count, 0)
                self.assertIs(workflow.on_machine_anomaly(sim, info, 11.0), second)
                self.assertEqual(second.merged_count, 1)
                self.assertEqual(len(workflow.episodes), 2)

    def test_five_stage_durations_and_conditional_coordination(self):
        runner = ManagementEfficiencyRunner(DEFAULT_CONFIG_PATH)
        config = default_comparison_config("fjsp.brandimarte.Mk01.m6j10c3")
        config["test_mode"] = "cached_anomaly_replay"
        config["scenario"]["order_anomaly"]["insert_enabled"] = False
        config["scenario"]["equipment_anomaly"]["anomaly_types"] = [
            "short_failure",
            "degraded",
            "medium_failure",
        ]
        config["closed_loop"] = {
            "initial_scheduling_method": "Greedy",
            "order_anomaly_method": "Greedy",
            "equipment_anomaly_method": "Greedy",
        }

        class FakeDetectionProvider:
            def __init__(self, process_id):
                self.process_id = int(process_id)

            def predict(self, t, machine_count=None):
                preds = []
                if self.process_id == 1 and int(t) == 5:
                    preds.append(
                        {
                            "machine_id": 0,
                            "is_alarm": True,
                            "anomaly_type": "short_failure",
                            "recommended_duration": 10,
                            "disposal_method": "wait",
                            "fault_event_id": "short-5",
                        }
                    )
                if self.process_id == 2 and int(t) == 40:
                    preds.append(
                        {
                            "machine_id": 0,
                            "is_alarm": True,
                            "anomaly_type": "degraded",
                            "recommended_duration": 15,
                            "disposal_method": "degraded_continue",
                            "fault_event_id": "deg-40",
                        }
                    )
                if self.process_id == 1 and int(t) == 80:
                    preds.append(
                        {
                            "machine_id": 1,
                            "is_alarm": True,
                            "anomaly_type": "medium_failure",
                            "recommended_duration": 20,
                            "disposal_method": "migrate",
                            "fault_event_id": "med-80",
                        }
                    )
                return {
                    "t": int(t),
                    "predictions": preds,
                    "machine_count": machine_count,
                }

        with patch.object(
            SimulationManager,
            "detection_data_for_process",
            new=lambda self, process_id=1: FakeDetectionProvider(process_id),
        ):
            result = runner.run(config)

        wf = result["manual"]["manual_workflow"]
        self.assertIsNotNone(wf)
        self.assertTrue(wf["enabled"])
        self.assertEqual(wf["phase_durations"], DEFAULT_MANUAL_PHASE_DURATIONS)
        episodes = wf["episodes"]

        ep_short = next(ep for ep in episodes if ep["action_type"] == "wait")
        self.assertFalse(ep_short["needs_coordinate"])
        self.assertNotIn("coordinate", ep_short["phases"])
        # 2 + 5 + 0 + 2 = 9.0 min before command application; +3 min feedback concurrent
        self.assertAlmostEqual(ep_short["t_apply"] - ep_short["t_occ"], 9.0, places=5)
        self.assertAlmostEqual(ep_short["t_closed"] - ep_short["t_apply"], 3.0, places=5)

        ep_deg = next(ep for ep in episodes if ep["action_type"] == "degraded_continue")
        self.assertFalse(ep_deg["needs_coordinate"])
        self.assertNotIn("coordinate", ep_deg["phases"])
        self.assertAlmostEqual(ep_deg["t_apply"] - ep_deg["t_occ"], 9.0, places=5)

        ep_med = next(ep for ep in episodes if ep["action_type"] == "migrate")
        self.assertTrue(ep_med["needs_coordinate"])
        self.assertIn("coordinate", ep_med["phases"])
        # 2 + 5 + 5 + 2 = 14.0 min
        self.assertAlmostEqual(ep_med["t_apply"] - ep_med["t_occ"], 14.0, places=5)

    def test_blocking_priority_and_joint_reservation_no_deadlock(self):
        sim = self._build_chain_sim()
        applied = []

        def executor(s, ep, now):
            applied.append((ep.episode_id, ep.priority, round(now, 3)))
            return {"applied": True}

        wf = ManualControlWorkflow(action_executor=executor)
        sim.manual_control_workflow = wf

        # At t=0: an order insert (priority 2) starts verify on coord_stage_1_0 at t=0 -> 2.
        staged = sim.stageOrderInsertForManualApproval(
            current_time=0.0, seed=10, job_count=1
        )
        ep_order = wf.on_order_insert(sim, staged, 0.0)
        self.assertEqual(ep_order.priority, PRIORITY_ORDER)

        # At t=2, when planner is requested, also trigger a blocking anomaly on stage 2 at t=1.
        # Stage 2 anomaly finishes verify at 1+2=3; order finishes verify at 2.
        # Order enters assess at t=2 -> 7, while anomaly assess waits until t=7, then blocking
        # coordinate/decide/release takes planner cleanly without deadlock.
        info = {
            "machine_id": 6,  # stage 2
            "anomaly_type": "long_failure",
            "disposal_method": "reoptimize",
            "anomaly_started_at": 1.0,
            "recovery_time": 31.0,
            "interrupted_task_keys": [],
        }
        ep_blk = wf.on_machine_anomaly(sim, info, 1.0)
        self.assertEqual(ep_blk.priority, PRIORITY_BLOCKING)

        # Pump events to t=50
        sim.updateEventQueue()
        while sim.event_queue and sim.event_queue[0].timestamp <= 50.0:
            ev = sim.event_queue.pop(0)
            sim.curr_time = ev.timestamp
            sim.handleEvent(ev)
            sim.updateEventQueue()

        self.assertIsNotNone(ep_order.t_apply)
        self.assertIsNotNone(ep_blk.t_apply)
        self.assertIsNotNone(ep_order.t_closed)
        self.assertIsNotNone(ep_blk.t_closed)
        # Blocking anomaly must overtake waiting order once both wait for planner at t=7:
        self.assertLess(ep_blk.t_apply, ep_order.t_apply)

    def test_feedback_parallel_does_not_block_recovery_or_makespan(self):
        sim = self._build_chain_sim()
        wf = ManualControlWorkflow(action_executor=lambda s, e, now: {"applied": True})
        sim.manual_control_workflow = wf

        res = sim.startMachineAnomaly(0, "short_failure", 10, current_time=0.0)
        ep = wf.on_machine_anomaly(sim, res, 0.0)

        sim.updateEventQueue()
        recovery_done_at = None
        while sim.event_queue and sim.event_queue[0].timestamp <= 20.0:
            ev = sim.event_queue.pop(0)
            sim.curr_time = ev.timestamp
            sim.handleEvent(ev)
            sim.updateEventQueue()
            if type(ev).__name__ == "MachineRecoveryEvent":
                recovery_done_at = float(ev.timestamp)

        self.assertEqual(recovery_done_at, 10.0)
        self.assertAlmostEqual(ep.t_apply, 9.0, places=5)
        self.assertAlmostEqual(ep.t_closed, 12.0, places=5)
        # Machine was already idle/scheduled cleanly at t=10 before feedback finished at t=12.
        self.assertNotIn(sim.machines[0].machine_status, {"failed", "repairing"})

    def test_obsolete_command_when_machine_recovers_before_apply(self):
        runner = ManagementEfficiencyRunner(DEFAULT_CONFIG_PATH)
        config = default_comparison_config("fjsp.brandimarte.Mk01.m6j10c3")
        config["test_mode"] = "cached_anomaly_replay"
        config["scenario"]["order_anomaly"]["insert_enabled"] = False
        config["closed_loop"] = {
            "initial_scheduling_method": "Greedy",
            "order_anomaly_method": "Greedy",
            "equipment_anomaly_method": "Greedy",
        }

        class ShortMedProvider:
            def __init__(self, process_id):
                self.process_id = int(process_id)

            def predict(self, t, machine_count=None):
                preds = []
                # Machine 0 & 1 both medium_failure duration=15 at t=5 -> recovery at 20.
                # Episode 1 t_apply=19 (<20, applies); Episode 2 t_apply=31 (>=20, obsolete!).
                if self.process_id == 1 and int(t) == 5:
                    preds = [
                        {
                            "machine_id": 0,
                            "is_alarm": True,
                            "anomaly_type": "medium_failure",
                            "recommended_duration": 15,
                            "disposal_method": "migrate",
                            "fault_event_id": "m0",
                        },
                        {
                            "machine_id": 1,
                            "is_alarm": True,
                            "anomaly_type": "medium_failure",
                            "recommended_duration": 15,
                            "disposal_method": "migrate",
                            "fault_event_id": "m1",
                        },
                    ]
                return {"t": int(t), "predictions": preds, "machine_count": machine_count}

        with patch.object(
            SimulationManager,
            "detection_data_for_process",
            new=lambda self, process_id=1: ShortMedProvider(process_id),
        ):
            result = runner.run(config)

        wf = result["manual"]["manual_workflow"]
        self.assertGreaterEqual(wf["obsolete_count"], 1)
        self.assertTrue(
            any(
                ep.get("obsolete_reason") == "machine_recovered_before_decision"
                for ep in wf["episodes"]
            )
        )

    def test_long_failure_triggers_greedy_on_anomaly_and_on_recovery(self):
        runner = ManagementEfficiencyRunner(DEFAULT_CONFIG_PATH)
        config = default_comparison_config("fjsp.brandimarte.Mk01.m6j10c3")
        config["test_mode"] = "cached_anomaly_replay"
        config["scenario"]["order_anomaly"]["insert_enabled"] = False
        config["closed_loop"] = {
            "initial_scheduling_method": "Greedy",
            "order_anomaly_method": "Greedy",
            "equipment_anomaly_method": "Greedy",
        }

        class LongFailProvider:
            def __init__(self, process_id):
                self.process_id = int(process_id)

            def predict(self, t, machine_count=None):
                preds = []
                if self.process_id == 1 and int(t) == 10:
                    preds = [
                        {
                            "machine_id": 0,
                            "is_alarm": True,
                            "anomaly_type": "long_failure",
                            "recommended_duration": 30,
                            "disposal_method": "reoptimize",
                            "fault_event_id": "lf-10",
                        }
                    ]
                return {"t": int(t), "predictions": preds, "machine_count": machine_count}

        with patch.object(
            SimulationManager,
            "detection_data_for_process",
            new=lambda self, process_id=1: LongFailProvider(process_id),
        ):
            result = runner.run(config)

        wf = result["manual"]["manual_workflow"]
        actions = [ep["action_type"] for ep in wf["episodes"]]
        self.assertIn("long_failure_reoptimize", actions)
        self.assertIn("recovery_reoptimize", actions)

        ep_lf = next(ep for ep in wf["episodes"] if ep["action_type"] == "long_failure_reoptimize")
        ep_rec = next(ep for ep in wf["episodes"] if ep["action_type"] == "recovery_reoptimize")
        # Both must wait 14 min (verify 2 + assess 5 + coord 5 + release 2)
        self.assertAlmostEqual(ep_lf["t_apply"] - 10.0, 14.0, places=5)
        self.assertAlmostEqual(ep_rec["t_occ"], 40.0, places=5)
        self.assertAlmostEqual(ep_rec["t_apply"] - 40.0, 14.0, places=5)

        manual_calls = [
            c for c in result["manual"]["reoptimization_calls"] if c.get("phase") == "anomaly"
        ]
        self.assertTrue(any(c.get("trigger") == "equipment_anomaly" and c["method"] == "Greedy" for c in manual_calls))
        self.assertTrue(any(c.get("trigger") == "equipment_recovery" and c["method"] == "Greedy" for c in manual_calls))

    def test_medium_failure_spt_migrate_clamps_transport_to_t_apply(self):
        sim = self._build_chain_sim()
        # Pick machine 0 (stage 1), advance until a job is processing on machine 0
        sim.updateEventQueue()
        started_task = None
        while sim.event_queue:
            ev = sim.event_queue.pop(0)
            sim.curr_time = ev.timestamp
            sim.handleEvent(ev)
            sim.updateEventQueue()
            cand = [
                t
                for j in sim.jobs
                for t in j.tasks
                if t.status == "processing" and t.assigned_machine == 0
            ]
            if cand:
                started_task = cand[0]
                break
        self.assertIsNotNone(started_task)

        def _exec(s, ep, now):
            res = s.migrateInterruptedTasksSPT(
                ep.payload["machine_id"],
                ep.payload["interrupted_task_keys"],
                now,
                ep.payload["recovery_time"],
            )
            return res

        wf = ManualControlWorkflow(action_executor=_exec)
        sim.manual_control_workflow = wf
        t_occ = float(sim.curr_time)
        res = sim.startMachineAnomaly(
            0, "medium_failure", 25, current_time=t_occ, disposal_method="migrate"
        )
        ep = wf.on_machine_anomaly(sim, res, t_occ)

        sim.updateEventQueue()
        while sim.event_queue and sim.event_queue[0].timestamp <= t_occ + 14.0 + 1e-6:
            ev = sim.event_queue.pop(0)
            sim.curr_time = ev.timestamp
            sim.handleEvent(ev)
            sim.updateEventQueue()

        self.assertIsNotNone(ep.t_apply)
        self.assertAlmostEqual(ep.t_apply, t_occ + 14.0, places=5)
        expected_spt = min(
            (m for m in started_task.eligible_machines if m != 0),
            key=lambda m: (started_task.processing_times[m], m),
        )
        self.assertEqual(started_task.assigned_machine, expected_spt)
        if started_task.transport_segments:
            self.assertGreaterEqual(
                started_task.transport_segments[-1]["transport_start"],
                ep.t_apply - 1e-9,
            )

    def test_order_insert_freezes_due_time_at_t_occ_and_releases_at_t_apply(self):
        runner = ManagementEfficiencyRunner(DEFAULT_CONFIG_PATH)
        config = default_comparison_config("fjsp.brandimarte.Mk01.m6j10c3")
        config["anomaly_seed"] = 4
        config["scenario"]["order_anomaly"]["insert_enabled"] = True
        config["scenario"]["equipment_anomaly"]["enabled"] = False
        config["random_anomaly"].update(
            {
                "order_event_count_max": 1,
                "jobs_per_order_min": 1,
                "jobs_per_order_max": 1,
            }
        )
        config["closed_loop"] = {
            "initial_scheduling_method": "Greedy",
            "order_anomaly_method": "Greedy",
            "equipment_anomaly_method": "Greedy",
        }

        result = runner.run(config)
        self.assertEqual(
            result["manual"]["inserted_orders"],
            result["closed_loop"]["inserted_orders"],
        )
        wf = result["manual"]["manual_workflow"]
        order_eps = [
            ep for ep in wf["episodes"] if ep["action_type"] == "order_insert"
        ]
        self.assertEqual(len(order_eps), 1)
        ep_ord = order_eps[0]
        self.assertAlmostEqual(ep_ord["t_apply"] - ep_ord["t_occ"], 14.0, places=5)

    def test_material_shortage_delays_replenishment_until_t_apply(self):
        sim = self._build_chain_sim()
        # Drain material on machine 0 to force material shortage at t=0
        sim.machines[0].materials = {
            k: 0.0 for k in sim.machines[0].materials
        } or {"M1": 0.0}

        # Ensure an operation on machine 0 actually has material requirements
        target_task = next(
            (
                t
                for j in sim.jobs
                for t in j.tasks
                if t.assigned_machine == 0
            ),
            None,
        )
        self.assertIsNotNone(target_task)
        if not target_task.material_consumption:
            target_task.material_consumption = {"MAT-TEST": 5.0}

        dispatched_times = []

        def _exec(s, ep, now):
            if ep.action_type == "material_replenishment":
                for item in ep.payload["waiting_tasks"]:
                    res = s.dispatchApprovedMaterialReplenishment(
                        item["job_id"],
                        item["operation_id"],
                        item["machine_id"],
                        now,
                    )
                    if res.get("dispatched"):
                        dispatched_times.append(now)
                return {"applied": True}
            return {"applied": True}

        wf = ManualControlWorkflow(action_executor=_exec)
        sim.manual_control_workflow = wf

        # Ensure shortages occur on target_task
        req = sim._operationMaterialRequirements(target_task.job_id, target_task.operation_id)
        for mat_id in req:
            sim.machines[0].materials[mat_id] = 0.0

        repl, rec = sim._ensureMaterialRecoveryEvents(
            target_task, sim.machines[0], req, current_time=0.0
        )
        self.assertIsNone(repl)
        self.assertIsNone(rec)
        self.assertEqual(len(wf.episodes), 1)
        ep_mat = wf.episodes[wf.episode_order[0]]
        self.assertEqual(ep_mat.action_type, "material_replenishment")

        repl_events = []
        rec_events = []
        sim.updateEventQueue()
        while sim.event_queue and sim.event_queue[0].timestamp <= 40.0:
            ev = sim.event_queue.pop(0)
            sim.curr_time = ev.timestamp
            if isinstance(ev, MaterialReplenishmentEvent):
                repl_events.append(float(ev.timestamp))
            if isinstance(ev, MaterialRecoveryEvent):
                rec_events.append(float(ev.timestamp))
            sim.handleEvent(ev)
            sim.updateEventQueue()

        # Also simulate an operation-start check on target_task merged into the same episode;
        # all waiting tasks dispatch at t_apply = 14.0 and recover at t = 34.0.
        self.assertTrue(dispatched_times)
        self.assertTrue(all(t == 14.0 for t in dispatched_times))
        self.assertTrue(repl_events)
        self.assertTrue(all(t == 14.0 for t in repl_events))
        self.assertTrue(rec_events)
        self.assertTrue(all(t == 34.0 for t in rec_events))

    def test_disabled_manual_workflow_matches_greedy_closed_loop(self):
        runner = ManagementEfficiencyRunner(DEFAULT_CONFIG_PATH)
        config = default_comparison_config("fjsp.brandimarte.Mk01.m6j10c3")
        config["manual_control"] = {"enabled": False}
        config["test_mode"] = "cached_anomaly_replay"
        config["closed_loop"] = {
            "initial_scheduling_method": "Greedy",
            "order_anomaly_method": "Greedy",
            "equipment_anomaly_method": "Greedy",
        }

        class FakeProvider:
            def __init__(self, process_id):
                self.process_id = int(process_id)

            def predict(self, t, machine_count=None):
                preds = []
                if self.process_id == 1 and int(t) == 15:
                    preds = [
                        {
                            "machine_id": 0,
                            "is_alarm": True,
                            "anomaly_type": "medium_failure",
                            "recommended_duration": 20,
                            "disposal_method": "migrate",
                            "fault_event_id": "m15",
                        }
                    ]
                return {"t": int(t), "predictions": preds, "machine_count": machine_count}

        with patch.object(
            SimulationManager,
            "detection_data_for_process",
            new=lambda self, process_id=1: FakeProvider(process_id),
        ):
            result = runner.run(config)

        self.assertIsNone(result["manual"]["manual_workflow"])
        self.assertAlmostEqual(
            result["manual"]["makespan"],
            result["closed_loop"]["makespan"],
            places=5,
        )
        self.assertAlmostEqual(
            result["manual"]["energy"],
            result["closed_loop"]["energy"],
            places=5,
        )

    def test_recovered_anomalies_cancel_pending_episodes_without_starving_orders(self):
        """Obsolete queued anomaly episodes must be cancelled on recovery, not starve orders."""
        sim = self._build_chain_sim()
        wf = ManualControlWorkflow(action_executor=lambda s, ep, now: {"applied": True})
        sim.manual_control_workflow = wf

        # Inject 6 short failures at t=0 (duration=10, all recover at t=10).
        anom_episodes = []
        for mid in range(6):
            res = sim.startMachineAnomaly(mid, "short_failure", 10, current_time=0.0)
            anom_episodes.append(wf.on_machine_anomaly(sim, res, 0.0))

        # Queue a lower-priority order insert at t=1.
        staged = sim.stageOrderInsertForManualApproval(
            current_time=1.0, seed=77, job_count=1
        )
        ep_order = wf.on_order_insert(sim, staged, 1.0)

        sim.updateEventQueue()
        while sim.event_queue and sim.event_queue[0].timestamp <= 60.0:
            ev = sim.event_queue.pop(0)
            sim.curr_time = ev.timestamp
            sim.handleEvent(ev)
            sim.updateEventQueue()

        # Queued episodes that recovered at t=10 must be cancelled as obsolete
        # without ever consuming planner decide_release/apply time.
        obsolete_eps = [
            ep
            for ep in anom_episodes
            if ep.obsolete_reason == "machine_recovered_before_decision"
        ]
        self.assertGreaterEqual(len(obsolete_eps), 4)
        for ep in obsolete_eps:
            self.assertIsNone(ep.t_apply)
            self.assertIsNotNone(ep.t_closed)
            self.assertLessEqual(ep.t_closed, 15.0)

        # Because obsolete episodes were dropped on recovery, the order insert
        # was NOT starved behind 6*7=42+ minutes of dead planner work.
        self.assertIsNotNone(ep_order.t_apply)
        self.assertLess(ep_order.t_apply, 30.0)


if __name__ == "__main__":
    unittest.main()
