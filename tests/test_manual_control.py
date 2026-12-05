import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from simulator.event import MachineAnomalyEvent
from simulator.human_control import DEFAULT_PHASE_BOUNDS, ManualControlPolicy
from simulator.scenario_replay import (
    audit_run_result,
    build_four_process_simulator,
)


class ManualControlPolicyTest(unittest.TestCase):
    def test_5_stage_deterministic_timings_and_nonblocking_feedback(self):
        with tempfile.TemporaryDirectory() as tmp:
            sim, _, _ = build_four_process_simulator("Mk01", work_dir=tmp)
            hcfg = dict(sim.human_control_config)
            hcfg["time_scale"] = 1.0
            hcfg["deterministic"] = True
            policy = ManualControlPolicy(
                human_config=hcfg,
                control_config=sim.control_config,
                master_seed=42,
                scenario_id="unit_5stage",
                replicate_id=0,
            )
            sim.attach_control_policy(policy)
            sim.addEvent(
                MachineAnomalyEvent(
                    sim.newEventId(),
                    20.0,
                    0,
                    "long_failure",
                    35.0,
                    disposal_method="reoptimize",
                )
            )
            sim.updateEventQueue()
            self.assertTrue(sim.run())

            eps = policy.iter_episodes()
            self.assertEqual(len(eps), 1)
            ep = eps[0]
            self.assertAlmostEqual(ep.t_occ, 20.0, places=6)
            self.assertAlmostEqual(ep.t_obs, 20.0, places=6)
            self.assertAlmostEqual(ep.t_recover, 55.0, places=6)

            verify = ep.phases["verify"]
            assess = ep.phases["assess"]
            coord = ep.phases["coordinate"]
            decide = ep.phases["decide_release"]
            feedback = ep.phases["feedback"]

            self.assertAlmostEqual(
                verify["duration"],
                sum(DEFAULT_PHASE_BOUNDS["verify_sudden_fault"]) / 3.0,
                places=6,
            )
            self.assertAlmostEqual(
                assess["duration"],
                sum(DEFAULT_PHASE_BOUNDS["assess_complex"]) / 3.0,
                places=6,
            )
            self.assertAlmostEqual(
                coord["duration"],
                sum(DEFAULT_PHASE_BOUNDS["coordinate"]) / 3.0,
                places=6,
            )
            self.assertLessEqual(verify["end"], assess["start"] + 1e-9)
            self.assertLessEqual(assess["end"], coord["start"] + 1e-9)
            self.assertLessEqual(coord["end"], decide["start"] + 1e-9)
            self.assertIsNotNone(ep.t_apply)
            self.assertGreaterEqual(ep.t_apply, decide["end"] - 1e-9)
            # Non-blocking feedback begins at t_apply and does not delay t_apply.
            self.assertAlmostEqual(feedback["start"], ep.t_apply, places=6)
            self.assertAlmostEqual(ep.t_closed, feedback["end"], places=6)

            audit = audit_run_result(sim, policy)
            self.assertTrue(audit["passed"], audit["violations"])

    def test_finite_planner_and_coordinator_queueing_no_overlap(self):
        with tempfile.TemporaryDirectory() as tmp:
            sim, _, _ = build_four_process_simulator("Mk01", work_dir=tmp)
            stage1 = [m.machine_id for m in sim.machines if m.stage_id == 1]
            self.assertGreaterEqual(len(stage1), 2)

            hcfg = dict(sim.human_control_config)
            hcfg["time_scale"] = 1.0
            hcfg["deterministic"] = True
            hcfg["planner_count"] = 1
            hcfg["stage_coordinator_count"] = 1
            policy = ManualControlPolicy(
                human_config=hcfg,
                control_config=sim.control_config,
                master_seed=7,
                scenario_id="unit_queue",
                replicate_id=0,
            )
            sim.attach_control_policy(policy)
            sim.addEvent(
                MachineAnomalyEvent(
                    sim.newEventId(),
                    12.0,
                    stage1[0],
                    "medium_failure",
                    22.0,
                    disposal_method="migrate",
                )
            )
            sim.addEvent(
                MachineAnomalyEvent(
                    sim.newEventId(),
                    12.0,
                    stage1[1],
                    "medium_failure",
                    22.0,
                    disposal_method="migrate",
                )
            )
            sim.updateEventQueue()
            self.assertTrue(sim.run())

            eps = policy.iter_episodes()
            self.assertEqual(len(eps), 2)
            total_wait = sum(
                phase.get("wait", 0.0)
                for ep in eps
                for phase in ep.phases.values()
            )
            self.assertGreater(total_wait, 0.0)
            audit = audit_run_result(sim, policy)
            self.assertTrue(audit["passed"], audit["violations"])

    def test_short_failure_natural_recovery_and_obsolete_reoptimize_skip(self):
        # Case A: short_failure waits cleanly on natural recovery under slow manual team.
        with tempfile.TemporaryDirectory() as tmp:
            sim, _, _ = build_four_process_simulator("Mk01", work_dir=tmp)
            hcfg = dict(sim.human_control_config)
            hcfg["time_scale"] = 2.0
            hcfg["deterministic"] = True
            policy = ManualControlPolicy(
                human_config=hcfg,
                control_config=sim.control_config,
                master_seed=11,
                scenario_id="unit_short",
            )
            sim.attach_control_policy(policy)
            sim.addEvent(
                MachineAnomalyEvent(
                    sim.newEventId(),
                    15.0,
                    0,
                    "short_failure",
                    8.0,
                    disposal_method="wait",
                )
            )
            sim.updateEventQueue()
            self.assertTrue(sim.run())
            ep = policy.iter_episodes()[0]
            self.assertAlmostEqual(ep.t_recover, 23.0, places=6)
            self.assertGreater(ep.t_apply, ep.t_recover)
            self.assertTrue(audit_run_result(sim, policy)["passed"])

        # Case B: ultra-slow coordinate finishes after recovery -> obsolete_skip.
        with tempfile.TemporaryDirectory() as tmp:
            sim, _, _ = build_four_process_simulator("Mk01", work_dir=tmp)
            hcfg = dict(sim.human_control_config)
            hcfg["time_scale"] = 3.0
            hcfg["deterministic"] = True
            policy = ManualControlPolicy(
                human_config=hcfg,
                control_config=sim.control_config,
                master_seed=12,
                scenario_id="unit_obsolete",
            )
            sim.attach_control_policy(policy)
            sim.addEvent(
                MachineAnomalyEvent(
                    sim.newEventId(),
                    10.0,
                    0,
                    "long_failure",
                    25.0,
                    disposal_method="reoptimize",
                )
            )
            sim.updateEventQueue()
            self.assertTrue(sim.run())
            ep = policy.iter_episodes()[0]
            self.assertEqual(ep.obsolete_reason, "machine_recovered_before_decision")
            self.assertEqual(ep.decision_action, "obsolete_skip")
            self.assertTrue(audit_run_result(sim, policy)["passed"])

    def test_material_shortage_replenishment_at_t_apply_plus_lead_time(self):
        with tempfile.TemporaryDirectory() as tmp:
            sim, _, _ = build_four_process_simulator("Mk01", work_dir=tmp)
            # Zero out initial material inventory on machine 0 to force immediate shortage.
            for mat_id in list(sim.machines[0].materials.keys()):
                sim.machines[0].materials[mat_id] = 0.0

            hcfg = dict(sim.human_control_config)
            hcfg["time_scale"] = 1.0
            hcfg["deterministic"] = True
            policy = ManualControlPolicy(
                human_config=hcfg,
                control_config=sim.control_config,
                master_seed=19,
                scenario_id="unit_shortage",
            )
            sim.attach_control_policy(policy)
            self.assertTrue(sim.run())

            shortage_eps = [
                ep for ep in policy.iter_episodes() if ep.category == "material_shortage"
            ]
            self.assertGreaterEqual(len(shortage_eps), 1)
            for ep in shortage_eps:
                if ep.obsolete_reason is None:
                    self.assertGreater(ep.t_apply, ep.t_obs)
                    self.assertAlmostEqual(
                        ep.t_effect,
                        ep.t_apply + sim.material_replenishment_lead_time,
                        places=6,
                    )
            audit = audit_run_result(sim, policy)
            self.assertTrue(audit["passed"], audit["violations"])

    def test_same_cause_coalescing_increments_merged_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            sim, _, _ = build_four_process_simulator("Mk01", work_dir=tmp)
            policy = ManualControlPolicy(
                human_config=sim.human_control_config,
                control_config=sim.control_config,
                master_seed=23,
                scenario_id="unit_coalesce",
            )
            sim.attach_control_policy(policy)
            task = sim.jobs[0].tasks[0]
            machine = sim.machines[0]
            ep1 = policy.on_material_shortage_truth(
                sim,
                task,
                machine,
                {"M1": 10.0},
                {"M1": 10.0},
                now=5.0,
            )
            ep2 = policy.on_material_shortage_truth(
                sim,
                task,
                machine,
                {"M1": 10.0},
                {"M1": 10.0},
                now=7.0,
            )
            self.assertIs(ep1, ep2)
            self.assertEqual(len(policy.iter_episodes()), 1)
            self.assertEqual(ep1.merged_count, 1)

    def test_makespan_guarded_portfolio_monotonic_and_legacy_greedy_intact(self):
        with tempfile.TemporaryDirectory() as tmp:
            sim, _, _ = build_four_process_simulator("Mk03", work_dir=tmp)
            now = float(sim.curr_time)
            greedy_assignments = sim._greedyUnfinishedAssignments()
            self.assertTrue(greedy_assignments)

            # Verify legacy greedy still strictly picks min processing time per task.
            for (job_id, op_id), machine_id in greedy_assignments.items():
                task = sim.jobs[job_id].tasks[op_id]
                expected_fastest = min(
                    task.eligible_machines,
                    key=lambda mid: (task.processing_times[mid], mid),
                )
                self.assertEqual(machine_id, expected_fastest)

            # Build keep-current baseline map on the same task set.
            keep_assignments = {
                key: (
                    sim.jobs[key[0]].tasks[key[1]].assigned_machine
                    if sim.jobs[key[0]].tasks[key[1]].assigned_machine
                    in sim.jobs[key[0]].tasks[key[1]].eligible_machines
                    else greedy_assignments[key]
                )
                for key in greedy_assignments
            }

            guarded_assignments, guarded_score = (
                sim._makespanGuardedUnfinishedAssignments(now)
            )
            self.assertEqual(
                set(guarded_assignments.keys()),
                set(greedy_assignments.keys()),
            )

            eval_guarded = sim._evaluateUnfinishedAssignmentsMakespan(
                guarded_assignments,
                now,
            )
            eval_greedy = sim._evaluateUnfinishedAssignmentsMakespan(
                greedy_assignments,
                now,
            )
            eval_keep = sim._evaluateUnfinishedAssignmentsMakespan(
                keep_assignments,
                now,
            )
            self.assertAlmostEqual(guarded_score[0], eval_guarded[0], places=6)
            self.assertLessEqual(eval_guarded[0], eval_greedy[0] + 1e-9)
            self.assertLessEqual(eval_guarded[0], eval_keep[0] + 1e-9)


if __name__ == "__main__":
    unittest.main()
