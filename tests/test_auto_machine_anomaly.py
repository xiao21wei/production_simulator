import unittest
from unittest.mock import patch
from simulator.config import DEFAULT_CONFIG_PATH
from simulator.simulator import Simulator
from web_app import SimulationManager


class AutoMachineAnomalyTest(unittest.TestCase):
    def _manager(self):
        simulator = Simulator(realtime=False)
        simulator.log_tag = False
        simulator.init()
        simulator.updateEventQueue()
        manager = SimulationManager(
            config_path=DEFAULT_CONFIG_PATH,
            speed=10,
            realtime=False,
            anomaly_handling_enabled=True,
        )
        manager.simulator = simulator
        manager.selected_source = manager.datasets_by_id[
            manager.default_dataset_id
        ]
        manager.state.prepare(10)
        manager.state.selected_dataset = {
            "id": manager.default_dataset_id,
        }
        manager.state.set_running(simulator)
        return simulator, manager

    def test_auto_machine_anomaly_triggers_every_50_steps(self):
        simulator, manager = self._manager()
        simulator.machines[0].machine_status = "failed"
        simulator.machines[0].anomaly_type = "long_failure"
        calls = []
        def insert_kg(machine_id, process_id=None, insert_source="manual"):
            calls.append((machine_id, process_id, insert_source))
            return {
                "anomaly_type": "short_failure",
                "duration": 5,
                "disposal_method": "wait",
                "kg_summary": {"recommended_duration": 5},
            }

        result = manager.set_auto_machine_anomaly(True)

        self.assertTrue(result["auto_machine_anomaly"]["enabled"])
        self.assertNotIn("machine_id", result["auto_machine_anomaly"])
        self.assertEqual(
            manager.next_auto_machine_anomaly_time,
            50,
        )
        simulator.curr_time = 49
        manager._maybe_auto_insert_machine_anomaly()
        self.assertEqual(calls, [])

        with (
            patch.object(
                manager,
                "insert_machine_anomaly_from_kg",
                side_effect=insert_kg,
            ),
            patch("web_app.random.Random") as random_cls,
        ):
            random_cls.return_value.choice.side_effect = (
                lambda values: values[0]
            )
            simulator.curr_time = 50
            manager._maybe_auto_insert_machine_anomaly()
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0], (1, 1, "auto"))
            self.assertEqual(
                manager.next_auto_machine_anomaly_time,
                100,
            )

            simulator.curr_time = 99
            manager._maybe_auto_insert_machine_anomaly()
            self.assertEqual(len(calls), 1)
            simulator.curr_time = 100
            manager._maybe_auto_insert_machine_anomaly()
            self.assertEqual(len(calls), 2)

        self.assertEqual(manager.auto_machine_anomaly_count, 2)
        state = manager.state.snapshot()["auto_machine_anomaly"]
        self.assertEqual(state["count"], 2)
        self.assertEqual(state["next_time"], 150)
        self.assertEqual(state["last"]["duration"], 5)

        manager.set_auto_machine_anomaly(False)
        simulator.curr_time = 160
        manager._maybe_auto_insert_machine_anomaly()
        self.assertEqual(len(calls), 2)
        self.assertIsNone(manager.next_auto_machine_anomaly_time)


if __name__ == "__main__":
    unittest.main()
