import random
import os
import json
import math
import subprocess
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock, patch

from HLS_test import hls_engine
from HLS_test.hls_engine import HLSDeploymentEngine
from HLS_test.drl_engine import _load_drl_inference
from HLS_test.hcpga_engine import _load_hcpga_inference
from model_test_worker import seed_random_generators


class HLSEngineModuleIsolationTest(unittest.TestCase):
    def test_worker_reseeds_global_random_generators(self):
        seed_random_generators("hcpga", 2)
        first = [random.random() for _ in range(3)]
        seed_random_generators("hcpga", 2)
        second = [random.random() for _ in range(3)]

        self.assertEqual(first, second)

    def test_drl_and_hcpga_inference_modules_do_not_shadow_each_other(self):
        drl = _load_drl_inference()
        hcpga = _load_hcpga_inference()

        self.assertNotEqual(drl.__file__, hcpga.__file__)
        self.assertTrue(callable(drl.DRLSolver))
        self.assertTrue(callable(hcpga.HCPGASolver))


class HLSWSLBridgeTest(unittest.TestCase):
    def _engine(self):
        engine = object.__new__(HLSDeploymentEngine)
        engine._use_wsl = True
        engine._wsl_distro = "Ubuntu-22.04"
        engine._wsl_semaphore = threading.BoundedSemaphore(1)
        engine.executable = Path("C:/runtime/production_scheduling")
        return engine

    def test_windows_paths_preserve_spaces_and_unicode(self):
        self.assertEqual(
            HLSDeploymentEngine._windows_to_wsl_path(
                "C:\\Users\\test user\\\u6a21\u62df\u5668\\case.fjs"
            ),
            "/mnt/c/Users/test user/\u6a21\u62df\u5668/case.fjs",
        )
        with self.assertRaisesRegex(ValueError, "UNC"):
            HLSDeploymentEngine._windows_to_wsl_path("\\\\server\\share\\x.fjs")
        with self.assertRaisesRegex(ValueError, "absolute"):
            HLSDeploymentEngine._windows_to_wsl_path("relative.fjs")

    @unittest.skipUnless(os.name == "nt", "Windows WSL bridge")
    def test_windows_elf_skips_chmod_and_copy(self):
        with tempfile.TemporaryDirectory() as directory:
            executable = Path(directory) / "production_scheduling"
            executable.write_bytes(b"\x7fELFtest")
            with patch.object(hls_engine.os, "name", "nt"), patch.object(
                type(executable), "chmod"
            ) as chmod, patch.object(hls_engine.shutil, "copy2") as copy:
                engine = HLSDeploymentEngine({}, executable)
            self.assertTrue(engine._use_wsl)
            self.assertEqual(engine.executable, executable.resolve())
            chmod.assert_not_called()
            copy.assert_not_called()

    def test_windows_non_elf_keeps_native_runner(self):
        with tempfile.TemporaryDirectory() as directory:
            executable = Path(directory) / "solver.exe"
            executable.write_bytes(b"MZtest")
            with patch.object(hls_engine.os, "name", "nt"), patch.object(
                hls_engine.os, "access", return_value=True
            ), patch.object(hls_engine, "_get_wsl_semaphore") as semaphore:
                engine = HLSDeploymentEngine({}, executable)
            self.assertFalse(engine._use_wsl)
            semaphore.assert_not_called()

    def test_wslenv_merges_all_solver_variables_without_duplicates(self):
        environment = {"WSLENV": "EXISTING/p:HLS_ENABLE_GREEDY:HLS_ENABLE_GREEDY/u"}
        HLSDeploymentEngine._merge_wslenv(environment)
        entries = environment["WSLENV"].split(":")
        self.assertIn("EXISTING/p", entries)
        self.assertEqual(len(entries), len({entry.split("/")[0] for entry in entries}))
        self.assertEqual(len(hls_engine.HLS_ENVIRONMENT), 16)
        for name in hls_engine.HLS_ENVIRONMENT:
            self.assertIn("u", next(entry for entry in entries if entry.split("/")[0] == name).split("/")[1])

    def test_native_posix_branch_does_not_use_wsl_or_semaphore(self):
        with tempfile.TemporaryDirectory() as directory:
            executable = Path(directory) / "solver"
            executable.write_bytes(b"\x7fELFtest")
            with patch.object(hls_engine.os, "name", "posix"), patch.object(
                hls_engine.os, "access", return_value=True
            ), patch.object(hls_engine, "_get_wsl_semaphore") as semaphore:
                engine = HLSDeploymentEngine({}, executable)
            self.assertFalse(engine._use_wsl)
            semaphore.assert_not_called()
            completed = subprocess.CompletedProcess([], 0, 'HLS_RESULT_JSON: {"makespan":1,"schedule":[]}', "")
            with patch.object(hls_engine.subprocess, "run", return_value=completed) as run:
                engine._run_native(executable, .75, .3, 1, 1, 2, 1, 1, 2)
            self.assertEqual(run.call_args.args[0][0], str(executable))
            self.assertNotIn("wsl.exe", run.call_args.args[0])

    @unittest.skipUnless(os.name == "nt", "Windows WSL bridge")
    def test_timeout_cleans_only_this_group_and_reaps_host_process(self):
        engine = self._engine()
        process = Mock()
        process.communicate.side_effect = [subprocess.TimeoutExpired("wsl.exe", 21), ("", "")]
        process.poll.return_value = None
        with patch.object(hls_engine.subprocess, "Popen", return_value=process) as popen, patch.object(
            engine, "_cleanup_wsl_run"
        ) as cleanup:
            with self.assertRaisesRegex(RuntimeError, "exceeded"):
                engine._run_wsl([str(engine.executable), "C:/temp/a.fjs", "2"], {}, 1)
        cleanup.assert_called_once()
        process.terminate.assert_called_once()
        self.assertEqual(process.communicate.call_args_list[0].kwargs["timeout"], 21)
        argv = popen.call_args.args[0]
        self.assertIn("--kill-after=5", argv)
        self.assertNotIn("--terminate", argv)
        self.assertEqual(argv[:4], ["wsl.exe", "-d", "Ubuntu-22.04", "--exec"])

    def test_nonzero_and_malformed_results_include_output_evidence(self):
        engine = self._engine()
        for completed in (
            subprocess.CompletedProcess([], 124, "solver stdout", "solver stderr"),
            subprocess.CompletedProcess([], 0, "invalid result", "parser stderr"),
            subprocess.CompletedProcess([], 0, "HLS_RESULT_JSON: []", "schema stderr"),
            subprocess.CompletedProcess([], 0, 'HLS_RESULT_JSON: {"makespan":NaN,"schedule":[]}', ""),
        ):
            with self.subTest(code=completed.returncode), patch.object(
                engine, "_run_wsl", return_value=completed
            ):
                with self.assertRaisesRegex(RuntimeError, "stdout=.*stderr|stderr=.*stdout"):
                    engine._run_native(Path("C:/a.fjs"), .75, .3, 1, 1, 2, 1, 1, 2)

    @unittest.skipUnless(os.name == "nt", "Windows WSL bridge")
    def test_wsl_concurrency_gate_and_invalid_limit(self):
        engine = self._engine()
        active = 0
        maximum = 0
        lock = threading.Lock()

        def popen(*args, **kwargs):
            nonlocal active, maximum
            with lock:
                active += 1
                maximum = max(maximum, active)
            process = Mock(returncode=0)
            def communicate(**kwargs):
                nonlocal active
                time.sleep(.02)
                with lock:
                    active -= 1
                return "", ""
            process.communicate.side_effect = communicate
            return process

        with patch.object(hls_engine.subprocess, "Popen", side_effect=popen), patch.object(
            engine, "_cleanup_wsl_run"
        ), ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(lambda _: engine._run_wsl(
                [str(engine.executable), "C:/temp/a.fjs"], {}, 1), range(3)))
        self.assertEqual(maximum, 1)
        for value in ("0", "-1", "invalid"):
            with patch.object(hls_engine, "_WSL_SEMAPHORE", None), patch.dict(
                os.environ, {"HLS_WSL_MAX_CONCURRENCY": value}
            ), self.assertRaisesRegex(ValueError, "HLS_WSL_MAX_CONCURRENCY"):
                hls_engine._get_wsl_semaphore()

    @unittest.skipUnless(os.name == "nt", "Windows WSL integration")
    def test_real_wsl_host_timeout_kills_only_the_solver_group(self):
        root = Path(__file__).resolve().parents[1]
        engine = HLSDeploymentEngine(
            json.loads((root / "HLS_test/config.json").read_text(encoding="utf-8")),
            root / "HLS_test/runtime/bin/production_scheduling",
        )
        original = subprocess.Popen.communicate
        interrupted = False

        def communicate(process, *args, **kwargs):
            nonlocal interrupted
            if not interrupted and hls_engine._WSL_RUN_SCRIPT in process.args:
                interrupted = True
                time.sleep(2)
                raise subprocess.TimeoutExpired(process.args, .001)
            return original(process, *args, **kwargs)

        with tempfile.TemporaryDirectory(prefix="hls timeout ") as directory:
            instance = Path(directory) / "AMJS.T2.001.fjs"
            instance.write_text((root / "datasets/raw/AMJS.T2.001.fjs").read_text(encoding="utf-8"),
                                encoding="utf-8")
            with patch.object(subprocess.Popen, "communicate", communicate):
                with self.assertRaisesRegex(RuntimeError, "exceeded"):
                    engine._run_native(instance, .75, .3, 100000, 200, 96, 60, 30, 2)
        self.assertTrue(interrupted)
        check = subprocess.run(
            ["wsl.exe", "-d", engine._wsl_distro, "--exec", "pgrep", "-f",
             "^/mnt/.*/production_scheduling "],
            capture_output=True, text=True, timeout=10, check=False,
        )
        self.assertEqual(check.returncode, 1, check.stdout)

    def test_native_solver_raw_compacts_unused_trailing_machines(self):
        engine = self._engine()
        full_raw, full_dims = engine._normalize_raw("2 2 1\n1 1 1 5\n1 1 2 4\n")
        self.assertEqual(engine._native_solver_raw(full_raw, full_dims), full_raw)
        self.assertEqual(full_dims["num_machines"], 2)

        sparse_raw, sparse_dims = engine._normalize_raw("2 10 1\n1 1 3 5\n1 1 7 4\n")
        compacted = engine._native_solver_raw(sparse_raw, sparse_dims)
        self.assertEqual(compacted, "2 7 1\n1 1 3 5\n1 1 7 4\n")
        self.assertEqual(sparse_dims["num_machines"], 10)
        self.assertEqual(sparse_raw.splitlines()[0], "2 10 1")

    @unittest.skipUnless(os.name == "nt", "Windows WSL integration")
    def test_real_windows_wsl_predict_handles_unused_trailing_machines(self):
        root = Path(__file__).resolve().parents[1]
        config = json.loads((root / "HLS_test/config.json").read_text(encoding="utf-8"))
        engine = HLSDeploymentEngine(config, root / "HLS_test/runtime/bin/production_scheduling")
        self.assertTrue(engine._use_wsl)

        t001_lines = (root / "datasets/raw/AMJS.T2.001.fjs").read_text(encoding="utf-8").splitlines()
        t001_header = t001_lines[0].split()
        t001_header[1] = "7"
        t001_bumped = "\n".join([" ".join(t001_header), *t001_lines[1:]]) + "\n"

        cases = [
            ("AMJS.T2.006", (root / "datasets/raw/AMJS.T2.006.fjs").read_text(encoding="utf-8"), 15),
            ("AMJS.T2.001_M7", t001_bumped, 7),
            ("only_m1_M10", "1 10 1\n2 1 1 5 1 1 4\n", 10),
            ("only_m3_m7_M10", "2 10 1\n1 1 3 5\n1 1 7 4\n", 10),
        ]
        for instance_name, raw_lines, orig_m in cases:
            with self.subTest(instance_name=instance_name):
                result = engine.predict({
                    "raw_lines": raw_lines,
                    "instance_name": instance_name,
                    "seed": 2,
                    "total_time_seconds": 1,
                })
                self.assertTrue(result["success"])
                self.assertTrue(result["feasible"])
                self.assertEqual(result["n_machines"], orig_m)
                self.assertEqual(len(result["schedule"]), result["n_operations"])

        check = subprocess.run(
            ["wsl.exe", "-d", engine._wsl_distro, "--exec", "pgrep", "-f",
             "^/mnt/.*/production_scheduling "],
            capture_output=True, text=True, timeout=10, check=False,
        )
        self.assertEqual(check.returncode, 1, check.stdout)

    @unittest.skipUnless(os.name == "nt", "Windows WSL integration")
    def test_real_windows_wsl_fjs_predict_is_feasible_and_leaves_no_process(self):
        root = Path(__file__).resolve().parents[1]
        config = json.loads((root / "HLS_test/config.json").read_text(encoding="utf-8"))
        engine = HLSDeploymentEngine(config, root / "HLS_test/runtime/bin/production_scheduling")
        self.assertTrue(engine._use_wsl)
        result = engine.predict({
            "raw_lines": (root / "datasets/raw/AMJS.T2.001.fjs").read_text(encoding="utf-8"),
            "instance_name": "AMJS.T2.001", "seed": 2, "total_time_seconds": 1,
        })
        self.assertTrue(result["success"])
        self.assertTrue(result["feasible"])
        self.assertEqual(len(result["schedule"]), result["n_operations"])
        self.assertTrue(math.isfinite(result["objectives"]["makespan"]))
        self.assertGreater(result["objectives"]["makespan"], 0)
        check = subprocess.run(
            ["wsl.exe", "-d", engine._wsl_distro, "--exec", "pgrep", "-f",
             "^/mnt/.*/production_scheduling "],
            capture_output=True, text=True, timeout=10, check=False,
        )
        self.assertEqual(check.returncode, 1, check.stdout)


class DeterministicHlsTest(unittest.TestCase):
    def test_fixed_iteration_mode_repeats_exactly_and_ignores_wall_time(self):
        root = Path(__file__).resolve().parents[1]
        config = json.loads(
            (root / "HLS_test/config.json").read_text(encoding="utf-8")
        )
        engine = HLSDeploymentEngine(
            config,
            root / "HLS_test/runtime/bin/production_scheduling",
        )
        request = {
            "raw_lines": (
                root / "datasets/raw/AMJS.T2.001.fjs"
            ).read_text(encoding="utf-8"),
            "instance_name": "AMJS.T2.001",
            "seed": 42,
            "search_mode": 0.75,
            "random_strategy": 0.3,
            "max_repeat_count": 100000,
            "max_iter_count": 12,
            "population_size": 8,
            "tabu_length": 60,
        }

        first = engine.predict_deterministic(
            {**request, "total_time_seconds": 5}
        )
        second = engine.predict_deterministic(
            {**request, "total_time_seconds": 60}
        )

        self.assertTrue(first["deterministic"])
        self.assertEqual(first["execution_mode"], "fixed_iterations")
        self.assertTrue(first["time_budget_ignored"])
        self.assertEqual(first["iterations_executed"], 12)
        self.assertEqual(second["iterations_executed"], 12)
        self.assertEqual(first["schedule"], second["schedule"])
        self.assertEqual(first["objectives"], second["objectives"])
        self.assertEqual(
            len(first["schedule"]),
            first["n_operations"],
        )


if __name__ == "__main__":
    unittest.main()
