import unittest

from HLS_test.drl_engine import _load_drl_inference
from HLS_test.hcpga_engine import _load_hcpga_inference


class HLSEngineModuleIsolationTest(unittest.TestCase):
    def test_drl_and_hcpga_inference_modules_do_not_shadow_each_other(self):
        drl = _load_drl_inference()
        hcpga = _load_hcpga_inference()

        self.assertNotEqual(drl.__file__, hcpga.__file__)
        self.assertTrue(callable(drl.DRLSolver))
        self.assertTrue(callable(hcpga.HCPGASolver))


if __name__ == "__main__":
    unittest.main()
