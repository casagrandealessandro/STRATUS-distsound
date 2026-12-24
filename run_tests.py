import sys
import unittest
from pathlib import Path


# Project root
ROOT_DIR = Path(__file__).resolve().parent

# Make sure the project root is on Python's import path
sys.path.insert(0, str(ROOT_DIR))


from tests.test_drs_pt_001 import TestDrsPt001
from tests.test_drs_pt_002 import TestDrsPt002
from tests.test_pt_ip_001 import TestPtIp001
from tests.test_pt_sur_001 import TestPtSur001
from tests.test_pt_dfr_001 import TestPtDfr001
from tests.test_pt_nes_001 import TestPtNes001


if __name__ == "__main__":

    suite = unittest.TestSuite()

    # ----------------------------------------------------------
    # DRS-PT-001 tests
    # ----------------------------------------------------------

    suite.addTest(
        TestDrsPt001("test_system_level_acceptance")
    )

    suite.addTest(
        TestDrsPt001("test_instrument_frequency_bandwidth")
    )

    # ----------------------------------------------------------
    # DRS-PT-002 tests
    # ----------------------------------------------------------

    suite.addTest(
        TestDrsPt002("test_all_configurations_run_successfully")
    )

    # ----------------------------------------------------------
    # PT-DFR-001 tests
    # ----------------------------------------------------------

    suite.addTest(
        TestPtDfr001("test_formation_configuration")
    )

    # ----------------------------------------------------------
    # PT-NES-001 tests
    # ----------------------------------------------------------

    suite.addTest(
        TestPtNes001("test_input_combinations_run_successfully")
    )


    # ----------------------------------------------------------
    # PT-IP-001 tests
    # ----------------------------------------------------------

    suite.addTest(
        TestPtIp001("test_run1")
    )

    suite.addTest(
        TestPtIp001("test_run2")
    )

    suite.addTest(
        TestPtIp001("test_run3")
    )

    suite.addTest(
        TestPtIp001("test_run4")
    )

    suite.addTest(
        TestPtIp001("test_run5")
    )

    suite.addTest(
        TestPtIp001("test_run6")
    )

    suite.addTest(
        TestPtIp001("test_run7")
    )

    suite.addTest(
        TestPtIp001("test_run8")
    )
    # ----------------------------------------------------------
    # PT-SUR-001 tests
    # ----------------------------------------------------------

    suite.addTest(
        TestPtSur001("test_run_flat")
    )

    suite.addTest(
        TestPtSur001("test_run_rough")
    )

    # ----------------------------------------------------------
    # Run tests
    # ----------------------------------------------------------

    runner = unittest.TextTestRunner(
        verbosity=2
    )

    result = runner.run(suite)

    # Return a non-zero exit code if any test failed
    sys.exit(0 if result.wasSuccessful() else 1)