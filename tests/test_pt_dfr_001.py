import io
import shutil
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch
import logging
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
sys.path.insert(0, str(SRC_DIR))

import performance_tool


FIXTURE_DIR = Path(__file__).resolve().parent / "test_inputs" / "TEST-PT-DFR-001"
CONFIG_PATH = FIXTURE_DIR / "input" / "main.xml"


class TestPtDfr001(unittest.TestCase):

    def test_formation_configuration(self):

        output_dir = FIXTURE_DIR / "output"
        log_dir = FIXTURE_DIR / "logger"

        if output_dir.exists():
            shutil.rmtree(output_dir)

        if log_dir.exists():
            shutil.rmtree(log_dir)

        output_dir.mkdir()
        log_dir.mkdir()

        @patch("performance_tool.main.compute_all_metrics")
        def run_test(mock_compute):

            # Run the main performance-tool execution without console logs.
            with redirect_stdout(io.StringIO()):
                return_code = performance_tool.main.main([
                    "-i", str(CONFIG_PATH),
                    "-o", str(output_dir),
                    "-l", str(log_dir)
                ])

            # Verify that the main function completed successfully.
            self.assertEqual(
                return_code,
                0,
                "The performance tool main function did not complete successfully."
            )

            # Verify that the performance computation function
            # was called exactly once.
            mock_compute.assert_called_once()

            # Extract the Formation object passed to the
            # performance computation.
            args, kwargs = mock_compute.call_args
            test_formation = args[0]

            # Read the input XML and reconstruct the reference
            # formation.
            logging.shutdown()
            logging.Logger.manager.loggerDict.clear()

            logger = performance_tool.utils.setup_logger(log_dir)
            config, sim_iono, sim_err = performance_tool.utils.load_input_files(
                CONFIG_PATH,
                logger
            )
            real_formation = config["formation"]

            # Verify configuration flags.
            self.assertFalse(
                sim_iono,
                "simulate_iono flag should be False"
            )

            self.assertFalse(
                sim_err,
                "simulate_errors flag should be False"
            )

            # Verify formation geometry and configuration.
            self._assert_positions(
                real_formation,
                test_formation
            )

            # Verify instrument configuration.
            self._assert_instrument_parameters(
                real_formation,
                test_formation
            )

        run_test()

    def _assert_positions(self, real_formation, test_formation):

        # Verify along-track distance.
        self.assertEqual(
            real_formation.distances.along_track,
            test_formation.along_distance
        )

        # Verify across-track distance.
        self.assertEqual(
            real_formation.distances.across_track,
            test_formation.across_distance
        )

        # Verify reference sensor ID.
        self.assertEqual(
            np.mean([
                instr.id
                for instr in real_formation.instrument
            ]),
            test_formation.ref_sensor_id
        )

        # Verify first sensor position.
        self.assertTrue(
            np.array_equal(
                test_formation.instruments[0].sensor_at,
                np.array([-30, -20, 500000])
            )
        )

        # Verify second sensor position.
        self.assertTrue(
            np.array_equal(
                test_formation.instruments[1].sensor_at,
                np.array([0, 0, 500000])
            )
        )

        # Verify third sensor position.
        self.assertTrue(
            np.array_equal(
                test_formation.instruments[2].sensor_at,
                np.array([30, 20, 500000])
            )
        )

    def _assert_instrument_parameters(
        self,
        real_formation,
        test_formation
    ):

        # Verify the total number of sensors.
        self.assertEqual(
            len(real_formation.instrument),
            len(test_formation.instruments)
        )

        # Verify the total number of receivers.
        self.assertEqual(
            np.sum([
                instr.receiver
                for instr in real_formation.instrument
            ]),
            len(test_formation.rx)
        )

        # Verify the total number of transmitters.
        self.assertEqual(
            np.sum([
                instr.transmitter
                for instr in real_formation.instrument
            ]),
            len(test_formation.tx)
        )

        # Verify all instrument parameters.
        for i in range(len(real_formation.instrument)):

            real_params = real_formation.instrument[i].parameters
            test_params = test_formation.instruments[i].param

            for key, real_val in vars(real_params).items():

                test_val = getattr(test_params, key)

                if isinstance(real_val, float):

                    self.assertTrue(
                        abs(real_val - test_val) < 1e-9,
                        msg=(
                            f"Different float parameter for "
                            f"instrument [{i}]: {key}"
                        )
                    )

                else:

                    self.assertEqual(
                        real_val,
                        test_val,
                        msg=(
                            f"Different parameter for "
                            f"instrument [{i}]: {key}"
                        )
                    )


if __name__ == "__main__":
    unittest.main(verbosity=2)