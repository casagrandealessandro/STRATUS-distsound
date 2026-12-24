import os
import csv
import shutil
import subprocess
import sys
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"

FIXTURE_DIR = Path(__file__).resolve().parent / "test_inputs" / "TEST-DRS-PT-001"
CONFIG_PATH = FIXTURE_DIR / "input" / "main.xml"


class TestDrsPt001(unittest.TestCase):

    def test_system_level_acceptance(self):

        input_files = self._validate_configuration_inputs()

        output_dir = FIXTURE_DIR / "output"
        log_dir = FIXTURE_DIR / "logger"

        if output_dir.exists():
            shutil.rmtree(output_dir)

        if log_dir.exists():
            shutil.rmtree(log_dir)

        output_dir.mkdir()
        log_dir.mkdir()

        env = os.environ.copy()
        env["PYTHONPATH"] = str(SRC_DIR) + os.pathsep + env.get("PYTHONPATH", "")

        MAIN_SCRIPT = ROOT_DIR / "src" / "performance_tool" / "main.py"

        result = subprocess.run(
            [
                sys.executable,
                str(MAIN_SCRIPT),
                "-i",
                str(CONFIG_PATH),
                "-o",
                str(output_dir),
                "-l",
                str(log_dir),
            ],
            cwd=ROOT_DIR,
            env=env,
            capture_output=True,
            text=True,
        )

        # Check execution
        self.assertEqual(
            result.returncode,
            0,
            msg=(
                "DRS-PT failed.\n\n"
                f"stdout:\n{result.stdout}\n\n"
                f"stderr:\n{result.stderr}"
            ),
        )

        # Check logger
        self._assert_log_file_exists_and_not_empty(
            log_dir / "DRS-PT.log"
        )

        # Check outputs
        self._assert_outputs(
            output_dir,
            input_files,
        )

    # Instrument frequency/bandwidth test
    def test_instrument_frequency_bandwidth(self):

        root = ET.parse(CONFIG_PATH).getroot()

        config_files = root.find("config_files")
        self.assertIsNotNone(
            config_files,
            "config_files element not found in config",
        )

        formation_element = config_files.find("formation")
        self.assertIsNotNone(
            formation_element,
            "formation element not found in config_files",
        )

        formation_path = (
            ROOT_DIR
            / formation_element.text.strip()
        )

        self.assertTrue(
            formation_path.is_file(),
            f"Missing formation XML: {formation_path}",
        )

        formation = ET.parse(
            formation_path
        ).getroot()

        instruments = formation.findall("instrument")

        self.assertGreaterEqual(
            len(instruments),
            1,
        )

        for inst in instruments:

            params = inst.find("parameters")

            cf = float(
                params.findtext("central_frequency")
            )

            bw = float(
                params.findtext("bandwidth")
            )

            self.assertEqual(
                cf,
                45e6,
            )

            self.assertEqual(
                bw,
                10e6,
            )

            self.assertEqual(
                cf - bw / 2,
                40e6,
            )

            self.assertEqual(
                cf + bw / 2,
                50e6,
            )

    # Configuration validation
    def _validate_configuration_inputs(self):

        root = ET.parse(CONFIG_PATH).getroot()

        self.assertEqual(
            root.tag,
            "config",
        )

        # Verify simulation flags
        simulate_iono = root.findtext("simulate_iono")
        simulate_errors = root.findtext("simulate_errors")
        
        self.assertIsNotNone(
            simulate_iono,
            "simulate_iono flag not found in config",
        )
        
        self.assertIsNotNone(
            simulate_errors,
            "simulate_errors flag not found in config",
        )
        
        self.assertTrue(
            simulate_iono.lower() == "true",
            "simulate_iono should be true",
        )
        
        self.assertTrue(
            simulate_errors.lower() == "true",
            "simulate_errors should be true",
        )

        input_files = {}

        config_files = root.find("config_files")
        self.assertIsNotNone(
            config_files,
            "config_files element not found in config",
        )

        for element in config_files:

            self.assertIn(
                element.tag,
                {
                    "formation",
                    "scenario",
                    "ionosphere",
                    "noise",
                },
            )

            path = (
                ROOT_DIR
                / element.text.strip()
            )

            self.assertTrue(
                path.is_file(),
                f"Missing {element.tag} XML: {path}",
            )

            # Validate XML
            parsed_input = ET.parse(path)
            input_root = parsed_input.getroot()

            if element.tag == "noise":
                position_error_values = [
                    float(input_root.findtext(
                        f".//{error_tag}",
                        default="0",
                    ))
                    for error_tag in (
                        "along_track_error",
                        "across_track_error",
                    )
                ]

                self.assertTrue(
                    any(value != 0 for value in position_error_values),
                    "DRSNoise.xml must define at least one non-zero position error.",
                )

            input_files[element.tag] = path

        return input_files

    # Log validation
    def _assert_log_file_exists_and_not_empty(
        self,
        log_path,
    ):

        self.assertTrue(
            log_path.is_file(),
            f"Missing log file: {log_path}",
        )

        text = log_path.read_text(
            encoding="utf-8"
        )

        self.assertGreater(
            len(text.strip()),
            0,
            "Log file is empty",
        )

    # Output validation
    def _assert_outputs(self,output_dir,input_files):

        # Scenario
        scenario_xml = ET.parse(
            input_files["scenario"]
        ).getroot()

        layers = (
            scenario_xml
            .find("target")
            .findall("layer")
        )

        n_layers = len(layers)

        # Formation
        formation_xml = ET.parse(
            input_files["formation"]
        ).getroot()

        sensors = formation_xml.findall(
            "instrument"
        )

        n_sensors = len(sensors)

        n_transmitters = sum(
            instrument.findtext(
                "transmitter"
            ).strip().lower() == "true"
            for instrument in sensors
        )

        noise_xml = ET.parse(
            input_files["noise"]
        ).getroot()

        disabled_sensor_ids = {
            int(instrument.findtext("id"))
            for instrument in noise_xml.findall(
                "./error_sources/instrument"
            )
            if instrument.findtext(
                "sensor_status_flag/receiver",
                default="True",
            ).strip().lower() == "false"
            and instrument.findtext(
                "sensor_status_flag/transmitter",
                default="True",
            ).strip().lower() == "false"
        }

        # Check nominal and errors cases
        for case in (
            "nominal",
            "errors",
        ):

            expected_sensors = n_sensors
            expected_transmitters = n_transmitters

            if case == "errors":
                expected_sensors -= len(disabled_sensor_ids)
                expected_transmitters -= sum(
                    instrument.findtext(
                        "id"
                    ) in {
                        str(sensor_id)
                        for sensor_id in disabled_sensor_ids
                    }
                    and instrument.findtext(
                        "transmitter"
                    ).strip().lower() == "true"
                    for instrument in sensors
                )

            case_dir = output_dir / case

            self.assertTrue(
                case_dir.is_dir(),
                f"Missing output case: {case_dir}",
            )

            # Scenario metrics
            scenario_csv = (
                case_dir / "scenario_metrics.csv"
            )

            self.assertTrue(
                scenario_csv.is_file(),
                f"Missing file: {scenario_csv}",
            )

            expected_cols = {
                "index",
                "name",
                "dielectric_permittivity",
                "loss_tangent",
                "thickness [m]",
                "depth [m]",
                "rms_height [m]",
                "rms_slope",
                "coh_loss [dB]",
                "reflectivity [dB]",
                "attenuation [dB]",
                "received_power [dB]",
                "received_power_range_compressed [dB]",
                "received_power_focused [dB]",
                "received_power_unfocused [dB]",
                "foc_snr_corr [dB]",
                "foc_snr_uncorr [dB]",
                "unfoc_snr_corr [dB]",
                "unfoc_snr_uncorr [dB]",
                "foc_corr_max_depth [m]",
                "foc_uncorr_max_depth [m]",
                "unfoc_corr_max_depth [m]",
                "unfoc_uncorr_max_depth [m]",
                "range_gain [dB]",
                "foc_azimuth_gain [dB]",
                "unfoc_azimuth_gain [dB]",
                "noise_power_correlated [dB]",
                "noise_power_uncorrelated [dB]",
            }

            with scenario_csv.open(
                newline="",
                encoding="utf-8",
            ) as f:

                reader = csv.DictReader(f)

                self.assertTrue(
                    expected_cols.issubset(
                        reader.fieldnames
                    )
                )

                rows = list(reader)

                self.assertEqual(
                    len(rows),
                    n_layers,
                )

            # Clutter metrics
            clutter_csv = case_dir / "clutter_metrics.csv"

            self.assertTrue(
                clutter_csv.is_file(),
                f"Missing file: {clutter_csv}",
            )

            expected_clutter_cols = {
                "geometry",
                "mode",
                "layer_index",
                "look_angle [deg]",
                "clutter_power [dB]",
                "surface_power [dB]",
                "scr [dB]",
            }

            with clutter_csv.open(
                newline="",
                encoding="utf-8",
            ) as f:

                reader = csv.DictReader(f)

                self.assertTrue(
                    expected_clutter_cols.issubset(
                        reader.fieldnames
                    )
                )

                clutter_rows = list(reader)

                self.assertEqual(
                    len(clutter_rows),
                    4 * n_layers,
                )
                self.assertEqual(
                    {row["mode"] for row in clutter_rows},
                    {"focused", "unfocused"},
                )
                self.assertEqual(
                    {row["geometry"] for row in clutter_rows},
                    {"flat", "spherical"},
                )

            # Resolutions
            res_csv = (
                case_dir / "resolutions.csv"
            )

            self.assertTrue(
                res_csv.is_file(),
                f"Missing file: {res_csv}",
            )

            expected_res_cols = {
                "Sensor",
                "across_res_formation [m]",
                "across_res_pl [m]",
                "range_res_vacuum [m]",
                "range_res_windowed_vacuum [m]",
                "range_res_medium [m]",
                "range_res_windowed_medium [m]",
                "along_res_focused [m]",
                "along_res_unfocused [m]",
            }

            with res_csv.open(
                newline="",
                encoding="utf-8",
            ) as f:

                reader = csv.DictReader(f)

                self.assertTrue(
                    expected_res_cols.issubset(
                        reader.fieldnames
                    )
                )

                rows = list(reader)

                self.assertEqual(
                    len(rows),
                    expected_sensors,
                )

            # IRF plots
            irf_dir = case_dir / "irf"

            self.assertTrue(
                irf_dir.is_dir(),
                f"Missing IRF directory: {irf_dir}",
            )

            # Verify that the IRF directory is not empty
            irf_files = list(irf_dir.rglob("*"))
            self.assertGreater(
                len(irf_files),
                0,
                f"IRF directory is empty: {irf_dir}",
            )

            # Mean power flux density
            mpfd_csv = (
                case_dir
                / "mean_power_flux_density.csv"
            )

            self.assertTrue(
                mpfd_csv.is_file(),
                f"Missing file: {mpfd_csv}",
            )

            with mpfd_csv.open(
                newline="",
                encoding="utf-8",
            ) as f:

                reader = csv.DictReader(f)

                fieldnames = reader.fieldnames

                self.assertIn(
                    "Elevation angle [deg]",
                    fieldnames,
                )

                self.assertIn(
                    "Formation PFD Incoherent [dB]",
                    fieldnames,
                )

                self.assertIn(
                    "Formation PFD Coherent [dB]",
                    fieldnames,
                )

                self.assertEqual(
                    len(fieldnames),
                    3 + expected_transmitters,
                )

                rows = list(reader)

                self.assertGreater(
                    len(rows),
                    0,
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)