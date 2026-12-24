import os
import csv
import subprocess
import sys
import unittest
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
MAIN_SCRIPT = SRC_DIR / "performance_tool" / "main.py"
FIXTURE_DIR = Path(__file__).resolve().parent / "test_inputs" / "TEST-PT-SUR-001"


class TestPtSur001(unittest.TestCase):

    def test_run_flat(self):
        self._run_case("run_flat")

    def test_run_rough(self):
        self._run_case("run_rough")

    def _run_case(self, case_name):
        case_dir = FIXTURE_DIR / case_name
        config_path = case_dir / "input" / "main.xml"
        output_dir = case_dir / "output"
        log_dir = case_dir / "logger"

        env = os.environ.copy()
        env["PYTHONPATH"] = str(SRC_DIR) + os.pathsep + env.get("PYTHONPATH", "")

        result = subprocess.run(
            [
                sys.executable,
                str(MAIN_SCRIPT),
                "-i",
                str(config_path),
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

        self.assertEqual(
            result.returncode,
            0,
            msg=(
                f"Performance tool failed for {case_name}.\n"
                f"stdout:\n{result.stdout}\n"
                f"stderr:\n{result.stderr}"
            ),
        )

        scenario_csv = output_dir / "nominal" / "scenario_metrics.csv"
        self.assertTrue(
            scenario_csv.is_file(),
            f"Missing scenario metrics file: {scenario_csv}",
        )

        expected_columns = {
            "received_power [dB]",
            "attenuation [dB]",
            "coh_loss [dB]",
            "dielectric_permittivity",
            "loss_tangent",
        }

        with scenario_csv.open(newline="", encoding="utf-8") as csv_file:
            reader = csv.DictReader(csv_file)
            self.assertTrue(
                expected_columns.issubset(reader.fieldnames or []),
                f"Missing scenario metrics columns in {scenario_csv}",
            )

            rows = list(reader)

        self.assertGreater(len(rows), 0, "Scenario metrics CSV is empty")
        for row in rows:
            for column in expected_columns:
                self.assertNotEqual(
                    row[column],
                    "",
                    f"Missing value for {column} in {scenario_csv}",
                )


if __name__ == "__main__":
    unittest.main()