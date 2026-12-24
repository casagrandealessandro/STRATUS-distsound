import os
import shutil
import subprocess
import sys
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
MAIN_SCRIPT = SRC_DIR / "performance_tool" / "main.py"
FIXTURE_DIR = Path(__file__).resolve().parent / "test_inputs" / "TEST-PT-NES-001"
INPUT_DIR = FIXTURE_DIR / "input"


class TestPtNes001(unittest.TestCase):
	def test_input_combinations_run_successfully(self):
		self._assert_noise_error_definition()

		cases = {
			"main_errors.xml": (False, True),
			"main_iono.xml": (True, False),
			"main_both.xml": (True, True),
		}

		for config_name, (simulate_iono, simulate_errors) in cases.items():
			with self.subTest(config_name=config_name):
				self._run_case(
					config_name,
					simulate_iono,
					simulate_errors,
				)

	def _assert_noise_error_definition(self):
		noise_path = INPUT_DIR / "DRSNoise.xml"
		self.assertTrue(noise_path.is_file(), f"Missing noise XML: {noise_path}")

		root = ET.parse(noise_path).getroot()
		instrument = root.find("./error_sources/instrument")
		self.assertIsNotNone(instrument, "Missing instrument error source")

		position_error = instrument.find("sensor_position_error")
		self.assertIsNotNone(position_error, "Missing sensor position error")
		self.assertNotEqual(float(position_error.findtext("across_track_error")), 0)
		self.assertNotEqual(float(position_error.findtext("along_track_error")), 0)

		receiver_status = instrument.findtext("sensor_status_flag/receiver")
		self.assertEqual(receiver_status, "False")

	def _run_case(self, config_name, simulate_iono, simulate_errors):
		config_path = INPUT_DIR / config_name
		output_dir = FIXTURE_DIR / "output" / Path(config_name).stem
		log_dir = FIXTURE_DIR / "logger" / Path(config_name).stem
		if output_dir.exists():
			shutil.rmtree(output_dir)
		if log_dir.exists():
			shutil.rmtree(log_dir)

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
				f"Performance tool failed for {config_name}.\n"
				f"stdout:\n{result.stdout}\n"
				f"stderr:\n{result.stderr}"
			),
		)

		errors_dir = output_dir / "errors"
		self.assertTrue(errors_dir.is_dir(), f"Missing errors directory for {config_name}")
		self.assertTrue(
			any(path.is_file() for path in errors_dir.rglob("*")),
			f"Errors directory is empty for {config_name}",
		)

		if simulate_errors:
			log_text = (log_dir / "DRS-PT.log").read_text(encoding="utf-8")
			self.assertIn("Instrument 1 position updated", log_text)
			self.assertIn("Formation check after error injection: tx=2, rx=2, instruments=3", log_text)


if __name__ == "__main__":
	unittest.main()
