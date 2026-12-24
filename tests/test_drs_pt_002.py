import os
import subprocess
import sys
import unittest
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
MAIN_SCRIPT = SRC_DIR / "performance_tool" / "main.py"
FIXTURE_DIR = Path(__file__).resolve().parent / "test_inputs" / "TEST-DRS-PT-002"


class TestDrsPt002(unittest.TestCase):
	def test_all_configurations_run_successfully(self):
		for case_name in ("baseline", "scenario_a", "scenario_b", "scenario_c", "scenario_d"):
			with self.subTest(case_name=case_name):
				self._run_case(case_name)

	def _run_case(self, case_name):
		case_dir = FIXTURE_DIR / case_name
		config_path = case_dir / "input" / "main.xml"
		output_dir = case_dir / "output"
		log_dir = case_dir / "logger"

		self.assertTrue(config_path.is_file(), f"Missing test configuration: {config_path}")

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
			msg=(f"Performance tool failed for {case_name}.\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"),
		)


if __name__ == "__main__":
	unittest.main()
