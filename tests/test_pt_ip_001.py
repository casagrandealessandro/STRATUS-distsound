import os
import subprocess
import sys
import unittest
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
MAIN_SCRIPT = SRC_DIR / "performance_tool" / "main.py"
FIXTURE_DIR = Path(__file__).resolve().parent / "test_inputs" / "TEST-PT-IP-001"


class TestPtIp001(unittest.TestCase):
    def test_run1(self):
        self._run_case("run1")

    def test_run2(self):
        self._run_case("run2")

    def test_run3(self):
        self._run_case("run3")

    def test_run4(self):
        self._run_case("run4")

    def test_run5(self):
        self._run_case("run5")

    def test_run6(self):
        self._run_case("run6")

    def test_run7(self):
        self._run_case("run7")

    def test_run8(self):
        self._run_case("run8")

    def _run_case(self, case_name):
        case_dir = FIXTURE_DIR / case_name
        # print(case_dir)
        config_path = case_dir / "main.xml"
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
