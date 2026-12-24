# DRS Performance Tool

The DRS Performance Tool evaluates the performance of a distributed radar
system formation. It reads XML configuration files, builds the formation and
observation scenario, computes performance metrics, and writes results to CSV
files and plots.

The project can be run locally with Python or inside Docker. Docker is useful
when a reproducible environment is required.

## Project Layout

```text
src/performance_tool/    Application source code
tests/                   Python test files
tests/test_inputs/       Test XML files, antenna patterns, logs, and outputs
templates/               Example XML configuration templates
Dockerfile               Docker image definition
run_tests.py             Test-suite entry point
```

## Docker Setup

Build the image from the repository root:

```bash
docker build -t drs-performance-tool:latest .
```

The image contains the application, its Python dependencies, and the Python
test files. Test inputs must be mounted in `tests/test_inputs` and input/output/logger folders in
`data`.

The default Docker command runs the performance tool with:

```text
/app/data/input/main.xml
/app/data/output
/app/data/logger
```

### Run the Application with Docker

Windows Command Prompt:

```bat
docker run --rm --name drs-performance-tool ^
  -v "%cd%\data:/app/data" ^
  drs-performance-tool:latest
```

Windows PowerShell:

```powershell
docker run --rm --name drs-performance-tool `
  -v "${PWD}\data:/app/data" `
  drs-performance-tool:latest
```

Linux:

```bash
docker run --rm --name drs-performance-tool \
  -v "$(pwd)/data:/app/data" \
  drs-performance-tool:latest
```

The volume mount makes generated CSV files, plots, and log files available in
the local `data` directory.

## Local Installation

The project requires Python 3.13 or later. From the repository root, install
the package and its dependencies with either `uv` or a Python virtual
environment.

### Using uv

```bash
python -m pip install --upgrade pip
python -m pip install uv
uv sync
```

### Using a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e .
```

Linux or macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e .
```

## Running the Performance Tool

Run the application from the repository root:

```bash
python -m performance_tool.main \
  -i data/input/main.xml \
  -o data/output \
  -l data/logger
```

The command-line options are:

| Option | Description |
| --- | --- |
| `-i`, `--input` | Main XML file referencing the formation, scenario, ionosphere, and noise files. |
| `-o`, `--output` | Directory for generated metrics and plots. |
| `-l`, `--log` | Directory for the execution log. |

If no options are provided, the application uses the default paths under
`data/`.

The application creates separate output directories for the nominal case and,
when enabled by the configuration, the error case:

```text
data/output/
  nominal/
  errors/
data/logger/DRS-PT.log
```

## Configuration Files

The main XML file contains references to the other configuration files:

- `DRSFormation.xml`: instruments, transmitter and receiver status, antenna
  patterns, polarization, and formation geometry.
- `DRSScenario.xml`: orbit, target layers, material properties, and surface
  characteristics.
- `DRSIonosphere.xml`: ionospheric model and related simulation parameters.
- `DRSNoise.xml`: noise settings and optional formation error sources.

Use the files in `templates/` as a starting point for a new configuration. The
paths in the XML files are resolved from the repository root when the tool is
run locally or from `/app` when it is run in Docker.

## Performance Modules

The main execution is coordinated by `performance_tool.main`. The principal
modules are:

- **Formation and instrument model** (`distributed_sounder.py`): loads the
  instruments, validates their IDs and status, builds transmitter and receiver
  lists, and computes formation geometry.
- **Scenario** (`scenario.py`): loads the orbit and target layers used by the
  calculations.
- **Ionospheric analysis** (`ionospheric/`): evaluates ionospheric effects
  using the configured model and applies frequency-dependent errors or
  corrections when enabled.
- **Noise and received metrics** (`noise_evaluation/`): computes noise power,
  received power, SNR, and penetration-related quantities.
- **Formation error estimation** (`accuracy_estimation/`): applies configured
  position, antenna, and sensor-status errors for the error case.
- **Transmitted signal** (`transmitted_signal/`): evaluates transmitted signal
  contributions and formation power-flux-density results.
- **Resolution** (`resolution/`): computes range, along-track, and across-track
  resolution metrics.
- **Processing gain** (`processing_gain/`): computes range and azimuth gains
  for focused and unfocused processing.
- **Clutter** (`clutter/`): evaluates clutter power for the configured target
  and processing modes.
- **IRF analysis** (`irf_analysis/`): evaluates and plots focused and
  unfocused impulse-response functions for each instrument.
- **Utilities** (`utils.py`): loads XML configurations, configures logging,
  and provides shared helper functions.

Results are exported as CSV files in the selected output directory. IRF plots
are stored under an instrument-specific directory, with separate `foc` and
`unfocus` subdirectories.

## Running the Tests

The test code is stored in `tests/`. The corresponding XML files, antenna
patterns, logs, and generated outputs are required in `tests/test_inputs/`.

The root-level `run_tests.py` script runs the standard test suite:

```bash
python run_tests.py
```

To run the same suite in Docker, mount only the test fixtures. The Python test
files are already included in the image:

Windows Command Prompt:

```bat
docker run --rm --name drs-performance-tests ^
  -v "%cd%\tests\test_inputs:/app/tests/test_inputs" ^
  drs-performance-tool:latest ^
  python run_tests.py
```

Windows PowerShell:

```powershell
docker run --rm --name drs-performance-tests `
  -v "${PWD}\tests\test_inputs:/app/tests/test_inputs" `
  drs-performance-tool:latest `
  python run_tests.py
```

Linux:

```bash
docker run --rm --name drs-performance-tests \
  -v "$(pwd)/tests/test_inputs:/app/tests/test_inputs" \
  drs-performance-tool:latest \
  python run_tests.py
```

The test mount is writable because the tests recreate their `logger` and
`output` directories. Results remain available locally under the relevant
directory in `tests/test_inputs/` after the container exits.
