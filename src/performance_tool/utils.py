import shutil
import logging
from pathlib import Path
import time
import numpy as np
from performance_tool.db import DBNamespace
from typing import Any, Dict
from lxml import objectify
import logging.config

def clear_dir(folder):
    """Delete all contents of a directory while preserving the directory itself.
    This is used before running a new simulation to ensure that old output and
    log files do not pollute the fresh results directory.
    """
    if folder.exists() and folder.is_dir():
        for item in folder.iterdir():
            if item.is_file() or item.is_symlink():
                item.unlink()
            elif item.is_dir():
                shutil.rmtree(item)

def setup_logger(log_dir: Path):
    """Create and configure the project logger for a new run."""
    try:
        # Absolute paths
        log_dir = Path(log_dir).resolve()
        log_dir.mkdir(parents=True, exist_ok=True)

        project_root = Path(__file__).resolve().parents[2]
        logger_config = project_root / "conf" / "logger.conf"

        log_file = log_dir / "DRS-PT.log"

        exec_ID = str(int(time.time()))

        if not logger_config.is_file():
            raise FileNotFoundError(
                f"Logger configuration not found: {logger_config}"
            )

        logging.config.fileConfig(
            str(logger_config),
            defaults={
                "logfilename": str(log_file),
            },
            disable_existing_loggers=False,
        )

        logger = logging.LoggerAdapter(
            logging.getLogger("general"),
            {"exe_ID": exec_ID, "module_name": "DRS-PT-main"},
        )
        logging.Logger.manager.loggerDict["general"] = logger
        return logger
    except Exception as e:
        print(f"Failed to set up logger: {e}")
        raise RuntimeError

def parse_value(value: str) -> Any:
    """Convert an XML text value to the most appropriate native Python type."""
    value = value.strip()
    if value.lower() in {"true", "false"}:
        return value.lower() == "true"
    for conversion in (int, float):
        try:
            return conversion(value)
        except ValueError:
            continue
    return value

def load_input_files(xml_path, logger) -> Dict[str, Any]:
    """Load the main XML file and all referenced configuration files.

    The main file must contain a config_files section with the paths to the
    formation, scenario, ionosphere, and noise configuration files. The optional
    simulate_iono and simulate_errors elements are returned as separate
    boolean flags. Each loaded configuration is converted to a nested
    DBNamespace and stored by section name.
    """
    xml_path = Path(xml_path)
    if not xml_path.is_file():
        raise FileNotFoundError(f"Input configuration file not found: {xml_path}")

    try:
        root = objectify.parse(str(xml_path)).getroot()
    except Exception as exc:
        logger.error(f"Failed to parse main configuration file {xml_path}: {exc}")
        raise

    configs: Dict[str, Any] = {}
    simulate_iono = False
    simulate_err = False
    execute_monte_carlo = False

    for child in root.getchildren():
        tag = child.tag

        if tag == "config_files":
            for grandchild in child.getchildren():
                file_path = (grandchild.text or "").strip()
                module_name = grandchild.tag

                try:
                    sub_root = objectify.parse(file_path).getroot()
                    module_dict = xml_to_simple_dict(sub_root)
                    configs[module_name] = dict_to_ns(module_dict)
                    logger.info(f"Loaded config section: {module_name}")

                except Exception as exc:
                    logger.error(f"Failed to load {module_name} from {file_path}: {exc}")
                    raise

        elif tag == "simulate_iono":
            simulate_iono = child.text == 'true'
            configs["ionosphere"] = DBNamespace()
            configs["ionosphere"].simulate_iono = False

        elif tag == "simulate_errors":
            simulate_err = child.text == 'true'

        elif tag == "execute_monte_carlo":
            execute_monte_carlo = child.text == 'true'

    logger.info("Completed loading input configuration sections")
    return configs, simulate_iono, simulate_err, execute_monte_carlo

def dict_to_ns(obj):
    """Recursively convert nested dictionaries into DBNamespace objects (SimpleNamespace whose numeric fields expose .dB()).

    This makes configuration data easier to access with attribute notation.
    """
    if isinstance(obj, dict):
        return DBNamespace(**{k: dict_to_ns(v) for k, v in obj.items()})
    elif isinstance(obj, list):
        return [dict_to_ns(i) for i in obj]
    else:
        return obj

def xml_to_simple_dict(element) -> Any:
    """Convert an XML element tree into a nested dictionary structure.

    Each XML tag becomes a dictionary key, nested tags become nested dictionaries,
    and leaf values are converted to native Python types whenever possible.
    """
    result: Dict[str, Any] = {}

    for child in element.getchildren():
        child_data = xml_to_simple_dict(child)

        # If element has no children, it's a leaf node with text content
        if not child.getchildren() and child.text:
            value = parse_value(child.text.strip())
        else:
            value = child_data

        # Handle multiple elements with same tag name
        if child.tag in result:
            if not isinstance(result[child.tag], list):
                result[child.tag] = [result[child.tag]]
            result[child.tag].append(value)
        else:
            result[child.tag] = value

    for key, val in result.items():
        if key in {"instrument", "layer"} and not isinstance(val, list):
            result[key] = [val]

    return result