from performance_tool.db import DBAttrs, DBNamespace

import numpy as np
from scipy.constants import speed_of_light as c
import pandas as pd
import pdb
from enum import Enum
from typing import Literal


class PolSystem(str, Enum):
    LINEAR = "linear"
    CIRCULAR = "circular"


# Valid combinations dictionary acts as a single source of truth
# VALID_CONFIGS = {
#     PolSystem.LINEAR: {
#         "tx": ["H", "V"],
#         "rx_combinations": [
#             ["H"],  # Single-pol (HH)
#             ["V"],  # Single-pol (VV)
#             ["H", "V"],  # Dual-pol (HH/HV or VV/VH)
#             ["H", "V"],  # Quad-pol implied by full matrix
#         ],
#     },
#     PolSystem.CIRCULAR: {"tx": ["L", "R"], "rx_combinations": [["L"], ["R"], ["L", "R"]]},
# }
VALID_CONFIGS = {
    PolSystem.LINEAR: {
        "tx": [
            ["H"],
            ["V"],
            ["H", "V"],
        ],
        "rx": [
            ["H"],
            ["V"],
            ["H", "V"],
        ],
    },
    PolSystem.CIRCULAR: {
        "tx": [
            ["L"],
            ["R"],
            ["L", "R"],
        ],
        "rx": [
            ["L"],
            ["R"],
            ["L", "R"],
        ],
    },
}


def validate_polarization(system: PolSystem, tx: list[str], rx: list[str]) -> bool:
    # Look up the allowed lists based on the system enum
    if system not in VALID_CONFIGS:
        return False

    if isinstance(tx, str):
        tx = [tx]

    if isinstance(rx, str):
        rx = [rx]

    allowed_tx = VALID_CONFIGS[system]["tx"]
    allowed_rx = VALID_CONFIGS[system]["rx"]

    return tx in allowed_tx and rx in allowed_rx


class Formation(DBAttrs):
    def __init__(self, config, logger):
        self.logger = logger
        self.along_distance = config.distances.along_track
        self.across_distance = config.distances.across_track
        self.total_sensors = len(config.instrument)
        self.ref_sensor_id = np.mean([instr.id for instr in config.instrument])

        self.performance = DBNamespace()  # where save formation performance metrics
        self.resolutions = DBNamespace()

        self.tx = []
        self.rx = []
        self.instruments = []

        self.logger.info("Initialize formation with %d sensors", self.total_sensors)
        for instr in config.instrument:
            instrument = Instrument(instr, logger)

            self.set_polarization(instrument, config)

            if instr.transmitter:
                self.tx.append(instrument)

            if instr.receiver:
                self.rx.append(instrument)

            self.instruments.append(instrument)

        if not self.tx:
            self.logger.error("Formation must contain at least one transmitter.")
            raise ValueError("Formation must contain at least one transmitter.")
        if not self.rx:
            self.logger.error("Formation must contain at least one receiver.")
            raise ValueError("Formation must contain at least one receiver.")

        # Re-order instruments and tx and rx lists based on ID
        self.sort_and_validate_instruments()

        # Define relative position of each sensor.
        for instrument in self.instruments:
            self.compute_relative_positions(instrument, Instrument(config.instrument[int(self.ref_sensor_id)], logger))

        # Compute antenna losses weighted for the formation.
        self.compute_antenna_losses()

    def sort_and_validate_instruments(self):
        """Sort instruments by ID and validate formation configuration."""

        # Sort all instruments by sensor ID
        self.instruments.sort(key=lambda instrument: instrument.id)

        sensor_ids = [instrument.id for instrument in self.instruments]
        expected_ids = list(range(self.total_sensors))

        # Check that IDs are consecutive and start from 0
        if sensor_ids != expected_ids:
            self.logger.error(
                "Instrument IDs must be consecutive and start at 0; received %s",
                sensor_ids,
            )
            raise ValueError("Wrong instrument IDs in the Formation file")

        # Rebuild TX and RX lists preserving the instrument ID ordering
        self.tx = [instrument for instrument in self.instruments if instrument.tx]
        self.rx = [instrument for instrument in self.instruments if instrument.rx]

        # Check sensor spacing for multi-sensor formations
        if self.total_sensors > 1:
            if self.along_distance == 0:
                self.logger.error("Along track distance cannot be 0")
                raise ValueError("Wrong along track distance between sensors")

            if self.across_distance == 0:
                self.logger.error("Across track distance cannot be 0")
                raise ValueError("Wrong across track distance between sensors")

    def compute_antenna_losses(self):
        """Compute the effective antenna loss for TX and RX arrays."""
        self.antenna_loss_tx = 0.0
        self.antenna_loss_rx = 0.0

        tx_loss_linear = []
        for inst in self.tx:
            loss_db = inst.param.antenna_losses
            loss_lin = 10 ** (loss_db / 10)
            tx_loss_linear.append(loss_lin)
        self.antenna_loss_tx = np.sum(tx_loss_linear) / len(tx_loss_linear)

        rx_loss_linear = []
        for inst in self.rx:
            loss_db = inst.param.antenna_losses
            loss_lin = 10 ** (loss_db / 10)
            rx_loss_linear.append(loss_lin)
        self.antenna_loss_rx = np.sum(rx_loss_linear) / len(rx_loss_linear)

    def set_polarization(self, instrument, config):

        if not validate_polarization(
            PolSystem(config.polarization.type),
            config.polarization.mode_tx.split(","),
            config.polarization.mode_rx.split(","),
        ):
            raise ValueError(
                f"Invalid polarization configuration: type='{config.polarization.type}', mode_tx='{config.polarization.mode_tx}', mode_rx='{config.polarization.mode_rx}'."
            )

        instrument.pol = [None] * 3
        instrument.pol[0] = config.polarization.type
        instrument.pol[1] = config.polarization.mode_tx
        instrument.pol[2] = config.polarization.mode_rx

    def compute_relative_positions(self, instrument, instrument_ref):
        """Compute the relative position and bistatic angle of each instrument."""
        instrument.isRef = True if (instrument.id == self.ref_sensor_id) else False
        delta_id = instrument.id - self.ref_sensor_id

        instrument.sensor_at = np.array(
            [
                delta_id * self.across_distance,
                delta_id * self.along_distance,
                instrument.param.altitude,
            ]
        )

        self.compute_bistatic_angle(instrument, instrument_ref)

    def compute_bistatic_angle(self, instrument, instrument_ref):
        """Update the bistatic angle from the current sensor positions."""
        if instrument.isRef:
            instrument.bistatic_angle = 0.0
            return

        target_at = np.array([0, 0, 0])
        reference_vector = target_at - np.array([0, 0, instrument_ref.param.altitude])
        reference_vector /= np.linalg.norm(reference_vector)

        sensor_vector = target_at - instrument.sensor_at
        sensor_vector /= np.linalg.norm(sensor_vector)
        instrument.bistatic_angle = np.arccos(np.dot(reference_vector, sensor_vector))

    def array_geometry(self, scenario, flag):
        """
        Computes the spatial coordinates (along-track and across-track) for the
        transmitting (TX) or receiving (RX) sensor array elements.

        Parameters
        ----------
        scenario : object
            Configuration or scenario parameters object containing simulation settings.
        flag : str
            String indicating the sensor array mode. Must be either:
            - 'tx' : Computes geometry for transmitting sensors.
            - 'rx' : Computes geometry for receiving sensors.

        Returns
        -------
        x_elements : numpy.ndarray
            Along-track coordinates (in meters) of the active TX/RX sensor elements,
            centered around the origin (0,0).
        y_elements : numpy.ndarray
            Across-track coordinates (in meters) of the active TX/RX sensor elements,
            centered around the origin (0,0).

        Raises
        ------
        ValueError
            If `flag` is not 'tx' or 'rx'.
        """
        if flag == "tx":
            instruments = self.tx
            wavelength = self.tx[0].param.wavelength
        elif flag == "rx":
            instruments = self.rx
            wavelength = self.rx[0].param.wavelength
        else:
            self.logger.error("Array geometry must be computed for tx or rx.")
            raise ValueError('The flag for choosing the formation shall be either "rx" or "tx"')

        x_elements = np.array(
            [
                inst.sensor_at[1]  # Along-track
                for inst in instruments
            ]
        )

        y_elements = np.array(
            [
                inst.sensor_at[0]  # Across-track
                for inst in instruments
            ]
        )

        # The weights must refer to the elements that belong to this array.
        # In particular, TX and RX arrays can contain a different number of
        # instruments.
        amplitudes = np.array([np.sqrt(instrument.param.transmitted_power) for instrument in instruments])

        # Pack the output into the requested geometry data structure
        geometry = {
            "type": flag,
            "n_elements": len(x_elements),
            "altitude": scenario.orbit.altitude,
            "x_elements": x_elements,
            "y_elements": y_elements,
            "Amplitudes": amplitudes,
            "wavelength": wavelength,
        }

        return geometry

    def array_factor_ground_projected(self, scenario, array_geometry):
        """Evaluate the ground-projected array factor over a 2D grid."""
        altitude = scenario.orbit.altitude
        n_elements = array_geometry["n_elements"]
        wavelength = array_geometry["wavelength"]

        eps_r = scenario.target[0].dielectric_permittivity
        max_depth = getattr(scenario, "max_depth", scenario.target[-1].depth + scenario.target[-1].thickness)
        penetration_depth = np.sqrt(eps_r) * max_depth
        max_clutter_angle = np.acos(altitude / (altitude + penetration_depth))
        act_domain = (altitude + penetration_depth) * np.sin(max_clutter_angle)

        x_elements = array_geometry["x_elements"]
        y_elements = array_geometry["y_elements"]
        beta = np.zeros(n_elements)

        grid_limit_m = act_domain
        grid_points = 501
        along_track_vec = np.linspace(-grid_limit_m, grid_limit_m, grid_points)
        cross_track_vec = np.linspace(-grid_limit_m, grid_limit_m, grid_points)

        X_g, Y_g = np.meshgrid(along_track_vec, cross_track_vec, indexing="ij")
        distance_3d = np.sqrt(X_g**2 + Y_g**2 + altitude**2)

        k = 2 * np.pi / wavelength
        af_complex = np.zeros(X_g.shape, dtype=complex)

        amplitudes = array_geometry["Amplitudes"]
        if len(amplitudes) != n_elements:
            raise ValueError("The number of amplitudes must match n_elements.")
        if np.sum(amplitudes) <= 0:
            raise ValueError("The array must contain at least one active element.")

        instruments = self.tx if array_geometry["type"] == "tx" else self.rx
        if len(instruments) != n_elements:
            raise ValueError("The array geometry does not match its instrument list.")

        for n in range(n_elements):
            element_distance = np.sqrt(
                (X_g - x_elements[n]) ** 2
                + (Y_g - y_elements[n]) ** 2
                + altitude**2
            )
            theta_deg = np.degrees(np.arccos(altitude / element_distance))

            antenna_pattern_df = instruments[n].param.antenna_pattern_df
            lhc_phi_zero_db = antenna_pattern_df.iloc[:, 0]
            lhc_phi_zero_db = lhc_phi_zero_db.sort_index()
            gain_db = np.interp(
                theta_deg,
                lhc_phi_zero_db.index.to_numpy(dtype=float),
                lhc_phi_zero_db.to_numpy(dtype=float),
            )
            field_gain = np.sqrt(10 ** (gain_db / 10.0))
            phase = k * (distance_3d - element_distance) + beta[n]
            af_complex += amplitudes[n] * field_gain * np.exp(1j * phase)

        af_complex = af_complex / np.sum(amplitudes)

        AF_ground = np.abs(af_complex)

        return AF_ground, along_track_vec, cross_track_vec

    def array_gain_tgt_coord(self, af_ground, array_geometry):
        """Convert the ground-projected field amplitude to array gain at a target point."""
        n_elements = array_geometry["n_elements"]
        gain = np.square(af_ground) * n_elements  # AF_ground>1 because inside there is already the single element gain

        return gain

    def tgt_backscattered_power_sphe(self, x_tgt, y_tgt, z_tgt, AF_ground_tx, AF_ground_rx):
        """Return the bistatic backscattered power term for a target point."""
        # Without loss and RC.
        total_transmitted_power = np.sum([inst.param.transmitted_power for inst in self.tx])
        if total_transmitted_power <= 0:
            raise ValueError("At least one transmitting instrument is required.")

        gain_tx = self.array_gain_tgt_coord(AF_ground_tx, self.array_geom_tx)
        gain_rx = self.array_gain_tgt_coord(AF_ground_rx, self.array_geom_rx)

        wavelength = self.array_geom_rx["wavelength"]
        target_range = np.sqrt(x_tgt**2 + y_tgt**2 + z_tgt**2)
        if np.any(np.asarray(target_range) <= 0):
            raise ValueError("Target range must be strictly positive.")

        # Bistatic radar equation without target RCS and system losses.  The
        # caller applies the target RCS (or surface RCS) and the losses.
        power = total_transmitted_power * gain_tx * gain_rx * wavelength**2 / ((4 * np.pi) ** 3 * target_range**4)

        return power


class Instrument(DBAttrs):
    def __init__(self, instr, logger):
        self.logger = logger
        self.id = instr.id
        self.param = instr.parameters
        self.param.wavelength = c / self.param.central_frequency
        self.param.antenna_pattern_df = self.antenna_pattern()
        self.tx = instr.transmitter
        self.rx = instr.receiver
        self.relative_along_track = None
        self.relative_across_track = None
        self.performance = DBNamespace()  # where save instrument performance metrics
        self.resolutions = DBNamespace()

    def antenna_pattern(self):
        """Load the antenna pattern from file."""

        if self.param.antenna_pattern == 'ISOTROPIC':
            theta = np.arange(-180,181,step=1)
            antenna_pattern_df = pd.DataFrame({
                'Theta[deg]':theta,
                'Gain[dBi]': np.zeros_like(theta)
            })
        else:
            antenna_pattern_df = pd.read_csv(
                self.param.antenna_pattern, sep="\t", skiprows=1, header=0, quotechar='"'
            ).dropna(axis=1, how="all")

        antenna_pattern_df = antenna_pattern_df.set_index(antenna_pattern_df.columns[0])
        return antenna_pattern_df
