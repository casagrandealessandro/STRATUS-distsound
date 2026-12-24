import argparse
import sys
from pathlib import Path
from typing import List
import numpy as np

import pandas as pd
import performance_tool as pt
from scipy.interpolate import interp1d
from scipy.constants import speed_of_light as c0
import pdb

Zeta = 40.31

class FreqDepententEffects:
    def __init__(self, f_vec, **kwargs) -> None:
        self.f_vec = f_vec
        for key, value in kwargs.items():
            setattr(self, key, value)

    def interpolate(self, fr_out, param_name: str, method="spline", fill_value=0.0):
        if not hasattr(self, param_name):
            raise AttributeError(f"Parameter '{param_name}' not found.")

        param_values = getattr(self, param_name)

        if method == "spline":
            # Cubic spline filling out-of-bounds with fill_value (0.0)
            f = interp1d(
                np.fft.fftshift(self.f_vec),
                np.fft.fftshift(param_values),
                kind="cubic",
                bounds_error=False,
                fill_value=fill_value,
            )
            return np.fft.ifftshift(f(np.fft.fftshift(fr_out)))

        elif method == "linear":
            # Linear interpolation filling out-of-bounds with fill_value (0.0)
            return np.fft.ifftshift(
                np.interp(
                    np.fft.fftshift(fr_out),
                    np.fft.fftshift(self.f_vec),
                    np.fft.fftshift(param_values),
                    left=fill_value,
                    right=fill_value,
                )
            )

class PerfomanceTool:

    def __init__(self, logger, input) -> None:
        self.config, self.sim_iono, self.sim_errors = pt.utils.load_input_files(Path(input), logger)
        self.logger = logger
        self.formation = pt.Formation(self.config["formation"], logger)
        self.scenario = pt.Scenario(self.config["scenario"], logger)
        self.ionosphere = pt.Ionosphere(self.config["ionosphere"], logger)
        self.noise = pt.Noise(self.config["noise"], logger)
        pass

    def set_altitude(self, altitude, gm):
        """Change the acquisition altitude [m] and update the speed for a circular orbit.

        v_orbit = sqrt(GM / (R + h)) is the spacecraft speed; orbit.velocity is set to
        the nadir ground-track speed v_orbit * R / (R + h), which is what the azimuth
        processing gain uses. R is scenario.orbit.target_radius.
        Instrument altitudes and the formation geometry (sensor positions and
        bistatic angles) are updated too. Call compute() afterwards.
        Returns the spacecraft (orbital) speed [m/s].
        """
        if altitude <= 0:
            raise ValueError(f"Altitude must be positive, got {altitude}.")

        orbit = self.scenario.orbit
        radius = orbit.target_radius
        old_altitude, old_velocity = orbit.altitude, orbit.velocity

        r_orbit = radius + altitude
        v_orbit = np.sqrt(gm / r_orbit)
        orbit.altitude = altitude
        orbit.velocity = v_orbit * radius / r_orbit

        formation = self.formation
        for inst in formation.instruments:
            inst.param.altitude = altitude
        reference = next(
            (inst for inst in formation.instruments if inst.id == formation.ref_sensor_id),
            formation.instruments[int(formation.ref_sensor_id)],
        )
        for inst in formation.instruments:
            formation.compute_relative_positions(inst, reference)

        self.logger.info(
            "Altitude changed from %.1f km to %.1f km; ground-track velocity from %.1f m/s to %.1f m/s.",
            old_altitude / 1e3, altitude / 1e3, old_velocity, orbit.velocity,
        )
        return v_orbit

    def compute(self):
        formation, scenario = compute_all_metrics(
            self.formation,
            self.scenario,
            self.ionosphere,
            self.noise,
            None,
            self.logger,
            doNominal=True,
            sim_iono=False
        )
        return formation, scenario

def compute_all_metrics(formation, scenario, ionosphere, noise, output_folder, logger, doNominal, sim_iono):
    """Run the full metric pipeline for the formation and scenario."""
    logger.info(
        "Starting metric computation for %s mode=%s",
        getattr(scenario, "name", "scenario"),
        "nominal" if doNominal else "error",
    )
    logger.info(
        "Formation summary: %d instruments, %d transmitters, %d receivers, %d scenario layers",
        len(formation.instruments),
        len(formation.tx),
        len(formation.rx),
        len(scenario.target),
    )

    # Compute basic formation-scenario features.
    # Array geometry and projected array factor.
    logger.info("Define basic formation-scenario features.")
    formation.array_geom_tx = formation.array_geometry(scenario, flag="tx")
    formation.array_factor_tx = formation.array_factor_ground_projected(scenario, formation.array_geom_tx)
    formation.array_geom_rx = formation.array_geometry(scenario, flag="rx")
    formation.array_factor_rx = formation.array_factor_ground_projected(scenario, formation.array_geom_rx)
    logger.info("Computed TX/RX array geometries and projected array factors.")

    # Compute metrics.
    # For each instrument.
    for inst in formation.instruments:
        logger.info(f"Computing performance metrics for instrument {inst.id}")

        if (not doNominal) and sim_iono:
            # Ionospheric Performance Values
            ionosphere.run_instrument(inst, output_folder)

            # create dictionary with frequency dependent errors
            if inst.pol[0] == "linear":
                iono_freq_errors = FreqDepententEffects(
                    pol_type=inst.pol[0],
                    pol_tx=inst.pol[1].split(","),
                    pol_rx=inst.pol[2].split(","),
                    f_vec=inst.performance.fr_vec,
                    dphase=inst.performance.dphase_disp.sum(axis=-1),
                    dt_disp=inst.performance.dt_disp,
                    Mii=inst.performance.M_with_xtalk[:, 0, 0],  # HH
                    Mji=inst.performance.M_with_xtalk[:, 0, 1],  # VH
                    Mij=inst.performance.M_with_xtalk[:, 1, 0],  # HV
                    Mjj=inst.performance.M_with_xtalk[:, 1, 1],  # VV
                )
            elif inst.pol[0] == "circular":
                iono_freq_errors = FreqDepententEffects(
                    pol_type=inst.pol[0],
                    pol_tx=inst.pol[1].split(","),
                    pol_rx=inst.pol[2].split(","),
                    f_vec=inst.performance.fr_vec,
                    dphase_lr=inst.performance.dphase_disp_lr.sum(axis=-1),
                    dphase_rl=inst.performance.dphase_disp_rl.sum(axis=-1),
                    dt_disp_lr=inst.performance.dt_disp_lr.sum(axis=-1),
                    dt_disp_rl=inst.performance.dt_disp_rl.sum(axis=-1),
                    Mii=inst.performance.M_with_xtalk[:, 0, 0],  # LL
                    Mji=inst.performance.M_with_xtalk[:, 0, 1],  # RL
                    Mij=inst.performance.M_with_xtalk[:, 1, 0],  # LR
                    Mjj=inst.performance.M_with_xtalk[:, 1, 1],  # RR
                )
            else:
                logger.error("Error in polarization: wrong value.")
                raise ValueError("Wrong pol.")

            sigma_phase_AF = (
                4 * np.pi / c0 / inst.performance.fr_vec * Zeta * np.random.normal(0, inst.performance.sigma_TECU_AF)
            )
            if inst.pol[0] == "linear":
                iono_freq_correction = FreqDepententEffects(
                    pol_type=inst.pol[0],
                    pol_tx=inst.pol[1].split(","),
                    pol_rx=inst.pol[2].split(","),
                    f_vec=inst.performance.fr_vec,
                    fr_total=inst.performance.fr_total_disp,
                    dphase_correction=inst.performance.dphase_disp.sum(axis=-1) + sigma_phase_AF,
                    fr_total_correction=inst.performance.fr_total_disp / 2
                    + np.random.normal(0, inst.performance.sigma_fr, len(inst.performance.fr_total_disp)),
                )
            elif inst.pol[0] == "circular":
                iono_freq_correction = FreqDepententEffects(
                    pol_type=inst.pol[0],
                    pol_tx=inst.pol[1].split(","),
                    pol_rx=inst.pol[2].split(","),
                    f_vec=inst.performance.fr_vec,
                    dphase_correction_lr=inst.performance.dphase_disp_lr.sum(axis=-1) + sigma_phase_AF,
                    dphase_correction_rl=inst.performance.dphase_disp_rl.sum(axis=-1) + sigma_phase_AF,
                )
            else:
                logger.error("Error in polarization: wrong value.")
                raise ValueError("Wrong pol.")

        else:  # Nominal case
            iono_freq_errors = None
            iono_freq_correction = None

        # Radar Resolutions.
        pt.resolution.instrument_resolutions(inst, scenario)
        # pdb.set_trace()

        # IRF analysis for the focused case.
        logger.info('IRF analysis considering the synthetic aperture length of the focused processing approach.')
        irf_results = pt.irf.evaluate_sar(
            range_bandwidth=inst.param.bandwidth,
            range_pulse_length=inst.param.chirp_pulse_width,
            synthetic_aperture_length_signal=np.sqrt(2*scenario.orbit.altitude*inst.param.wavelength),
            synthetic_aperture_length_reference=np.sqrt(2*scenario.orbit.altitude*inst.param.wavelength),
            velocity=scenario.orbit.velocity,
            altitude=scenario.orbit.altitude,
            wavelength=inst.param.wavelength,
            oversampling=51,  # necessary for evaluation and plotting
            incidence_angle_deg=inst.bistatic_angle,
            range_window="boxcar",
            azimuth_window="boxcar",
            range_phase_error=None,
            azimuth_phase_error=None,
            range_amplitude_error=None,
            azimuth_amplitude_error=None,
            sidelobes=200,
            doNominal=doNominal,
            fr_dependent_errors=iono_freq_errors,
            fa_dependent_errors=None,
            fr_dependent_correction=iono_freq_correction,
            fa_dependent_correction=None,
            logger=logger,
        )  # number of sidelobes to evaluate

        if output_folder is not None:
            savefolder = output_folder.joinpath("irf", "instrument_id{}".format(inst.id))
            savefolder.mkdir(parents=True, exist_ok=True)

            for p, pp in enumerate(irf_results["range"]):
                pt.irf.plot_irf(
                    irf_results["range"][pp],
                    xlim=(-200, 200),
                    savename=savefolder.joinpath(pp + "_range.png"),
                    logger=logger,
                )

                if irf_results["range_no_correction"] is not None:
                    pt.irf.plot_irf(
                        irf_results["range_no_correction"][pp],
                        xlim=None,
                        savename=savefolder.joinpath(pp + "_range_no_correction.png"),
                        logger=logger,
                    )
                foc_savefolder = savefolder.joinpath("focus")
                foc_savefolder.mkdir(parents=True, exist_ok=True)
                pt.irf.plot_irf(
                    irf_results["azimuth"]["XX"],
                    xlim=(-300, 300),
                    savename=foc_savefolder.joinpath("azimuth.png"),
                    logger=logger,
                )

        # IRF analysis for the unfocused case.
        logger.info('IRF analysis considering the synthetic aperture length of the unfocused processing approach.')
        irf_results_unfocus = pt.irf.evaluate_sar(
            range_bandwidth=inst.param.bandwidth,
            range_pulse_length=inst.param.chirp_pulse_width,
            synthetic_aperture_length_signal=np.sqrt(2*scenario.orbit.altitude*inst.param.wavelength),
            synthetic_aperture_length_reference=np.sqrt(scenario.orbit.altitude*inst.param.wavelength/2),
            velocity=scenario.orbit.velocity,
            altitude=scenario.orbit.altitude,
            wavelength=inst.param.wavelength,
            oversampling=51,  # necessary for evaluation and plotting
            incidence_angle_deg=inst.bistatic_angle,
            range_window="boxcar",
            azimuth_window="boxcar",
            range_phase_error=None,
            azimuth_phase_error=None,
            range_amplitude_error=None,
            azimuth_amplitude_error=None,
            sidelobes=200,
            doNominal=doNominal,
            fr_dependent_errors=None,
            fa_dependent_errors=None,
            fr_dependent_correction=None,
            fa_dependent_correction=None,
            logger=logger,
        )  # number of sidelobes to evaluate

        if output_folder is not None:
            unfocus_savefolder = savefolder.joinpath("unfocus")
            unfocus_savefolder.mkdir(parents=True, exist_ok=True)

            pt.irf.plot_irf(
                irf_results_unfocus["azimuth"]["XX"],
                xlim=(-5000, 5000),
                savename=unfocus_savefolder.joinpath("azimuth.png"),
                logger=logger,
            )

    logger.info("Computing performance metrics for the whole formation")

    ###### Formation Metrics.
    # Formation Resolution.
    logger.info("Computing formation resolutions.")
    pt.resolution.formation_resolutions(formation, scenario)

    # Mean Power Flux Density.
    logger.info("Computing mean power flux density.")
    pt.transmitted_signal.power_flux_density(formation, scenario)

    # Processing gains.
    logger.info("Computing processing gains.")
    formation.performance.range_gain = pt.processing_gain.range_gain(formation.tx[0])
    formation.performance.range_gain_dB = 10 * np.log10(formation.performance.range_gain)
    formation.performance.foc_azimuth_gain = pt.processing_gain.foc_azimuth_gain(formation.tx[0], scenario.orbit)
    formation.performance.foc_azimuth_gain_dB = 10 * np.log10(formation.performance.foc_azimuth_gain)
    formation.performance.unfoc_azimuth_gain = pt.processing_gain.unfoc_azimuth_gain(formation.tx[0], scenario.orbit)
    formation.performance.unfoc_azimuth_gain_dB = 10 * np.log10(formation.performance.unfoc_azimuth_gain)

    # PRF feasibility: Doppler sampling and transmit-eclipse timing.
    logger.info("Checking PRF against Doppler spread and echo timing.")
    pt.prf_check.prf_constraints(formation, scenario, logger)

    # Compute received power and snr.
    logger.info("Computing received power and SNR metrics.")
    noise.run_received_metrics(formation, scenario)

    # Clutter.
    logger.info("Computing clutter metrics.")
    scenario.clutter_metrics = pt.clutter.clutter_metrics(formation, scenario, logger)
    logger.info("Completed clutter evaluation for %d rows", len(scenario.clutter_metrics))

    if output_folder is not None:
        # Export metrics for the formation, scenario and each instrument.
        logger.info("Exporting all computed metrics.")
        export_metrics(formation, scenario, logger, Path(output_folder))
        export_metrics_per_instrument(formation, Path(output_folder), logger)
    logger.info("Finished metric computation for %s", getattr(scenario, "name", "scenario"))

    return formation, scenario

def export_metrics(formation, scenario, logger, output_folder):
    """Write the aggregated scenario and formation metrics to CSV files."""
    logger.info("Exporting scenario and formation metrics to %s", output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)

    scenario_rows = []
    for layer_index, layer in enumerate(scenario.target):
        row = {
            "index": layer.index,
            "name": layer.name,
            "dielectric_permittivity": layer.dielectric_permittivity,
            "loss_tangent": layer.loss_tangent,
            "thickness [m]": layer.thickness,
            "depth [m]": layer.depth,
            "rms_height [m]": layer.rms_height,
            "rms_slope": layer.rms_slope,
            "coh_loss [dB]": 10 * np.log10(layer.coh_loss),
            "reflectivity [dB]": getattr(layer, "reflectivity_dB", np.nan),
            "attenuation [dB]": getattr(layer, "attenuation_dB", np.nan),
            "received_power [dB]": getattr(layer, "received_power_dB", np.nan),
            "received_power_range_compressed [dB]": getattr(layer, "received_power_range_compressed_dB", np.nan),
            "received_power_focused [dB]": getattr(layer, "received_power_focused_dB", np.nan),
            "received_power_unfocused [dB]": getattr(layer, "received_power_unfocused_dB", np.nan),
            "foc_snr_corr [dB]": getattr(layer, "foc_snr_corr_dB", np.nan),
            "foc_snr_uncorr [dB]": getattr(layer, "foc_snr_uncorr_dB", np.nan),
            "unfoc_snr_corr [dB]": getattr(layer, "unfoc_snr_corr_dB", np.nan),
            "unfoc_snr_uncorr [dB]": getattr(layer, "unfoc_snr_uncorr_dB", np.nan),
            "foc_corr_max_depth [m]": getattr(layer, "foc_corr_max_depth", np.nan),
            "foc_uncorr_max_depth [m]": getattr(layer, "foc_uncorr_max_depth", np.nan),
            "unfoc_corr_max_depth [m]": getattr(layer, "unfoc_corr_max_depth", np.nan),
            "unfoc_uncorr_max_depth [m]": getattr(layer, "unfoc_uncorr_max_depth", np.nan),
            "range_gain [dB]": formation.performance.range_gain_dB,
            "foc_azimuth_gain [dB]": formation.performance.foc_azimuth_gain_dB,
            "unfoc_azimuth_gain [dB]": formation.performance.unfoc_azimuth_gain_dB,
            "noise_power_correlated [dB]": formation.performance.noise_power_corr_dB,
            "noise_power_uncorrelated [dB]": formation.performance.noise_power_uncorr_dB,
        }
        scenario_rows.append(row)

    scenario_df = pd.DataFrame(scenario_rows)
    scenario_df.to_csv(
        output_folder / "scenario_metrics.csv",
        index=True,
        lineterminator="\n",
        float_format="%.5f",
    )

    scenario.clutter_metrics.to_csv(
        output_folder / "clutter_metrics.csv",
        index=False,
        lineterminator="\n",
        float_format="%.8e",
    )

    formation.pfd.to_csv(
        output_folder / "mean_power_flux_density.csv",
        index=True,
        lineterminator="\n",
        float_format="%.5f",
    )
    logger.info("Saved scenario metrics CSV files in %s", output_folder)

    resolutions_df = pd.DataFrame(
        [
            {
                "Sensor": f"Sensor {instrument.id}",
                "across_res_formation [m]": formation.resolutions.across_res,
                "across_res_pl [m]": instrument.resolutions.across_res_pl,
                "range_res_vacuum [m]": instrument.resolutions.range_res_vacuum,
                "range_res_windowed_vacuum [m]": instrument.resolutions.range_res_windowed_vacuum,
                "range_res_medium [m]": instrument.resolutions.range_res_medium,
                "range_res_windowed_medium [m]": instrument.resolutions.range_res_windowed_medium,
                "along_res_focused [m]": instrument.resolutions.along_res_focused,
                "along_res_unfocused [m]": instrument.resolutions.along_res_unfocused,
            }
            for instrument in formation.instruments
        ]
    )
    resolutions_df.to_csv(
        output_folder / "resolutions.csv",
        index=False,
        lineterminator="\n",
        float_format="%.6f",
    )


def export_metrics_per_instrument(formation, output_folder, logger):
    logger.info("Exporting per-instrument metrics to %s", output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)
    instrument_metrics = [
        inst.performance.__dict__
        for inst in formation.instruments
        if inst.performance.__dict__
    ]
    metrics_path = output_folder / "instrument_metrics.csv"

    if not instrument_metrics:
        if metrics_path.exists():
            metrics_path.unlink()
        logger.info("No per-instrument metrics available; skipping export.")
        return

    instruments_df = pd.DataFrame(instrument_metrics)

    instruments_df.to_csv(
        metrics_path,
        index=True,
        lineterminator="\n",
        float_format="%.6f",
    )
    logger.info("Saved per-instrument metrics for %d instruments", len(instrument_metrics))


def print_recap(sim_errors, sim_iono, formation, scenario, logger):
    """Log a summary of the configured formation, scenario, and evaluation cases."""
    logger.info(
        "DRS PT evaluates a formation of %d sensors with %d TX and %d RX.",
        len(formation.instruments),
        len(formation.tx),
        len(formation.rx),
    )
    logger.info(
        "The evaluated scenario consists of %d layer(s) with an acquisition altitude of %.3g km.",
        len(scenario.target),
        scenario.orbit.altitude / 1e3,
    )
    logger.info("DRS PT will evaluate the nominal case.")

    if sim_iono and sim_errors:
        logger.info("DRS PT will evaluate the error case with ionosphere and formation errors.")
    elif sim_iono:
        logger.info("DRS PT will evaluate the error case with ionosphere errors only.")
    elif sim_errors:
        logger.info("DRS PT will evaluate the error case with formation errors only.")
    else:
        logger.info("DRS PT will not evaluate an error case.")


def main(argv: List[str] = None) -> int:
    parser = argparse.ArgumentParser(
        description="DRS Performance Tool",
        epilog="Example: python main.py -i config.xml -o output_dir -l log_dir",
    )
    parser.add_argument(
        "-i",
        "--input",
        action="store",
        required=False,
        default="./data/input/main.xml",
        help="Input index xml file",
    )
    parser.add_argument(
        "-o",
        "--output",
        action="store",
        required=False,
        default="./data/output",
        help="Output directory for results",
    )
    parser.add_argument(
        "-l",
        "--log",
        action="store",
        required=False,
        default="./data/logger",
        help="Log directory for logger",
    )

    args = parser.parse_args(argv)

    Path(args.log).mkdir(parents=True, exist_ok=True)
    pt.utils.clear_dir(Path(args.log))
    logger = pt.utils.setup_logger(args.log)
    logger.info("Starting DRS Performance Tool")

    output_root = Path(args.output)
    output_root.mkdir(parents=True, exist_ok=True)
    pt.utils.clear_dir(output_root)

    config, sim_iono, sim_errors, execute_monte_carlo = pt.utils.load_input_files(Path(args.input), logger)

    # Initialize formation, scenario, ionosphere and noise classes.
    logger.info("Configure general classes.")
    formation = pt.Formation(config["formation"], logger)
    scenario = pt.Scenario(config["scenario"], logger)
    ionosphere = pt.Ionosphere(config["ionosphere"], logger)
    noise = pt.Noise(config["noise"], logger)
    monte_carlo = config["monte_carlo"] if "monte_carlo" in config else None

    # Initialize Monte Carlo settings.
    if execute_monte_carlo:
        if not sim_errors:
            logger.warning(
                "Monte Carlo simulation is enabled, but formation errors are disabled. "
                "Monte Carlo will not be performed."
            )
        else:
            logger.info("Monte Carlo simulation enabled.")
            num_runs = monte_carlo.num_runs
    else:
        logger.info("Monte Carlo simulation disabled.")
        num_runs = 1

    # Recap function: writes a recap of the formation, scenario, and which case of error we are considering.
    print_recap(sim_errors, sim_iono, formation, scenario, logger)

    logger.info("Compute metrics for nominal case")
    compute_all_metrics(
        formation, scenario, ionosphere, noise, output_root / "nominal", logger, doNominal=True, sim_iono=False
    )
    
    # Compute metrics considering error sources and ionosphere.
    if sim_iono or sim_errors:
        logger.info("Compute metrics for error case")
        # Case with formation error.
        if sim_errors:
            if num_runs > 1:
                logger.info("Monte Carlo simulation: %d runs", num_runs)
                pt.performance_evaluation.monte_carlo_evaluation(formation, scenario, ionosphere, noise, output_root, logger, monte_carlo, sim_iono)
            else:
                pt.accuracy_estimation.introduce_errors(noise, formation, scenario, logger)
        compute_all_metrics(
            formation, scenario, ionosphere, noise, output_root / "errors", logger, doNominal=False, sim_iono=sim_iono
        )
    else:
        logger.info("No error sources or ionosphere required; skipping perturbed-case computation.")

    logger.info("Ending DRS Performance Tool")
    return 0


if __name__ == "__main__":
    sys.exit(main())
