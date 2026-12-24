""" Performance evaluation module. """

from performance_tool.db import DBNamespace
import numpy as np
import pandas as pd


def monte_carlo_evaluation(formation, scenario, ionosphere, noise, output_root, logger, monte_carlo, sim_iono):
    """Perform Monte Carlo evaluation of the formation performance."""

    num_runs = monte_carlo.num_runs
    logger.info("Starting Monte Carlo evaluation with %d runs.", num_runs)

    position_errors = monte_carlo.sensor_position_errors

    # Log the Monte Carlo evaluation settings
    if position_errors.enabled:
        logger.info(
            "Monte Carlo evaluation will introduce sensor position errors with the following parameters: %s",
            position_errors,
        )

        # Extract position error parameters
        act_error = position_errors.across_track_error
        act_error_distr = act_error.distribution
        act_error_mean = act_error_distr.mean
        act_error_stddev = act_error_distr.std_dev
        act_error_range = act_error.range

        if act_error_distr.type == "normal":
            logger.info(
                "Across-track error distribution: normal, mean: %f, std_dev: %f, range: %s",
                act_error_mean,
                act_error_stddev,
                act_error_range,
            )

            act_rng = np.random.default_rng(2165)
            act_errors = np.zeros((len(formation.instruments), num_runs))

            for inst in range(len(formation.instruments)):
                act_errors[inst] = truncated_normal(act_error_mean, act_error_stddev, num_runs, int(-act_error_range), int(act_error_range), act_rng)

        alt_error = position_errors.along_track_error
        alt_error_distr = alt_error.distribution
        alt_error_mean = alt_error_distr.mean
        alt_error_stddev = alt_error_distr.std_dev
        alt_error_range = alt_error.range

        if alt_error_distr.type == "normal":
            logger.info(
                "Along-track error distribution: normal, mean: %f, std_dev: %f, range: %s",
                alt_error_mean,
                alt_error_stddev,
                alt_error_range,
            )

            alt_rng = np.random.default_rng(42)
            alt_errors = np.zeros((len(formation.instruments), num_runs))

            for inst in range(len(formation.instruments)):
                alt_errors[inst] = truncated_normal(alt_error_mean, alt_error_stddev, num_runs, int(-alt_error_range), int(alt_error_range), alt_rng)

    else:
        logger.info("Monte Carlo evaluation will not introduce sensor position errors.")

    formation_list = np.zeros(num_runs, dtype=object)
    scenario_list = np.zeros(num_runs, dtype=object)

    for run in range(num_runs):
        logger.info("Monte Carlo run %d/%d", run + 1, num_runs)

        if (act_errors[:, run] is not None and act_errors[:, run].any()) or (alt_errors[:, run] is not None and alt_errors[:, run].any()):

            for instrument in formation.instruments:
                logger.info("Applying position errors to instrument %s: across-track error = %f, along-track error = %f",
                    instrument.id,
                    act_errors[instrument.id, run],
                    alt_errors[instrument.id, run],
                )
                instrument.sensor_at[1] = act_errors[instrument.id, run]
                instrument.sensor_at[0] = alt_errors[instrument.id, run]
                logger.info("Instrument %s position updated to: across-track = %f, along-track = %f",
                    instrument.id,
                    instrument.sensor_at[1],
                    instrument.sensor_at[0],
                )
                reference_instrument = next(
                    reference for reference in formation.instruments if reference.isRef
                )
                formation.compute_bistatic_angle(instrument, reference_instrument)
    
            # Check formation consistency.
            if len(formation.tx) == 0:
                logger.error('Formation MUST be composed of at least one transmitter')
        
            if len(formation.rx) == 0:
                logger.error('Formation MUST be composed of at least one receiver')
        
            # Recompute formation basic information.
            formation.compute_antenna_losses()
        
            if scenario is not None:
                formation.array_geom_tx = formation.array_geometry(scenario, flag='tx')
                formation.array_geom_rx = formation.array_geometry(scenario, flag='rx')
        
                if hasattr(formation, 'array_factor_tx'):
                    formation.array_factor_tx = formation.array_factor_ground_projected(scenario, formation.array_geom_tx)
                if hasattr(formation, 'array_factor_rx'):
                    formation.array_factor_rx = formation.array_factor_ground_projected(scenario, formation.array_geom_rx)
        
            # Reset formation performance. 
            formation.performance = DBNamespace()
            formation.resolutions = DBNamespace()
        
            for inst in formation.instruments:
                inst.performance = DBNamespace()
                inst.resolutions = DBNamespace()

            from performance_tool.main import compute_all_metrics
            # Compute metrics for this run
            f_res, s_res = compute_all_metrics(formation, scenario, ionosphere, noise, output_folder=None, logger=logger, doNominal=False, sim_iono=sim_iono)

            formation_list[run - 1] = dict(f_res.performance.__dict__)
            scenario_list[run - 1] = [dict(layer.__dict__) for layer in s_res.target]

    output_folder = output_root / "monte_carlo"
    output_folder.mkdir(exist_ok=True)

    for layer_index,layer in enumerate(scenario.target):
        layer_df = pd.DataFrame(s[layer_index] for s in scenario_list)
        layer_df.to_csv(output_folder / f"monte_carlo_target_layer_{layer_index}.csv", index=False, float_format="%.6f", lineterminator="\n")

    pd.DataFrame(formation_list).to_csv(
        output_folder / "monte_carlo_formation.csv",
        index=False,
        float_format="%.6f",
        lineterminator="\n",
        )
    
def truncated_normal(mean, std, N, low, high, rng):
    """Generate N samples from a truncated normal distribution with specified mean, std, and range [low, high] using rejection sampling."""
    valid = []
    while len(valid) < N:
        # Generate candidates from a normal distribution and filter them to be within the specified range.
        candidates = rng.normal(loc=mean, scale=std, size=N - len(valid))
        filtered = candidates[(candidates >= low) & (candidates <= high)]
        valid.extend(filtered)

    return np.array(valid[:N])