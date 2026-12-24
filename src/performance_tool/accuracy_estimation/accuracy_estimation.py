"""Accuracy Estimation module."""

from performance_tool.db import DBNamespace

def introduce_errors(noise, formation, scenario, logger):
    """Apply configured error sources to the formation and reset derived metrics.
    This function is called only if we want to have formation errors.

    The function updates instrument state, antenna losses, and sensor positions
    according to the XML-defined noise/error configuration, then rebuilds the
    geometry-dependent quantities needed by downstream calculations.
    """

    # Apply noise sources to the formation.
    for inst in noise.error_sources.instrument:
        logger.info(f"Processing error source for instrument {inst.id}")

        if hasattr(inst, 'sensor_status_flag'):
            # Sensor status = False - sensor is disabled
            rx_enable = inst.sensor_status_flag.receiver
            tx_enable = inst.sensor_status_flag.transmitter

            # Update instrument status.
            inst.tx = tx_enable
            inst.rx = rx_enable

            # Disable receiver
            if not rx_enable:
                formation.rx = [
                    rx for rx in formation.rx
                    if rx.id != inst.id
                ]

            # Disable transmitter
            if not tx_enable:
                formation.tx = [
                    tx for tx in formation.tx
                    if tx.id != inst.id
                ]

            # Instrument completely disabled
            if not rx_enable and not tx_enable:
                formation.instruments = [
                    instrument for instrument in formation.instruments
                    if instrument.id != inst.id
                ]

        # Add antenna uncertainty and position error.
        antenna_unc = getattr(inst, "antenna_uncertainty", None)
        pos_err = getattr(inst, "sensor_position_error", None)

        for instrument in formation.instruments:
            if instrument.id == inst.id:
                if antenna_unc is not None:
                    instrument.param.antenna_losses += inst.antenna_uncertainty
                    logger.info(f'Antenn loss of instrument {inst.id} incread by {inst.antenna_uncertainty}')

                # Position error.
                if pos_err is not None:
                    instrument.sensor_at[1] += inst.sensor_position_error.along_track_error
                    instrument.sensor_at[0] += inst.sensor_position_error.across_track_error
                    reference_instrument = next(
                        reference for reference in formation.instruments if reference.isRef
                    )
                    formation.compute_bistatic_angle(instrument, reference_instrument)
                    logger.info(f'Instrument {inst.id} position updated by along {inst.sensor_position_error.along_track_error} and across {inst.sensor_position_error.across_track_error}')

                break

    # Check formation consistency.
    logger.info(
        "Formation check after error injection: tx=%d, rx=%d, instruments=%d",
        len(formation.tx),
        len(formation.rx),
        len(formation.instruments),
    )
    if len(formation.tx) == 0:
        logger.error('Formation MUST be composed of at least one transmitter')

    if len(formation.rx) == 0:
        logger.error('Formation MUST be composed of at least one reicever')

    # Recompute formation basic information.
    logger.info("Recomputing antenna losses and geometry after error injection.")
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

    logger.info("Error injection complete.")

