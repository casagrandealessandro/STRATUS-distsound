import numpy as np
from scipy.constants import speed_of_light as c

def store_processed_received_powers(formation, layer):
    """Store received power after range and azimuth processing gains."""
    layer.received_power_range_compressed = layer.received_power * formation.performance.range_gain
    layer.received_power_focused = layer.received_power_range_compressed * formation.performance.foc_azimuth_gain
    layer.received_power_unfocused = layer.received_power_range_compressed * formation.performance.unfoc_azimuth_gain

    layer.received_power_range_compressed_dB = 10 * np.log10(layer.received_power_range_compressed)
    layer.received_power_focused_dB = 10 * np.log10(layer.received_power_focused)
    layer.received_power_unfocused_dB = 10 * np.log10(layer.received_power_unfocused)

def surface_power(formation, surface, scenario, logger):
    """Compute the received power reflected by the surface at nadir."""
    logger.info('Computing surface received power at nadir.')

    h = scenario.orbit.altitude

    # ``array_factor_*`` stores (array_factor, along_track_grid,
    # across_track_grid).  The grids are odd-sized, hence the nadir sample is
    # available exactly at 0 m on both axes.
    af_tx, along_tx, across_tx = formation.array_factor_tx
    af_rx, along_rx, across_rx = formation.array_factor_rx
    along_tx_idx = np.flatnonzero(np.isclose(along_tx, 0.0))
    across_tx_idx = np.flatnonzero(np.isclose(across_tx, 0.0))
    along_rx_idx = np.flatnonzero(np.isclose(along_rx, 0.0))
    across_rx_idx = np.flatnonzero(np.isclose(across_rx, 0.0))

    if not (len(along_tx_idx) and len(across_tx_idx) and len(along_rx_idx) and len(across_rx_idx)):
        logger.error('No nadir point in the array-factor grid.')
        raise ValueError("Array-factor grids must contain the nadir point (0, 0).")

    af_tx_nadir = af_tx[along_tx_idx[0], across_tx_idx[0]]
    af_rx_nadir = af_rx[along_rx_idx[0], across_rx_idx[0]]

    if scenario.surface_type == "flat":
        # RCS computed as eq. S.28 Haynes
        rcs = surface.reflectivity * (4*np.pi) * (h**2)
    else:
        # RCS computed as eq. S.9 Haynes
        rcs = surface.reflectivity * np.pi * (h**2)

    formation_power = formation.tgt_backscattered_power_sphe(
        0.0, 0.0, h, af_tx_nadir, af_rx_nadir
    )

    # TX and RX losses occur in cascade and must therefore be multiplied.
    antenna_losses = formation.antenna_loss_rx * formation.antenna_loss_tx
    coh_losses = surface.coh_loss

    surface_power = formation_power * rcs * coh_losses / antenna_losses

    surface.received_power = surface_power
    surface.received_power_dB = 10 * np.log10(surface_power)
    store_processed_received_powers(formation, surface)

    # Compute tx power for next layer.
    if scenario.surface_type == "flat":
        surface.tx_power = surface_power * (h**2) / surface.reflectivity
    else:
        surface.tx_power = surface_power * ((2*h)**2) / surface.reflectivity

def gamma_subsurface(layer1, layer2):
    """Compute subsurface contribution."""
    gamma = layer1.transmittivity * layer2.reflectivity * layer1.attenuation * layer2.coh_loss
    layer2.gamma = gamma

def subsurface_power(formation, scenario, layer1, layer2, logger):
    """Compute the subsurface power starting from tx power from upper layer."""
    logger.info(f'Computing subsurface power for layer {layer2.index}')
    gamma_subsurface(layer1, layer2)
    h = scenario.orbit.altitude

    if scenario.surface_type == "flat":
        # Reference Eq. S.159 Haynes
        layer2.received_power = scenario.target[0].tx_power * layer2.gamma / ((h + layer2.depth)**2)
    else:
        layer2.received_power = scenario.target[0].tx_power * layer2.gamma / ((2*(h + layer2.depth))**2)
    layer2.received_power_dB = 10 * np.log10(layer2.received_power)
    store_processed_received_powers(formation, layer2)

##### SNR ########################################################
def snr(formation, layer, logger, mode='focused_correlated'):
    """Compute SNR at surface level for each different noise and processing condition."""
    rx_power = layer.received_power
    g_r = formation.performance.range_gain

    if mode == "focused_correlated":
        g_az = formation.performance.foc_azimuth_gain
        noise_power = formation.performance.noise_power_corr
        layer.foc_snr_corr = rx_power / noise_power * g_r * g_az
        layer.foc_snr_corr_dB = 10 * np.log10(layer.foc_snr_corr)

    elif mode == "unfocused_correlated":
        g_az = formation.performance.unfoc_azimuth_gain
        noise_power = formation.performance.noise_power_corr
        layer.unfoc_snr_corr = rx_power / noise_power * g_r * g_az
        layer.unfoc_snr_corr_dB = 10 * np.log10(layer.unfoc_snr_corr)

    elif mode == "focused_uncorrelated":
        g_az = formation.performance.foc_azimuth_gain
        noise_power = formation.performance.noise_power_uncorr
        layer.foc_snr_uncorr = rx_power / noise_power * g_r * g_az
        layer.foc_snr_uncorr_dB = 10 * np.log10(layer.foc_snr_uncorr)

    else:  # unfocused_uncorrelated
        g_az = formation.performance.unfoc_azimuth_gain
        noise_power = formation.performance.noise_power_uncorr
        layer.unfoc_snr_uncorr = rx_power / noise_power * g_r * g_az
        layer.unfoc_snr_uncorr_dB = 10 * np.log10(layer.unfoc_snr_uncorr)

def snr_subsurface(layer1, layer2, logger, mode="focused_correlated"):
    """Compute SNR at subsurface for each noise and processing condition."""
    if mode == "focused_correlated":
        layer2.foc_snr_corr = layer1.foc_snr_corr * layer2.gamma
        layer2.foc_snr_corr_dB = 10 * np.log10(layer2.foc_snr_corr)

    elif mode == "unfocused_correlated":
        layer2.unfoc_snr_corr = layer1.unfoc_snr_corr * layer2.gamma
        layer2.unfoc_snr_corr_dB = 10 * np.log10(layer2.unfoc_snr_corr)

    elif mode == "focused_uncorrelated":
        layer2.foc_snr_uncorr = layer1.foc_snr_uncorr * layer2.gamma
        layer2.foc_snr_uncorr_dB = 10 * np.log10(layer2.foc_snr_uncorr)

    else:  # unfocused_uncorrelated
        layer2.unfoc_snr_uncorr = layer1.unfoc_snr_uncorr * layer2.gamma
        layer2.unfoc_snr_uncorr_dB = 10 * np.log10(layer2.unfoc_snr_uncorr)

def max_penetration(formation, layer1, layer2, logger, mode='focused_correlated'):
    """Compute max penetration at which layer 2 would still be detectable."""
    wavelength = c / formation.tx[0].param.central_frequency

    if mode == 'focused_correlated':
        snr_last = layer2.foc_snr_corr * np.exp(2*layer1.alpha / wavelength * layer1.thickness)
        z_max = np.log(snr_last) / (2*layer1.alpha / wavelength)
        layer2.foc_corr_max_depth = layer1.depth + z_max

    elif mode == 'unfocused_correlated':
        snr_last = layer2.unfoc_snr_corr * np.exp(2*layer1.alpha / wavelength * layer1.thickness)
        z_max = np.log(snr_last) / (2*layer1.alpha / wavelength)
        layer2.unfoc_corr_max_depth = layer1.depth + z_max

    elif mode == 'focused_uncorrelated':
        snr_last = layer2.foc_snr_uncorr * np.exp(2*layer1.alpha / wavelength * layer1.thickness)
        z_max = np.log(snr_last) / (2*layer1.alpha / wavelength)
        layer2.foc_uncorr_max_depth = layer1.depth + z_max

    else: #Unfocused uncorrelated
        snr_last = layer2.unfoc_snr_uncorr * np.exp(2*layer1.alpha / wavelength * layer1.thickness)
        z_max = np.log(snr_last) / (2*layer1.alpha / wavelength)
        layer2.unfoc_uncorr_max_depth = layer1.depth + z_max
