"""PRF feasibility checks: azimuth (Doppler) sampling and transmit-eclipse timing.

Doppler (lower bound on the PRF)
    The antenna is assumed not to limit the azimuth beam (isotropic / short dipole
    at HF), so the received Doppler spectrum extends to the horizon of the target
    body. Off-nadir echoes outside [-PRF/2, PRF/2] alias into the focused band, so
    complex azimuth sampling requires PRF >= B_D, with

        B_D = 4 * v_s * sin(theta_hor) / wavelength,   sin(theta_hor) = R / (R + h)

    v_s is the spacecraft (orbital) speed. ``scenario.orbit.velocity`` holds the
    nadir ground-track speed (see ``PerfomanceTool.set_altitude``), so for a
    circular orbit v_s = v_ground * (R + h) / R. It is derived at every run so it
    never goes stale when altitude/velocity are set directly.

Timing (transmit eclipse)
    Monostatic timing: the nadir echo window
        [2h/c, 2h/c + tau + T_sub]
    must not overlap any blocked interval [k*PRI, k*PRI + tau + RX_GUARD], k >= 0,
    i.e. the transmission plus the TX->RX switching time.
    T_sub is the two-way delay down to the deepest interface the tool evaluates
    (top of the last layer). This is an eclipse check only: with an unshaped
    antenna, off-nadir surface returns out to the horizon last longer than one PRI,
    so no altitude is range-unambiguous for clutter.

Instrument limits (RIME): PRF in [100, 1000] Hz, pulse length in [50, 250] us,
duty cycle tau*PRF <= 10%, 65 us from end of transmission to start of reception.
``minimum_altitude`` searches this design space for the lowest feasible altitude.

Results are stored in ``formation.performance``; violations are logged as
warnings and never raise, so altitude sweeps keep running.
"""

import numpy as np
from scipy.constants import speed_of_light as c

# Instrument limits.
PRF_RANGE = (100.0, 1000.0)          # [Hz]
PULSE_WIDTH_RANGE = (50e-6, 250e-6)  # [s]
MAX_DUTY_CYCLE = 0.10                # tau * PRF
RX_GUARD = 65e-6                     # end of transmission -> start of receive window [s]
_EPS = 1e-12


def subsurface_delay(scenario):
    """Two-way delay [s] from the surface to the top of the last layer."""
    return float(sum(
        2.0 * layer.thickness * np.sqrt(layer.dielectric_permittivity) / c
        for layer in scenario.target[:-1]
    ))


def doppler_spread(platform_velocity, altitude, target_radius, wavelength):
    """Return (B_D to the horizon, B_D for a flat infinite surface) [Hz]."""
    sin_horizon = target_radius / (target_radius + altitude)
    flat = 4.0 * platform_velocity / wavelength
    return flat * sin_horizon, flat


def eclipse_guard(altitude, prf, pulse_width, t_sub, rx_guard=RX_GUARD):
    """Smallest time gap [s] between the nadir echo window and any blocked interval.

    The blocked interval of pulse k is [k*PRI, k*PRI + pulse_width + rx_guard].
    Negative values mean the echo window overlaps it (eclipse).
    """
    pri = 1.0 / prf
    t_start = 2.0 * altitude / c
    t_end = t_start + pulse_width + t_sub
    guards = []
    for k in range(0, int(np.ceil(t_end / pri)) + 2):
        blk_start, blk_end = k * pri, k * pri + pulse_width + rx_guard
        # Gap from end of this blocked interval to echo start, and from echo end
        # to the start of this transmission; the overlap is the negative of both.
        guards.append(max(t_start - blk_end, blk_start - t_end))
    return min(guards)


def blind_altitude_bands(prf, pulse_width, t_sub, max_altitude, rx_guard=RX_GUARD):
    """Altitude intervals [m] where the nadir echo window is eclipsed by a transmission."""
    pri = 1.0 / prf
    bands = []
    k = 0
    while True:
        h_lo = max(0.0, c * (k * pri - pulse_width - t_sub) / 2.0)
        h_hi = c * (k * pri + pulse_width + rx_guard) / 2.0
        if h_lo > max_altitude:
            break
        bands.append((h_lo, h_hi))
        k += 1
    return bands


def is_feasible(altitude, prf, pulse_width, gm, radius, wavelength, t_sub, rx_guard=RX_GUARD):
    """True if (PRF, pulse width) satisfy all limits at this altitude (circular orbit)."""
    if not (PRF_RANGE[0] - _EPS <= prf <= PRF_RANGE[1] + _EPS):
        return False
    if not (PULSE_WIDTH_RANGE[0] - _EPS <= pulse_width <= PULSE_WIDTH_RANGE[1] + _EPS):
        return False
    if pulse_width * prf > MAX_DUTY_CYCLE + _EPS:
        return False
    v_s = np.sqrt(gm / (radius + altitude))
    if prf < doppler_spread(v_s, altitude, radius, wavelength)[0]:
        return False
    return eclipse_guard(altitude, prf, pulse_width, t_sub, rx_guard) >= 0


def minimum_altitude(gm, radius, wavelength, t_sub, pulse_widths=None, prfs=None,
                     h_max=3000e3, dh=100.0, rx_guard=RX_GUARD):
    """Lowest altitude [m] with at least one feasible (PRF, pulse width) pair.

    Scans altitude upward in steps of ``dh`` over a grid of pulse widths and PRFs
    (defaults: the full instrument ranges, 5 us and 1 Hz steps).
    Returns (altitude, prf, pulse_width) of the first feasible point, or None.
    """
    if pulse_widths is None:
        pulse_widths = np.arange(PULSE_WIDTH_RANGE[0], PULSE_WIDTH_RANGE[1] + 1e-9, 5e-6)
    if prfs is None:
        prfs = np.arange(PRF_RANGE[0], PRF_RANGE[1] + 1e-9, 1.0)
    for h in np.arange(dh, h_max + dh, dh):
        for tau in np.atleast_1d(pulse_widths):
            for prf in np.atleast_1d(prfs):
                if is_feasible(h, prf, tau, gm, radius, wavelength, t_sub, rx_guard):
                    return h, prf, tau
    return None


def prf_constraints(formation, scenario, logger):
    """Check the PRF against the Doppler spread, the echo timing and the instrument limits."""
    inst = formation.tx[0]
    prf = inst.param.PRF
    pulse_width = inst.param.chirp_pulse_width
    wavelength = c / inst.param.central_frequency

    orbit = scenario.orbit
    h, radius = orbit.altitude, orbit.target_radius
    # orbit.velocity is the ground-track speed; recover the spacecraft speed.
    platform_velocity = orbit.velocity * (radius + h) / radius

    bd_horizon, bd_flat = doppler_spread(platform_velocity, h, radius, wavelength)
    t_sub = subsurface_delay(scenario)
    guard = eclipse_guard(h, prf, pulse_width, t_sub)

    perf = formation.performance
    perf.platform_velocity = platform_velocity
    perf.doppler_spread = bd_horizon
    perf.doppler_spread_flat = bd_flat
    perf.prf_min_doppler = bd_horizon
    perf.prf_doppler_margin = prf / bd_horizon
    perf.doppler_ok = bool(prf >= bd_horizon)
    perf.echo_window_delay = 2.0 * h / c
    perf.subsurface_delay = t_sub
    perf.eclipse_guard = guard
    perf.eclipse_ok = bool(guard >= 0)
    perf.duty_cycle = pulse_width * prf
    perf.duty_ok = bool(perf.duty_cycle <= MAX_DUTY_CYCLE + _EPS)
    perf.limits_ok = bool(PRF_RANGE[0] - _EPS <= prf <= PRF_RANGE[1] + _EPS
                          and PULSE_WIDTH_RANGE[0] - _EPS <= pulse_width <= PULSE_WIDTH_RANGE[1] + _EPS)

    logger.info(
        "PRF check at h=%.1f km: v_s=%.1f m/s (from ground-track speed), Doppler spread "
        "%.1f Hz (horizon) / %.1f Hz (flat), PRF=%.1f Hz (margin x%.2f); echo guard %.3f ms; "
        "duty cycle %.1f%%",
        h / 1e3, platform_velocity, bd_horizon, bd_flat, prf, perf.prf_doppler_margin, guard * 1e3,
        perf.duty_cycle * 100,
    )
    if not perf.doppler_ok:
        logger.warning(
            "PRF %.1f Hz is below the Doppler spread %.1f Hz at h=%.1f km: azimuth aliasing.",
            prf, bd_horizon, h / 1e3,
        )
    if not perf.eclipse_ok:
        logger.warning(
            "Nadir echo window overlaps a transmit pulse + %.0f us RX guard at h=%.1f km "
            "(overlap %.3f ms).", RX_GUARD * 1e6, h / 1e3, -guard * 1e3,
        )
    if not perf.duty_ok:
        logger.warning("Duty cycle %.1f%% exceeds %.0f%%.", perf.duty_cycle * 100, MAX_DUTY_CYCLE * 100)
    if not perf.limits_ok:
        logger.warning("PRF %.1f Hz or pulse width %.0f us outside the instrument range.",
                       prf, pulse_width * 1e6)
    return perf
