import numpy as np
import pandas as pd
from scipy.constants import speed_of_light as c

def power_flux_density(formation, scenario):
    """Compute the transmitted power flux density for the formation.

    The function evaluates the contribution of each transmitting instrument and
    then combines them in two modes:

    - incoherent: powers are summed in linear domain, assuming no phase
      correlation between instruments;
    - coherent: the array factor of the full formation is used, so the signals
      are combined with the proper phase alignment and effective formation gain.

    The resulting values are stored in the formation object as a dataframe over
    elevation angle.
    """

    formation.logger.info(
        "Computing transmitted signal PFD calculation"
    )

    # Elevation angle reference: 0-180 deg
    elevation_angle_ref = np.arange(0, 181, 1)

    pfd_df = pd.DataFrame(index=elevation_angle_ref)
    pfd_df.index.name = "Elevation angle [deg]"

    ### Individual PFD

    for instrument in formation.tx:

        elevation_offset = np.atan(
            instrument.sensor_at[1] / scenario.orbit.altitude
        )

        pfd_instrument = power_flux_density_instrument(
            instrument,
            elevation_angle_ref,
            elevation_offset,
            scenario,
            formation.logger,
        )

        pfd_df[f"Sensor {instrument.id} [dB]"] = pfd_instrument

    #### Incoherent case

    sensor_columns = [
        column
        for column in pfd_df.columns
        if column.startswith("Sensor")
    ]

    pfd_linear = 10 ** (
        pfd_df[sensor_columns] / 10
    )

    pfd_total = 10 * np.log10(
        pfd_linear.sum(axis=1)
    )

    pfd_df["Formation PFD Incoherent [dB]"] = pfd_total

    ##### Coherent case

    formation_gain_db = formation_gain(
        formation,
        scenario,
        elevation_angle_ref,
    )

    # PFD using formation gain
    instrument = formation.tx[0]

    ref_bandwidth = 4e3  # Fixed by ITU

    tx_power = 10 * np.log10(instrument.param.transmitted_power)

    prf = 10 * np.log10(instrument.param.PRF)

    tau = 10 * np.log10(instrument.param.chirp_pulse_width)

    bandwidth = 10 * np.log10(instrument.param.bandwidth)

    # Geometry
    altitude = scenario.orbit.altitude
    r_e = scenario.orbit.target_radius

    elevation_rad = np.radians(elevation_angle_ref)

    separation_angle = np.degrees(
        np.arcsin(
            (r_e / (r_e + altitude))
            * np.cos(elevation_rad)
        )
    )

    distance = (
        (r_e + altitude)
        * np.cos(np.radians(separation_angle))
        - r_e * np.sin(elevation_rad)
    )

    # Formation PFD for coherent case
    pfd_formation_gain = (
        tx_power
        + prf
        + tau
        - bandwidth
        + 10 * np.log10(ref_bandwidth)
        + formation_gain_db
        - 10 * np.log10(
            4 * np.pi * distance**2
        )
    )

    pfd_df["Formation PFD Coherent [dB]"] = pfd_formation_gain

    formation.logger.info(
        "Completed PFD calculation for %d transmitter instruments",
        len(formation.tx),
    )

    formation.pfd = pfd_df


def formation_gain(formation,scenario,elevation_deg):
    """
    Calculate the formation gain as a function of elevation angle.

    The gain of each individual antenna element is included in the
    coherent array-factor calculation.
    """

    instruments = formation.tx
    n_elements = len(instruments)

    elevation_rad = np.radians(elevation_deg)

    altitude = scenario.orbit.altitude

    # Direction vector in the ground-projected elevation plane.
    X_g = np.sin(elevation_rad)
    Y_g = np.zeros_like(elevation_rad)
    Z_g = np.cos(elevation_rad)

    # Sensor positions
    x_elements = np.array([
        instrument.sensor_at[0]
        for instrument in instruments
    ])

    y_elements = np.array([
        instrument.sensor_at[1]
        for instrument in instruments
    ])

    z_elements = np.array([
        instrument.sensor_at[2]
        for instrument in instruments
    ])

    # Distance used for the phase calculation
    distance_3d = np.sqrt(
        x_elements**2
        + y_elements**2
        + z_elements**2
    )

    frequency = instruments[0].param.central_frequency

    wavelength = c / frequency
    k = 2 * np.pi / wavelength

    amplitudes = np.array([
                np.sqrt(instrument.param.transmitted_power)
                for instrument in formation.tx
    ])
    beta = np.zeros(n_elements)

    AF_complex = np.zeros_like(
        elevation_rad,
        dtype=complex,
    )

    for n in range(n_elements):

        antenna_pattern_df = (instruments[n].param.antenna_pattern_df)

        lhc_phi_zero_db = (antenna_pattern_df.iloc[:, 0].sort_index())

        antenna_angle_deg = np.abs(elevation_deg - 90.0)

        gain_db = np.interp(
            antenna_angle_deg,
            lhc_phi_zero_db.index.to_numpy(dtype=float),
            lhc_phi_zero_db.to_numpy(dtype=float),
        )

        field_gain = 10 ** (gain_db / 20.0)

        scalar_product = (
            x_elements[n] * X_g
            + y_elements[n] * Y_g
        ) / distance_3d[n]

        phase = (k * scalar_product+ beta[n])

        AF_complex += (
            amplitudes[n]
            * field_gain
            * np.exp(1j * phase)
        )

    # Normalize by total excitation amplitude
    AF_complex /= np.sum(amplitudes)

    # Field pattern
    AF_ground = np.abs(AF_complex)

    # Field -> power gain
    formation_gain_db = (10 * np.log10(np.square(AF_ground)*n_elements))

    return formation_gain_db


def power_flux_density_instrument(instrument, elevation_angle_ref, offset, scenario, logger):
    """Compute the power flux density for one transmitting instrument."""
    logger.debug(f"Calculating PFD for instrument ID {instrument.id}")

    ref_bandwidth = 4e3 # Fixed by ITU
    
    # Instrument parameters.        
    tx_power = 10*np.log10(instrument.param.transmitted_power)
    prf = 10*np.log10(instrument.param.PRF)
    tau = 10*np.log10(instrument.param.chirp_pulse_width)
    bandwidth = 10*np.log10(instrument.param.bandwidth)
    
    antenna_pattern_df = instrument.param.antenna_pattern_df
    
    # Max for each theta, with respect to phi.
    antenna_pattern_max = pd.DataFrame({'Max': antenna_pattern_df.max(axis=1)})

    # Geometry parameters.
    elevation_angle = elevation_angle_ref + offset
    altitude = scenario.orbit.altitude
    r_e = scenario.orbit.target_radius
    separation_angle = np.degrees(np.arcsin((r_e/(r_e + altitude)) * np.cos(np.radians(elevation_angle))))
    
    distance = (r_e + altitude) * np.cos(np.radians(separation_angle)) - r_e*np.sin(np.radians(elevation_angle))
    
    # Antenna gain interpolation (considering efficiency = 1).
    antenna_gain = np.interp(separation_angle, antenna_pattern_max.index, antenna_pattern_max.Max)
    
    # Mean power flux density calculation.
    pfd = tx_power + prf + tau - bandwidth + 10*np.log10(ref_bandwidth) + antenna_gain - 10*np.log10(4*np.pi*(distance**2))
        
    return pd.Series(data=pfd, index=elevation_angle_ref, name=instrument.id)        
