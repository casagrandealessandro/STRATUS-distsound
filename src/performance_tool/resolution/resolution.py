from scipy.constants import speed_of_light as c
import numpy as np

def instrument_resolutions(instrument, scenario):
    """Compute instrument resolution in range, along-track and across-track (pulse limited condition)."""
    instrument.logger.info('Computing instrument resolution')

    # Range resolution in vacuum.
    instrument.resolutions.range_res_vacuum, instrument.resolutions.range_res_windowed_vacuum = range_res(instrument)

    # Range resolution in the medium. 
    instrument.resolutions.range_res_medium, instrument.resolutions.range_res_windowed_medium = range_res(instrument, scenario.target[0].dielectric_permittivity)

    # Along track resolution.
    instrument.resolutions.along_res_focused = along_res_foc(instrument, scenario)
    instrument.resolutions.along_res_unfocused = along_res_unfoc(instrument, scenario)

    # Pulse-limited across-track resolution.
    instrument.resolutions.across_res_pl = across_pulse_limited(instrument, scenario)

def formation_resolutions(formation, scenario):
    formation.logger.info('Computing formation resolutions.')

    formation.resolutions.across_res = across_res(formation, scenario)

def range_res(instrument, dielectric_permittivity=1):
    """Compute range resolution."""
    range_res = c / (2*instrument.param.bandwidth*np.sqrt(dielectric_permittivity))
    range_res_windowed = range_res * instrument.param.windowing_factor
    return range_res, range_res_windowed

def along_res_foc(instrument, scenario):
    """Compute along-track resolution: focused case."""
    altitude = scenario.orbit.altitude
    wavelength = instrument.param.wavelength
    fresnel_diam = np.sqrt(2*altitude*wavelength)
    return wavelength*altitude / (2*fresnel_diam)

def along_res_unfoc(instrument, scenario):
    """Compute along-track resolution: unfocused case."""
    altitude = scenario.orbit.altitude
    wavelength = instrument.param.wavelength
    return np.sqrt(altitude * wavelength / 2)

def across_res(formation, scenario):
    """Compute across-track resolution for the whole formation."""
    if len(formation.tx) == 1 and len(formation.rx) == 1:
        return 2*np.sqrt(scenario.orbit.altitude * c / formation.tx[0].param.bandwidth)

    virtual_positions = []

    # Same wavelength for all the sensors.
    wavelength = formation.tx[0].param.wavelength
    
    for tx in formation.tx:
        for rx in formation.rx:
            x_virt = 0.5 * (tx.sensor_at[0] + rx.sensor_at[0])
            virtual_positions.append(x_virt)
    
    virtual_positions = np.array(sorted(virtual_positions))
    virtual_baseline = virtual_positions.max() - virtual_positions.min()

    across_resolution = 0.886 * scenario.orbit.altitude * wavelength / virtual_baseline       
    return across_resolution

def across_pulse_limited(instrument, scenario):
    """Compute across-track resolution: pulse limited condition."""
    bandwidth = instrument.param.bandwidth
    return 2*np.sqrt(scenario.orbit.altitude * c /bandwidth)
