import numpy as np
from scipy.constants import speed_of_light as c

# Processing gains.
def range_gain(instrument):
    """Compute processing gain obtained with range compression."""
    return instrument.param.bandwidth * instrument.param.chirp_pulse_width

def foc_azimuth_gain(instrument, geometry):
    """Compute processing gain obtain with focusing: focused case."""
    wavelength = c / instrument.param.central_frequency
    gain = np.sqrt(2 * geometry.altitude * wavelength) * instrument.param.PRF / geometry.velocity
    return gain

def unfoc_azimuth_gain(instrument, geometry):
    """Compute processing gain obtain with focusing: unfocused case."""
    wavelength = c / instrument.param.central_frequency
    gain = np.sqrt(geometry.altitude * wavelength / 2) * instrument.param.PRF / geometry.velocity
    return gain