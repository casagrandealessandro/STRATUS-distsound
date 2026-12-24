from performance_tool.db import DBAttrs, DBNamespace
import numpy as np
from scipy.constants import speed_of_light as c

class Scenario(DBAttrs):
    def __init__(self, config, logger):
        """Build the scenario from the XML configuration and initialize layer depths."""
        self.logger = logger
        self.name = config.name
        self.description = config.description

        self.target = []
        total_depth = 0.0

        for element in config.target.layer:
            layer = Layer(element)
            layer.depth = total_depth
            total_depth += layer.thickness
            self.target.append(layer)

        self.max_depth = total_depth
        self.surface_type = "flat" if self.target[0].rms_slope == 0 else "rough"
        self.logger.info(f'Surface condition in the scenario: {self.surface_type}')

        self.orbit = Geometry(config.orbit)

    def propagation_properties(self, central_frequency):
        """Compute reflection, transmission, and attenuation properties for each layer."""
        wavelength = c / central_frequency

        for index, layer in enumerate(self.target):
            previous_layer = self.target[index - 1] if index else None
            previous_permittivity = previous_layer.dielectric_permittivity if previous_layer else 1

            layer.reflectivity = reflectivity(previous_permittivity, layer.dielectric_permittivity)
            layer.reflectivity_dB = 10 * np.log10(layer.reflectivity)
            interface_transmittivity = (1 - layer.reflectivity) ** 2
            layer.transmittivity = (
                interface_transmittivity
                if previous_layer is None
                else previous_layer.transmittivity * interface_transmittivity
            )

            layer_attenuation = np.exp(-4 * layer.alpha / wavelength * layer.thickness)
            layer.attenuation = (
                layer_attenuation
                if previous_layer is None
                else previous_layer.attenuation * layer_attenuation
            )
            layer.attenuation_dB = 10 * np.log10(layer.attenuation)

class Geometry(DBAttrs):
    def __init__(self, geom):
        """Store the orbit geometry parameters used throughout the simulation."""
        self.altitude = int(geom.altitude)
        self.velocity = geom.velocity
        self.target_radius = geom.target_radius

class Layer(DBAttrs):
    def __init__(self, layer):
        """Create a stratified target layer from the scenario XML definition."""
        self.name = layer.name
        self.index = layer.index
        self.dielectric_permittivity = layer.dielectric_permittivity
        self.loss_tangent = layer.loss_tangent
        self.thickness = layer.thickness
        self.rms_height = layer.rms_height
        self.rms_slope = layer.rms_slope

        # Compute additional parameters.
        self.coh_loss = self.coherence_loss()
        self.alpha = self.attenuation_constant()

        # Layer performance.
        self.performance = DBNamespace()

    def coherence_loss(self):
        """Return the coherence loss due to the surface slope variance."""
        rms_slope = self.rms_slope
        loss = np.exp(-((4 * np.pi * rms_slope) ** 2))
        return loss

    def attenuation_constant(self):  # without instrument dependance
        """Compute the attenuation constant for the dielectric layer."""
        alpha = 2 * np.pi * np.sqrt(self.dielectric_permittivity / 2) * np.sqrt(np.sqrt(1 + (self.loss_tangent**2)) - 1)
        return alpha

def reflectivity(layer1, layer2):
    """Return the interface reflectivity between two dielectric media."""
    return (np.sqrt(layer2) - np.sqrt(layer1)) ** 2 / (np.sqrt(layer2) + np.sqrt(layer1)) ** 2

