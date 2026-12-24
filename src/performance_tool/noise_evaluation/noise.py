"""Noise module."""

import numpy as np
from scipy.constants import Boltzmann as k_b
import performance_tool.noise_evaluation.received_metrics as received_metrics
from itertools import pairwise

class Noise:
    def __init__(self, config, logger):
        """Initialize the noise evaluator with the configuration and logger."""
        self.logger = logger
        self.noise = config.noise
        self.error_sources = config.error_sources

    def noise_power_correlated(self, formation):
        """Compute the correlated noise power for the whole formation."""
        self.logger.info('Computing correlated noise power.')
        n_rx = len(formation.rx)

        inst_noise = 0
        tot_temp = self.noise.noise_temperature + self.noise.rfi_temperature

        for inst in formation.rx:
            inst_noise += inst.param.bandwidth * (10** (inst.param.noise_figure / 10))

        noise_power = n_rx * k_b * tot_temp * inst_noise
        formation.performance.noise_power_corr = noise_power
        formation.performance.noise_power_corr_dB = 10 * np.log10(noise_power)

    def noise_power_uncorrelated(self, formation):
        """Compute the uncorrelated noise power for the whole formation."""
        self.logger.info('Computing uncorrelated noise power.')
        n_rx = len(formation.rx)

        inst_noise = 0
        tot_temp = self.noise.noise_temperature + self.noise.rfi_temperature

        for inst in formation.rx:
            inst_noise += inst.param.bandwidth * (10** (inst.param.noise_figure / 10))

        noise_power = k_b * tot_temp * inst_noise
        formation.performance.noise_power_uncorr = noise_power
        formation.performance.noise_power_uncorr_dB = 10 * np.log10(noise_power)

    def run_received_metrics(self, formation, scenario):
        """Compute propagation, received power, noise, and SNR metrics for the scenario."""
        self.logger.info('Starting received-power and SNR evaluation.')

        scenario.propagation_properties(formation.tx[0].param.central_frequency)

        # Compute surface power.
        received_metrics.surface_power(formation, scenario.target[0], scenario, self.logger)

        # Compute noise.
        self.noise_power_correlated(formation)
        self.noise_power_uncorrelated(formation)

        self.logger.info('Computing surface SNR values for all processing modes.')
        received_metrics.snr(formation, scenario.target[0], self.logger, 'focused_correlated')
        received_metrics.snr(formation, scenario.target[0], self.logger, "focused_uncorrelated")
        received_metrics.snr(formation, scenario.target[0], self.logger, "unfocused_correlated")
        received_metrics.snr(formation, scenario.target[0], self.logger, "unfocused_uncorrelated")

        if len(scenario.target) > 1:
            self.logger.info('Computing subsurface powers and SNR values.')
            for layer1, layer2 in pairwise(scenario.target):
                received_metrics.subsurface_power(formation, scenario, layer1, layer2, self.logger)

                received_metrics.snr_subsurface(layer1, layer2, self.logger, "focused_correlated")
                received_metrics.snr_subsurface(layer1, layer2, self.logger, "unfocused_correlated")
                received_metrics.snr_subsurface(layer1, layer2, self.logger, "focused_uncorrelated")
                received_metrics.snr_subsurface(layer1, layer2, self.logger, "unfocused_uncorrelated")

                received_metrics.max_penetration(formation, layer1, layer2, self.logger, "focused_correlated")
                received_metrics.max_penetration(formation, layer1, layer2, self.logger, "unfocused_correlated")
                received_metrics.max_penetration(formation, layer1, layer2, self.logger, "focused_uncorrelated")
                received_metrics.max_penetration(formation, layer1, layer2, self.logger, "unfocused_uncorrelated")
