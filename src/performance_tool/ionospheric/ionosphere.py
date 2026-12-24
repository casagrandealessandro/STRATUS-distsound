"""Ionosphere module."""

import ast
import pdb
import sys
from logging import LoggerAdapter
from time import time
from types import SimpleNamespace
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from scipy.constants import speed_of_light as c0

import performance_tool.ionospheric.ionoLib as ionoLib
from performance_tool.ionospheric.pyIGRF import mag_field_calc, year_fraction
from scipy.special import spence
import itertools
from performance_tool.ionospheric.NeQuick2.NeQuick2 import CallNeQuick2


class VerticalRegion:
    def __init__(self, nh=200, htop=400e3, hbot=200e3):
        self.nh = nh
        self.htop = htop
        self.hbot = hbot
        self.dh = (self.htop - self.hbot) / self.nh
        self.h = np.arange(self.nh) * self.dh + self.hbot


class Platform:
    def __init__(self, f0=45e6, rbw=10e6, rsf=10.2e6, hsat=500e3):
        self.f0 = f0
        self.rbw = rbw
        self.rsf = rsf
        self.hsat = hsat


class Ionosphere:
    """Ionosphere."""

    def __init__(self, iono, logger):
        tt = time()
        self.logger = logger
        self.iono = iono

        self.simulateIono = self.iono.simulate_iono

        if self.simulateIono:
            self.vert = VerticalRegion(
                nh=iono.number_height_samples,
                htop=iono.upper_height,
                hbot=iono.lower_height,
            )

            # --------------------------------------------------------------------------
            if self.iono.useChapman & self.iono.useNeQuick:
                raise ValueError("You can only do either Chapman or NeQuick")
            elif self.iono.useChapman or self.iono.useNeQuick:
                self.useChapman = self.iono.useChapman
                self.useNeQuick = iono.useNeQuick

            if self.useChapman:
                logger.info("Background ionosphere will be modelled with Chapman function.")
                self.hNe_max = self.iono.height_max_ionization
                self.VTEC = self.iono.vertical_TEC

                self.Neh = ionoLib.Chapman(hsat=500e3, hstep=1e3, hmax=self.hNe_max, TECU=self.VTEC).evalh(
                    self.vert.h
                )  # [e/m3]

                if self.iono.along_track_gradient > 0:
                    self.Neh2 = ionoLib.Chapman(
                        hsat=500e3, hstep=1e3, hmax=self.hNe_max, TECU=self.VTEC + self.iono.along_track_gradient
                    ).evalh(self.vert.h)  # [e/m3] increment it by the gradient in 1 km

            if self.useNeQuick:
                logger.info("Background ionosphere will be modelled with NeQuick2 function.")
                self.Neh = CallNeQuick2(
                    self.iono.target_location.latitude,
                    self.iono.target_location.longitude,
                    self.vert.hbot * 1e-3,
                    self.vert.htop * 1e-3,
                    self.iono.date.year,
                    self.iono.date.month,
                    self.iono.date.ut,
                    self.iono.NeQuick.sfu,
                    use_param="y",
                    param="F",
                    along_ray="y",
                ).evalh(self.vert.h)

                self.VTEC = np.sum(self.Neh * np.diff(self.vert.h)[0])

            # --------------------------------------------------------------------------

            if self.iono.use_geomagnetic_field:
                # To keep it simple, assume same geomagnetic field, eve if bistatic
                # I can do this because the satellites are very close to each other

                llhIono = np.empty((1, self.vert.nh, 3), "float32")
                llhIono[..., 0] = np.deg2rad(self.iono.target_location.longitude)
                llhIono[..., 1] = np.deg2rad(self.iono.target_location.latitude)
                llhIono[..., 2] = self.vert.h
                # llhIono[..., 2] = self.hNe_max

                self.B0_ned = (
                    mag_field_calc(
                        llhIono[:, :, 0],
                        llhIono[:, :, 1],
                        llhIono[:, :, 2] * 1e-3,
                        date=year_fraction(
                            self.iono.date.year,
                            self.iono.date.month,
                            self.iono.date.day,
                        ),
                    )
                    * 1e-9
                )  # NED -> T

            # --------------------------------------------------------------------------
            self.calculate_turbulent = self.iono.calculate_turbulent
            if self.calculate_turbulent:
                self.CkL = self.iono.CkL
                self.nu = self.iono.power_law_parameter
                self.l0 = self.iono.turbulent_lo
                self.a = self.iono.anisotropy_a
                self.b = self.iono.anisotropy_b

            self.logger.info("Time elapsed initializing ionospheric module: {:.3f} s".format(time() - tt))

        else:
            self.logger.info("Ionospheric performance values were skipped...")

    def run_instrument(self, instrument, output_folder):

        if self.simulateIono:
            tt = time()
            inst = instrument

            # Relevant polarization comnbinations
            # 1. Clean and split the tx and rx strings into lists
            tx_list = [x.strip().replace("'", "").replace('"', "") for x in inst.pol[1].split(",")]
            rx_list = [x.strip().replace("'", "").replace('"', "") for x in inst.pol[2].split(",")]
            self.pol_comb = [f"{tx}{rx}" for tx, rx in itertools.product(tx_list, rx_list)]

            self.logger.info("Ionospheric performance instrument {}".format(inst.id))

            # Create a location for the plots
            savefolder = output_folder.joinpath("ionosphere_values", "instrument_id{}".format(inst.id))
            savefolder.mkdir(parents=True, exist_ok=True)

            self.omega0 = 2 * np.pi * inst.param.central_frequency

            # Frequencies for dispersive calculations
            inst.performance.fr_vec = np.fft.fftfreq(100) * inst.param.bandwidth + inst.param.central_frequency

            # --------------------------------------------------------------------------------
            # Background TEC values

            fig, ax = plt.subplots()
            ax.set_title("Electron density profile. VTEC = {:.2f} TECU".format(self.VTEC * 1e-16))
            ax.plot(self.Neh, self.vert.h * 1e-3)
            ax.grid()
            ax.set_xlabel(r"Ne [$\mathrm{e}/\mathrm{m}^3$]")
            ax.set_ylabel(r"h [km]")
            fig.tight_layout()
            fig.savefig(savefolder.joinpath("electron_density_profile.png"))
            plt.close()

            self.Ne = np.ones((2, self.vert.nh), "float64")  # [down, up]
            self.Ne[0, :] = (self.Neh[::-1] / np.cos(inst.bistatic_angle)) if inst.tx else self.Neh[::-1]
            # Note that if this is the reference sensor, I set the bistatic angle = 0
            self.Ne[1, :] = self.Neh / np.cos(inst.bistatic_angle)

            if self.useChapman & (self.iono.along_track_gradient != 0):
                self.Ne2 = np.ones((2, self.vert.nh), "float64")  # [down, up]
                self.Ne2[0, :] = (self.Neh2[::-1] / np.cos(inst.bistatic_angle)) if inst.tx else self.Neh2[::-1]
                # Note that if this is the reference sensor, I set the bistatic angle = 0
                self.Ne2[1, :] = self.Neh2 / np.cos(inst.bistatic_angle)

            # --------------------------------------------------------------------------------
            # Calculate Bcos for FR
            Niter = 100

            if self.iono.use_geomagnetic_field:
                self.logger.debug("Reference sensor: {}".format(inst.isRef))
                self.logger.debug("Tx: {}".format(inst.tx))
                self.logger.debug("Rx: {}".format(inst.rx))
                if inst.isRef:
                    # If instrument is reference (middle), then nadir
                    kvec1 = np.array([0, 0, 1])  # NED
                    kvec2 = np.array([0, 0, -1])  # NED

                else:
                    # First calculate vector from satelite to target (in NED)
                    # ALERT: I don't have information of the orbit or velocity vector,
                    # I will ASSUME that ALONGTRACK is towards NORTH (ascending orbit)
                    # and ACROSSTRACK is towards EAST
                    kvec = np.array([-inst.sensor_at[1], -inst.sensor_at[0], inst.sensor_at[2]])
                    kvec /= np.linalg.norm(kvec)

                    # Then first see if instrument is transmitting

                    if inst.tx:  # MIMO
                        kvec1 = kvec.copy()
                    else:  # then, the transmitter is the reference sensor
                        kvec1 = np.array([0, 0, 1])  # NED

                    if inst.rx:
                        kvec2 = -kvec.copy()

                self.logger.debug("kvec1: {}".format(kvec1))
                self.logger.debug("kvec2: {}".format(kvec2))

                # Once all vector are in NED, I can calculate Bk
                Bk = np.ones((2, self.vert.nh), "float64")
                Bk[0, :] = np.einsum("ijk, k->ij", self.B0_ned[:, ::-1, :], kvec1)
                Bk[1, :] = np.einsum("ijk, k->ij", self.B0_ned, kvec2)

                Btot_aux = np.linalg.norm(self.B0_ned, axis=-1)

                self.Btot = np.ones((2, self.vert.nh), "float64")
                self.Btot[0, :] = Btot_aux[0, ::-1]
                self.Btot[1, :] = Btot_aux[0, ...]

                self.thetaB = np.arccos(Bk / self.Btot)

                # -------------------------------------------

                self.B0_ned_unc_val = np.empty((Niter, self.vert.nh, 3), "float32")
                self.B0_ned_unc_val[:, :, 0] = np.random.normal(0, self.iono.sigma_B_ned.N, Niter)[:, None]
                self.B0_ned_unc_val[:, :, 1] = np.random.normal(0, self.iono.sigma_B_ned.E, Niter)[:, None]
                self.B0_ned_unc_val[:, :, 2] = np.random.normal(0, self.iono.sigma_B_ned.D, Niter)[:, None]

                self.B0_ned_unc = self.B0_ned + self.B0_ned_unc_val
                Btot_aux_unc = np.linalg.norm(self.B0_ned_unc, axis=-1)

                Btot_unc = np.ones((Niter, 2, self.vert.nh), "float64")
                Btot_unc[:, 0, :] = Btot_aux_unc[:, ::-1]
                Btot_unc[:, 1, :] = Btot_aux_unc[:, ...]

                Bk_unc = np.ones((Niter, 2, self.vert.nh), "float64")
                Bk_unc[:, 0, :] = np.einsum("ijk, k->ij", self.B0_ned_unc[:, ::-1, :], kvec1)
                Bk_unc[:, 1, :] = np.einsum("ijk, k->ij", self.B0_ned_unc, kvec2)

                thetaB_unc = np.arccos(Bk_unc / Btot_unc)

            else:
                self.Btot = np.zeros((2, self.vert.nh), "float64")
                self.thetaB = np.zeros((2, self.vert.nh), "float64")

            # --------------------------------------------------------------------------------
            mu2 = self.__calculate_mu2__(omega0=np.atleast_1d(self.omega0), Btot=self.Btot, thetaB=self.thetaB)

            mu2_lo = self.__calculate_mu2__(
                omega0=2 * np.pi * np.atleast_1d(inst.param.central_frequency - inst.param.bandwidth / 2),
                Btot=self.Btot,
                thetaB=self.thetaB,
            )
            mu2_hi = self.__calculate_mu2__(
                omega0=2 * np.pi * np.atleast_1d(inst.param.central_frequency + inst.param.bandwidth / 2),
                Btot=self.Btot,
                thetaB=self.thetaB,
            )

            if inst.pol[0] == "linear":
                # Calculate group and phase velocity
                vg = ionoLib.group_velocity(mu2.mean(axis=0)).T  # Group velocity
                vp = ionoLib.phase_velocity(mu2.mean(axis=0)).T  # Phase velocity
                dt = ionoLib.time_delay(vg, self.vert.dh).sum(-1)[:, 0]

                self.logger.debug(f"One-way delay [down] : {dt[0]:.2e} s")
                self.logger.debug(f"One-way delay [up]   : {dt[1]:.2e} s")
                self.logger.debug(f"Bi-static delay      : {dt.sum():.2e} s")

                dl = c0 * dt

                self.logger.debug(f"One-way delay [down]  : {dl[0]:.2e} m")
                self.logger.debug(f"One-way delay [up]    : {dl[1]:.2e} m")
                self.logger.debug(f"Bi-static delay [up]  : {dl.sum():.2e} m")

                dphase = ionoLib.phase_advance(self.omega0, mu2, self.vert.dh).mean(0).sum(0)[0]

                self.logger.debug(f"One-way phase advance [down] : {np.rad2deg(dphase[0]):.2f} deg")
                self.logger.debug(f"One-way phase advance [up]   : {np.rad2deg(dphase[1]):.2f} deg")
                self.logger.debug(f"Bi-static phase advance [up] : {np.rad2deg(dphase.sum()):.2f} deg")

                # Calculate range defocusing

                vg_lo = ionoLib.group_velocity(mu2_lo.mean(axis=0)).T  # Group velocity
                vg_hi = ionoLib.group_velocity(mu2_hi.mean(axis=0)).T  # Group velocity

                dt_lo = ionoLib.time_delay(vg_lo, self.vert.dh).sum(-1).sum()
                dt_hi = ionoLib.time_delay(vg_hi, self.vert.dh).sum(-1).sum()
                inst.performance.dtau = dt_lo - dt_hi

                self.logger.debug(f"Pulse stretch : {inst.performance.dtau:.2e} s")

                # Calculate Farady rotation
                inst.performance.fr_down = (
                    np.pi
                    * inst.param.central_frequency
                    / c0
                    * np.sum(((1 - np.sqrt(mu2[0, :, 0, 0])) - (1 - np.sqrt(mu2[1, :, 0, 0]))) * self.vert.dh)
                )
                inst.performance.fr_up = (
                    np.pi
                    * inst.param.central_frequency
                    / c0
                    * np.sum(((1 - np.sqrt(mu2[0, :, 0, 1])) - (1 - np.sqrt(mu2[1, :, 0, 1]))) * self.vert.dh)
                )
                inst.performance.fr_total = inst.performance.fr_down + inst.performance.fr_up

                self.logger.debug(f"FR down   : {inst.performance.fr_down * 180 / np.pi:.2f} deg")
                self.logger.debug(f"FR up     : {inst.performance.fr_up * 180 / np.pi:.2f} deg")
                self.logger.debug(f"FR total  : {inst.performance.fr_total * 180 / np.pi:.2f} deg")

            elif inst.pol[0] == "circular":
                vg_rl = ionoLib.group_velocity(mu2)[0, ...]
                vg_lr = ionoLib.group_velocity(mu2)[1, ...]

                vp_rl = ionoLib.phase_velocity(mu2)[0, ...]
                vp_lr = ionoLib.phase_velocity(mu2)[1, ...]

                dt_rl = ionoLib.time_delay(vg_rl, self.vert.dh).sum(0)[0]
                dt_lr = ionoLib.time_delay(vg_lr, self.vert.dh).sum(0)[0]

                self.logger.debug(f"LR - One-way delay [down] : {dt_lr[0]:.2e} s")
                self.logger.debug(f"LR - One-way delay [up]   : {dt_lr[1]:.2e} s")
                self.logger.debug(f"LR - Bi-static delay      : {dt_lr.sum():.2e} s")

                self.logger.debug(f"RL - One-way delay [down] : {dt_rl} s")
                self.logger.debug(f"RL - One-way delay [up]   : {dt_rl[1]:.2e} s")
                self.logger.debug(f"RL - Bi-static delay      : {dt_rl.sum():.2e} s")

                dl_lr = c0 * dt_lr
                self.logger.debug(f"LR - One-way delay [down]  : {dl_lr[0]:.2e} m")
                self.logger.debug(f"LR - One-way delay [up]    : {dl_lr[1]:.2e} m")
                self.logger.debug(f"LR - Bi-static delay [up]  : {dl_lr.sum():.2e} m")

                dl_rl = c0 * dt_rl
                self.logger.debug(f"RL - One-way delay [down]  : {dl_rl[0]:.2e} m")
                self.logger.debug(f"RL - One-way delay [up]    : {dl_rl[1]:.2e} m")
                self.logger.debug(f"RL - Bi-static delay [up]  : {dl_rl.sum():.2e} m")

                dphase_rl = ionoLib.phase_advance(self.omega0, mu2, self.vert.dh)[0].sum(0)[0]
                dphase_lr = ionoLib.phase_advance(self.omega0, mu2, self.vert.dh)[1].sum(0)[0]

                self.logger.debug(f"LR - One-way phase advance [down] : {np.rad2deg(dphase_lr[0]):.2f} deg")
                self.logger.debug(f"LR - One-way phase advance [up]   : {np.rad2deg(dphase_lr[1]):.2f} deg")
                self.logger.debug(f"LR - Bi-static phase advance [up] : {np.rad2deg(dphase_lr.sum()):.2f} deg")

                self.logger.debug(f"RL - One-way phase advance [down] : {np.rad2deg(dphase_rl[0]):.2f} deg")
                self.logger.debug(f"RL - One-way phase advance [up]   : {np.rad2deg(dphase_rl[1]):.2f} deg")
                self.logger.debug(f"RL - Bi-static phase advance [up] : {np.rad2deg(dphase_rl.sum()):.2f} deg")

                # Calculate range defocusing
                vg_lo_rl = ionoLib.group_velocity(mu2_lo)[0, ...]  # Group velocity
                vg_lo_lr = ionoLib.group_velocity(mu2_lo)[1, ...]  # Group velocity

                vg_hi_rl = ionoLib.group_velocity(mu2_hi)[0, ...]  # Group velocity
                vg_hi_lr = ionoLib.group_velocity(mu2_hi)[0, ...]  # Group velocity

                dt_lo_rl = ionoLib.time_delay(vg_lo_lr, self.vert.dh).sum(0)[0].sum()
                dt_lo_lr = ionoLib.time_delay(vg_lo_rl, self.vert.dh).sum(0)[0].sum()

                dt_hi_rl = ionoLib.time_delay(vg_hi_lr, self.vert.dh).sum(0)[0].sum()
                dt_hi_lr = ionoLib.time_delay(vg_hi_rl, self.vert.dh).sum(0)[0].sum()

                inst.performance.dtau_lr = dt_lo_lr - dt_hi_lr
                inst.performance.dtau_rl = dt_lo_rl - dt_hi_rl

                self.logger.debug(f"LR - Pulse stretch : {inst.performance.dtau_lr:.2e} s")
                self.logger.debug(f"RL - Pulse stretch : {inst.performance.dtau_rl:.2e} s")
            else:
                raise ValueError("Wrong polarization")

            vsat = 7613
            wl = c0 / inst.param.central_frequency
            target_at = np.array([0, 0, 0])
            r0 = np.linalg.norm(target_at - inst.sensor_at)

            if self.useChapman:
                inst.performance.az_shift = ionoLib.azimuth_shift(
                    self.omega0,
                    self.Ne,
                    self.Ne2,
                    self.Btot,
                    self.thetaB,
                    self.vert.nh,
                    self.vert.dh,
                    vsat,
                    2 * vsat**2 / wl / r0,
                    self.hNe_max,
                    inst.param.altitude,
                )

            if self.calculate_turbulent:
                inst.performance.phase_variance = ionoLib.GenerateScintillation(
                    CkL=self.CkL,
                    nu=self.nu,
                    lo=self.l0,
                    wl=wl,
                    a=self.a,
                    b=self.b,
                    inc_angle=inst.bistatic_angle,
                ).calculate_theoretical_phase_variance(savename=savefolder.joinpath("turbulent_phase_psd.png"))

            # Calculate values across bandwidth
            mu2_disp = self.__calculate_mu2__(
                omega0=2 * np.pi * inst.performance.fr_vec, Btot=self.Btot, thetaB=self.thetaB
            )

            # Account for x-talk
            x_talk_amp_lin = 10 ** (inst.param.antenna_cross_polarization.amplitude / 20)
            x_talk_phase = inst.param.antenna_cross_polarization.phase
            x_talk = x_talk_amp_lin * np.cos(x_talk_phase) + 1j * x_talk_amp_lin * np.sin(x_talk_phase)

            if inst.pol[0] == "linear":
                vg_disp = ionoLib.group_velocity(mu2_disp.mean(axis=0))
                inst.performance.dt_disp = ionoLib.time_delay(vg_disp, self.vert.dh).sum(axis=0)

                inst.performance.dphase_disp = (
                    ionoLib.phase_advance(2 * np.pi * inst.performance.fr_vec[None, :, None], mu2_disp, self.vert.dh)
                    .mean(0)
                    .sum(axis=0)
                )

                inst.performance.fr_down_disp = (
                    np.pi
                    * inst.performance.fr_vec
                    / c0
                    * np.sum(
                        ((1 - np.sqrt(mu2_disp[0, :, :, 0])) - (1 - np.sqrt(mu2_disp[1, :, :, 0]))) * self.vert.dh,
                        axis=0,
                    )
                )
                inst.performance.fr_up_disp = (
                    np.pi
                    * inst.performance.fr_vec
                    / c0
                    * np.sum(
                        ((1 - np.sqrt(mu2_disp[0, :, :, 1])) - (1 - np.sqrt(mu2_disp[1, :, :, 1]))) * self.vert.dh,
                        axis=0,
                    )
                )
                inst.performance.fr_total_disp = inst.performance.fr_down_disp + inst.performance.fr_up_disp

                S = np.array([[1, 0], [0, 1]])  # [[HH, VH], [HV, VV]]

                match inst.pol[1]:
                    case "H,V":
                        tx = np.array([[1, 0], [0, 1]])
                    case "H":
                        tx = np.array([[1, 0], [0, 0]])
                    case "V":
                        tx = np.array([[0, 0], [0, 1]])

                S @= tx

                R_tx = np.array(
                    [
                        [np.cos(inst.performance.fr_down_disp), np.sin(inst.performance.fr_down_disp)],
                        [-np.sin(inst.performance.fr_down_disp), np.cos(inst.performance.fr_down_disp)],
                    ]
                ).transpose(2, 0, 1)
                R_rx = np.array(
                    [
                        [np.cos(inst.performance.fr_up_disp), np.sin(inst.performance.fr_up_disp)],
                        [-np.sin(inst.performance.fr_up_disp), np.cos(inst.performance.fr_up_disp)],
                    ]
                ).transpose(2, 0, 1)

                X = np.array([[1, x_talk], [x_talk, 1]])  # for the moment use the same in transmit and receive

                inst.performance.M_with_xtalk = X @ R_rx @ S @ R_tx @ X  # [[HH, VH], [HV, VV]]
                # -----------------------------------------------------
                # Uncertainty
                if self.iono.use_geomagnetic_field:
                    fr_down_disp = np.empty((Niter, 100), "float32")
                    fr_up_disp = np.empty((Niter, 100), "float32")
                    fr_total_disp = np.empty((Niter, 100), "float32")

                    for ii in range(Niter):
                        mu2_disp = self.__calculate_mu2__(
                            omega0=2 * np.pi * inst.performance.fr_vec,
                            Btot=Btot_unc[ii, ...],
                            thetaB=thetaB_unc[ii, ...],
                        )
                        vg_disp = ionoLib.group_velocity(mu2_disp.mean(axis=0))

                        fr_down_disp[ii, :] = (
                            -np.pi
                            * inst.performance.fr_vec
                            / c0
                            * np.sum(
                                ((1 - np.sqrt(mu2_disp[0, :, :, 0])) - (1 - np.sqrt(mu2_disp[1, :, :, 0])))
                                * self.vert.dh,
                                axis=0,
                            )
                        )
                        fr_up_disp[ii, :] = (
                            -np.pi
                            * inst.performance.fr_vec
                            / c0
                            * np.sum(
                                ((1 - np.sqrt(mu2_disp[0, :, :, 1])) - (1 - np.sqrt(mu2_disp[1, :, :, 1])))
                                * self.vert.dh,
                                axis=0,
                            )
                        )
                        fr_total_disp[ii, :] = fr_down_disp[ii, :] + fr_up_disp[ii, :]

                    fr_down_disp_std = np.std(fr_down_disp, axis=0)
                    fr_up_disp_std = np.std(fr_up_disp, axis=0)
                    fr_total_disp_std = np.std(fr_total_disp, axis=0)

            elif inst.pol[0] == "circular":
                vg_disp_lr = ionoLib.group_velocity(mu2_disp)[0, ...]
                vg_disp_rl = ionoLib.group_velocity(mu2_disp)[1, ...]

                inst.performance.dt_disp_lr = ionoLib.time_delay(vg_disp_lr, self.vert.dh).sum(axis=0)
                inst.performance.dt_disp_rl = ionoLib.time_delay(vg_disp_rl, self.vert.dh).sum(axis=0)

                inst.performance.dphase_disp_lr = ionoLib.phase_advance(
                    2 * np.pi * inst.performance.fr_vec[None, :, None], mu2_disp, self.vert.dh
                )[0].sum(axis=0)
                inst.performance.dphase_disp_rl = ionoLib.phase_advance(
                    2 * np.pi * inst.performance.fr_vec[None, :, None], mu2_disp, self.vert.dh
                )[1].sum(axis=0)

                S = np.zeros((len(inst.performance.fr_vec), 2, 2))
                S[:, 0, 1] = 1
                S[:, 1, 0] = 1

                match inst.pol[1]:
                    case "L,R":
                        tx = np.array([[1, 0], [0, 1]])
                    case "L":
                        tx = np.array([[1, 0], [0, 0]])
                    case "R":
                        tx = np.array([[0, 0], [0, 1]])

                S @= tx

                X = np.array([[1, x_talk], [x_talk, 1]])  # for the moment use the same in transmit and receive

                inst.performance.M_with_xtalk = X @ S @ X

            else:
                raise ValueError("Wrong polarization")
            # -----------------------------------------------------------------------------------------

            self.logger.info("Generating plots...")

            fig, ax = plt.subplots()

            ax.set_title("Dispersive time delay")
            if inst.pol[0] == "linear":
                ax.plot(
                    np.fft.fftshift(inst.performance.fr_vec) * 1e-6,
                    np.fft.fftshift(inst.performance.dt_disp, axes=0)[:, 0] * 1e6,
                    label="down",
                )
                ax.plot(
                    np.fft.fftshift(inst.performance.fr_vec) * 1e-6,
                    np.fft.fftshift(inst.performance.dt_disp, axes=0)[:, 1] * 1e6,
                    label="up",
                )
                ax.plot(
                    np.fft.fftshift(inst.performance.fr_vec) * 1e-6,
                    np.fft.fftshift(inst.performance.dt_disp.sum(axis=1), axes=0) * 1e6,
                    label="total",
                )

            elif inst.pol[0] == "circular":
                ax.plot(
                    np.fft.fftshift(inst.performance.fr_vec) * 1e-6,
                    np.fft.fftshift(inst.performance.dt_disp_lr, axes=0)[:, 0] * 1e6,
                    label="LR - down",
                )
                ax.plot(
                    np.fft.fftshift(inst.performance.fr_vec) * 1e-6,
                    np.fft.fftshift(inst.performance.dt_disp_lr, axes=0)[:, 1] * 1e6,
                    label="LR - up",
                )
                ax.plot(
                    np.fft.fftshift(inst.performance.fr_vec) * 1e-6,
                    np.fft.fftshift(inst.performance.dt_disp_lr.sum(axis=1), axes=0) * 1e6,
                    label="LR - total",
                )
                ax.plot(
                    np.fft.fftshift(inst.performance.fr_vec) * 1e-6,
                    np.fft.fftshift(inst.performance.dt_disp_rl, axes=0)[:, 0] * 1e6,
                    label="RL - down",
                )
                ax.plot(
                    np.fft.fftshift(inst.performance.fr_vec) * 1e-6,
                    np.fft.fftshift(inst.performance.dt_disp_rl, axes=0)[:, 1] * 1e6,
                    label="RL - up",
                )
                ax.plot(
                    np.fft.fftshift(inst.performance.fr_vec) * 1e-6,
                    np.fft.fftshift(inst.performance.dt_disp_rl.sum(axis=1), axes=0) * 1e6,
                    label="RL - total",
                )

            else:
                raise ValueError("Wrong polarization")

            ax.set_xlabel("f [MHz]")
            ax.set_ylabel(r"$\delta \mathrm{t}$ [$\mu \mathrm{s}$]")
            ax.grid()
            ax.legend()
            fig.tight_layout()
            fig.savefig(savefolder.joinpath("dispersive_time_delay.png"))

            # >>>>>>

            # fig, ax = plt.subplots()
            ax.clear()
            ax.set_title("Dispersive geolocation error - vacuum prop.")
            if inst.pol[0] == "linear":
                ax.plot(
                    np.fft.fftshift(inst.performance.fr_vec) * 1e-6,
                    np.fft.fftshift(inst.performance.dt_disp, axes=0)[:, 0] / 2 * c0,
                    label="down",
                )
                ax.plot(
                    np.fft.fftshift(inst.performance.fr_vec) * 1e-6,
                    np.fft.fftshift(inst.performance.dt_disp, axes=0)[:, 1] / 2 * c0,
                    label="up",
                )
                ax.plot(
                    np.fft.fftshift(inst.performance.fr_vec) * 1e-6,
                    np.fft.fftshift(inst.performance.dt_disp.sum(axis=1), axes=0) / 2 * c0,
                    label="total",
                )
            elif inst.pol[0] == "circular":
                ax.plot(
                    np.fft.fftshift(inst.performance.fr_vec) * 1e-6,
                    np.fft.fftshift(inst.performance.dt_disp_lr, axes=0)[:, 0] / 2 * c0,
                    label="LR - down",
                )
                ax.plot(
                    np.fft.fftshift(inst.performance.fr_vec) * 1e-6,
                    np.fft.fftshift(inst.performance.dt_disp_lr, axes=0)[:, 1] / 2 * c0,
                    label="LR - up",
                )
                ax.plot(
                    np.fft.fftshift(inst.performance.fr_vec) * 1e-6,
                    np.fft.fftshift(inst.performance.dt_disp_lr.sum(axis=1), axes=0) / 2 * c0,
                    label="LR - total",
                )

                ax.plot(
                    np.fft.fftshift(inst.performance.fr_vec) * 1e-6,
                    np.fft.fftshift(inst.performance.dt_disp_rl, axes=0)[:, 0] / 2 * c0,
                    label="RL - down",
                )
                ax.plot(
                    np.fft.fftshift(inst.performance.fr_vec) * 1e-6,
                    np.fft.fftshift(inst.performance.dt_disp_rl, axes=0)[:, 1] / 2 * c0,
                    label="RL - up",
                )
                ax.plot(
                    np.fft.fftshift(inst.performance.fr_vec) * 1e-6,
                    np.fft.fftshift(inst.performance.dt_disp_rl.sum(axis=1), axes=0) / 2 * c0,
                    label="RL - total",
                )

            else:
                raise ValueError("Wrong polarization")

            ax.set_xlabel("f [MHz]")
            ax.set_ylabel(r"$\delta \mathrm{z}$ [m]")
            ax.grid()
            ax.legend()
            fig.tight_layout()
            fig.savefig(savefolder.joinpath("dispersive_geolocation.png"))
            # >>>>>>

            # fig, ax = plt.subplots()
            ax.clear()
            ax.set_title("Dispersive phase advance")
            if inst.pol[0] == "linear":
                ax.plot(
                    np.fft.fftshift(inst.performance.fr_vec) * 1e-6,
                    np.fft.fftshift(inst.performance.dphase_disp[:, 0] * 180 / np.pi),
                    label="down",
                )
                ax.plot(
                    np.fft.fftshift(inst.performance.fr_vec) * 1e-6,
                    np.fft.fftshift(inst.performance.dphase_disp[:, 1] * 180 / np.pi),
                    label="up",
                )
                ax.plot(
                    np.fft.fftshift(inst.performance.fr_vec) * 1e-6,
                    np.fft.fftshift(inst.performance.dphase_disp.sum(axis=1) * 180 / np.pi),
                    label="total",
                )
            elif inst.pol[0] == "circular":
                ax.plot(
                    np.fft.fftshift(inst.performance.fr_vec) * 1e-6,
                    np.fft.fftshift(inst.performance.dphase_disp_lr[:, 0] * 180 / np.pi),
                    label="LR - down",
                )
                ax.plot(
                    np.fft.fftshift(inst.performance.fr_vec) * 1e-6,
                    np.fft.fftshift(inst.performance.dphase_disp_lr[:, 1] * 180 / np.pi),
                    label="LR - up",
                )
                ax.plot(
                    np.fft.fftshift(inst.performance.fr_vec) * 1e-6,
                    np.fft.fftshift(inst.performance.dphase_disp_lr.sum(axis=1) * 180 / np.pi),
                    label="LR - total",
                )
                ax.plot(
                    np.fft.fftshift(inst.performance.fr_vec) * 1e-6,
                    np.fft.fftshift(inst.performance.dphase_disp_rl[:, 0] * 180 / np.pi),
                    label="RL - down",
                )
                ax.plot(
                    np.fft.fftshift(inst.performance.fr_vec) * 1e-6,
                    np.fft.fftshift(inst.performance.dphase_disp_rl[:, 1] * 180 / np.pi),
                    label="RL - up",
                )
                ax.plot(
                    np.fft.fftshift(inst.performance.fr_vec) * 1e-6,
                    np.fft.fftshift(inst.performance.dphase_disp_rl.sum(axis=1) * 180 / np.pi),
                    label="RL - total",
                )

            else:
                raise ValueError("Wrong polarization")

            ax.set_xlabel("f [MHz]")
            ax.set_ylabel(r"$\phi$ [$\deg$]")
            ax.grid()
            ax.legend()
            fig.tight_layout()
            fig.savefig(savefolder.joinpath("dispersive_phase_advance.png"))

            # >>>>>>

            # fig, ax = plt.subplots()
            if inst.pol[0] == "linear":
                ax.clear()
                ax.set_title("Dispersive Faraday rotation")
                ax.plot(
                    np.fft.fftshift(inst.performance.fr_vec) * 1e-6,
                    np.fft.fftshift(inst.performance.fr_down_disp * 180 / np.pi),
                    label="down",
                    color="tab:blue",
                )
                if self.iono.use_geomagnetic_field:
                    ax.fill_between(
                        np.fft.fftshift(inst.performance.fr_vec) * 1e-6,
                        np.subtract(
                            np.fft.fftshift(inst.performance.fr_down_disp * 180 / np.pi),
                            np.fft.fftshift(fr_down_disp_std * 180 / np.pi),
                        ),
                        np.add(
                            np.fft.fftshift(inst.performance.fr_down_disp * 180 / np.pi),
                            np.fft.fftshift(fr_down_disp_std * 180 / np.pi),
                        ),
                        alpha=0.2,
                        color="tab:blue",
                    )

                ax.plot(
                    np.fft.fftshift(inst.performance.fr_vec) * 1e-6,
                    np.fft.fftshift(inst.performance.fr_up_disp * 180 / np.pi),
                    label="up",
                    color="tab:orange",
                )
                if self.iono.use_geomagnetic_field:
                    ax.fill_between(
                        np.fft.fftshift(inst.performance.fr_vec) * 1e-6,
                        np.subtract(
                            np.fft.fftshift(inst.performance.fr_up_disp * 180 / np.pi),
                            np.fft.fftshift(fr_up_disp_std * 180 / np.pi),
                        ),
                        np.add(
                            np.fft.fftshift(inst.performance.fr_up_disp * 180 / np.pi),
                            np.fft.fftshift(fr_up_disp_std * 180 / np.pi),
                        ),
                        alpha=0.2,
                        color="tab:orange",
                    )

                ax.plot(
                    np.fft.fftshift(inst.performance.fr_vec) * 1e-6,
                    np.fft.fftshift(inst.performance.fr_total_disp * 180 / np.pi),
                    label="total",
                    color="tab:green",
                )
                if self.iono.use_geomagnetic_field:
                    ax.fill_between(
                        np.fft.fftshift(inst.performance.fr_vec) * 1e-6,
                        np.subtract(
                            np.fft.fftshift(inst.performance.fr_total_disp * 180 / np.pi),
                            np.fft.fftshift(fr_total_disp_std * 180 / np.pi),
                        ),
                        np.add(
                            np.fft.fftshift(inst.performance.fr_total_disp * 180 / np.pi),
                            np.fft.fftshift(fr_total_disp_std * 180 / np.pi),
                        ),
                        alpha=0.2,
                        color="tab:green",
                    )

                ax.set_xlabel("f [MHz]")
                ax.set_ylabel(r"$\Omega$ [$\deg$]")
                ax.grid()
                ax.legend()
                fig.tight_layout()
                fig.savefig(savefolder.joinpath("dispersive_faraday_rotation.png"))

            # >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>
            ax.clear()

            pairs = list(itertools.product(inst.pol[2].split(","), inst.pol[1].split(",")))
            ax.set_title(r"Dispersive $\left[ M_{ij} \right]$")
            target_pair = ("H", "H") if inst.pol[0] == "linear" else ("L", "L")
            if any(pair == target_pair for pair in pairs):
                ax.plot(
                    np.fft.fftshift(inst.performance.fr_vec) * 1e-6,
                    np.fft.fftshift(inst.performance.M_with_xtalk[:, 0, 0].real),
                    label="hh" if inst.pol[0] == "linear" else "ll",
                )
            # pairs = itertools.product(inst.pol[2].split(","), inst.pol[1].split(","))
            target_pair = ("H", "V") if inst.pol[0] == "linear" else ("R", "L")
            if any(pair == target_pair for pair in pairs):
                ax.plot(
                    np.fft.fftshift(inst.performance.fr_vec) * 1e-6,
                    np.fft.fftshift(inst.performance.M_with_xtalk[:, 1, 0].real),
                    label="hv" if inst.pol[0] == "linear" else "lr",
                )
            # pairs = itertools.product(inst.pol[2].split(","), inst.pol[1].split(","))
            target_pair = ("V", "H") if inst.pol[0] == "linear" else ("L", "R")
            if any(pair == target_pair for pair in pairs):
                ax.plot(
                    np.fft.fftshift(inst.performance.fr_vec) * 1e-6,
                    np.fft.fftshift(inst.performance.M_with_xtalk[:, 0, 1].real),
                    label="vh" if inst.pol[0] == "linear" else "rl",
                )
            # pairs = itertools.product(inst.pol[2].split(","), inst.pol[1].split(","))
            target_pair = ("V", "V") if inst.pol[0] == "linear" else ("R", "R")
            if any(pair == target_pair for pair in pairs):
                ax.plot(
                    np.fft.fftshift(inst.performance.fr_vec) * 1e-6,
                    np.fft.fftshift(inst.performance.M_with_xtalk[:, 1, 1].real),
                    label="vv" if inst.pol[0] == "linear" else "rr",
                )
            ax.set_xlabel("f [MHz]")
            ax.set_ylabel(r"$E_{ij}$")
            ax.grid()
            ax.legend()
            fig.tight_layout()
            fig.savefig(savefolder.joinpath("dispersive_components.png"))

            plt.close()
            # >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>

            self.logger.info("Entering mitigation performance...")
            self.logger.info("Range autofocus")

            poly_coeff = np.array([0.39271807, 1.57116857, 1.32060073, 0.14465915])
            aux = -1 + 0.2 * self.VTEC

            bias_TECU_to_remove = poly_coeff[0] + poly_coeff[1] * aux + poly_coeff[2] * aux**2 + poly_coeff[3] * aux**3

            Zeta = 40.31
            fup = inst.param.central_frequency - inst.param.bandwidth
            fdown = inst.param.central_frequency + inst.param.bandwidth
            b = inst.param.bandwidth / 2
            gamma = self.iono.range_autofocus.gamma
            N = self.iono.range_autofocus.N

            # Bamler: Accuracy of Differential Shift Estimation by Correlation and Split-Bandwidth Interferometry
            # for Wideband and Delta-k SAR Systems
            sigma_resol_elements_AF = (
                1
                / 2
                * inst.param.bandwidth
                / (inst.param.bandwidth - b)
                * np.sqrt(inst.param.bandwidth / b)
                * 1
                / np.sqrt(N)
                * np.sqrt(1 - gamma**2)
                / (np.pi * gamma)
            )

            # BAmler: Interferometric Stereo Radargrammetry: Absolute Height Determination from
            # ERS-ENVISAT Interferograms
            sigma_px = sigma_resol_elements_AF * (inst.param.sampling_frequency / inst.param.bandwidth) ** (3 / 2)

            sigma_dl = sigma_px / inst.param.sampling_frequency * c0 / 2  # [m]
            inst.performance.sigma_TECU_AF = sigma_dl / (Zeta * (1 / fup**2 - 1 / fdown**2))

            # Now transform this into phase
            sigma_phase_AF = (
                4 * np.pi / c0 / inst.performance.fr_vec * Zeta * inst.performance.sigma_TECU_AF
            )  # approximately

            self.logger.debug("sigma_phase_AF [rad]: {}".format(sigma_phase_AF))

            ax.clear()
            ax.set_title(r"Recovered phase from range autofocus")

            if inst.pol[0] == "linear":
                ax.plot(
                    np.fft.fftshift(inst.performance.fr_vec) * 1e-6,
                    np.fft.fftshift(inst.performance.dphase_disp.sum(axis=1) * 180 / np.pi),
                    label="total",
                )
                ax.fill_between(
                    np.fft.fftshift(inst.performance.fr_vec) * 1e-6,
                    np.subtract(
                        np.fft.fftshift(inst.performance.dphase_disp.sum(axis=1) * 180 / np.pi),
                        np.fft.fftshift(sigma_phase_AF * 180 / np.pi),
                    ),
                    np.add(
                        np.fft.fftshift(inst.performance.dphase_disp.sum(axis=1) * 180 / np.pi),
                        np.fft.fftshift(sigma_phase_AF * 180 / np.pi),
                    ),
                    alpha=0.2,
                    color="tab:blue",
                )

            elif inst.pol[0] == "circular":
                ax.plot(
                    np.fft.fftshift(inst.performance.fr_vec) * 1e-6,
                    np.fft.fftshift(inst.performance.dphase_disp_lr.sum(axis=1) * 180 / np.pi),
                    label="LR - total",
                    color="tab:blue",
                )
                ax.fill_between(
                    np.fft.fftshift(inst.performance.fr_vec) * 1e-6,
                    np.subtract(
                        np.fft.fftshift(inst.performance.dphase_disp_lr.sum(axis=1) * 180 / np.pi),
                        np.fft.fftshift(sigma_phase_AF * 180 / np.pi),
                    ),
                    np.add(
                        np.fft.fftshift(inst.performance.dphase_disp_lr.sum(axis=1) * 180 / np.pi),
                        np.fft.fftshift(sigma_phase_AF * 180 / np.pi),
                    ),
                    alpha=0.2,
                    color="tab:blue",
                )

                ax.plot(
                    np.fft.fftshift(inst.performance.fr_vec) * 1e-6,
                    np.fft.fftshift(inst.performance.dphase_disp_rl.sum(axis=1) * 180 / np.pi),
                    label="RL - total",
                    color="tab:orange",
                )
                ax.fill_between(
                    np.fft.fftshift(inst.performance.fr_vec) * 1e-6,
                    np.subtract(
                        np.fft.fftshift(inst.performance.dphase_disp_rl.sum(axis=1) * 180 / np.pi),
                        np.fft.fftshift(sigma_phase_AF * 180 / np.pi),
                    ),
                    np.add(
                        np.fft.fftshift(inst.performance.dphase_disp_rl.sum(axis=1) * 180 / np.pi),
                        np.fft.fftshift(sigma_phase_AF * 180 / np.pi),
                    ),
                    alpha=0.2,
                    color="tab:orange",
                )
            else:
                raise ValueError("Wrong polarization")

            ax.set_xlabel("f [MHz]")
            ax.set_ylabel(r"$\phi$ [$\deg$]")
            ax.grid()
            ax.legend()
            fig.tight_layout()
            fig.savefig(savefolder.joinpath("recovered_phase_range_autofocus.png"))

            plt.close()

            self.logger.info("Faraday rotation")
            SNR = 10 ** (self.iono.faraday_rotation.SNR / 10)
            gamma = SNR / (1 + SNR)

            self.logger.debug("SNR fr [-]: {}".format(SNR))
            self.logger.debug("gamma fr [-]: {}".format(gamma))

            sigma2_fr = (
                1 / 16 * (np.pi**2 / 3 - np.pi * np.arcsin(gamma) + (np.arcsin(gamma)) ** 2 - spence(1 - gamma**2) / 2)
            )
            inst.performance.sigma_fr = np.sqrt(sigma2_fr)

            self.logger.debug("sigma_fr [rad]: {}".format(inst.performance.sigma_fr))

            self.logger.info("Time elapsed: {:.3f} s".format(time() - tt))

    def __calculate_mu2__(self, omega0, Btot, thetaB):
        mu2 = np.empty((2, self.vert.nh, len(omega0), 2), "float64")  # 2 refractive indexes, all positions, 2 Ne

        modes = ["tx", "rx"]

        if self.iono.use_geomagnetic_field:
            for ii, mode in enumerate(modes):
                mu2[..., ii] = ionoLib.calculate_mu2(
                    omega0,
                    np.atleast_3d(self.Ne[ii, :]),
                    Btot[ii, :],
                    thetaB[ii, :],
                    mode,
                )[:, 0, :, :]
        else:
            for ii, mode in enumerate(modes):
                mu2[..., ii] = ionoLib.calculate_mu2(
                    omega0,
                    np.atleast_3d(self.Ne[ii, :]),
                    np.zeros(self.vert.nh, "float64"),
                    np.zeros(self.vert.nh, "float64"),
                    mode,
                )[:, 0, :, :]
        return mu2

    @staticmethod
    def print_separator():
        print("-------------------------------------------")

    @staticmethod
    def print_perf_value(valname, val, unit, **kwargs):
        scinot = kwargs.get("scinot", False)
        if not scinot:
            print("{} : {:.2f} [{}]".format(valname, val, unit))
        else:
            print("{} : {:.2E} [{}]".format(valname, val, unit))

    @staticmethod
    def exit_program(msg=None):
        if msg is not None:
            print(msg)
        sys.exit(0)
