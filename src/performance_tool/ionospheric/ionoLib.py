import pdb

import matplotlib.pyplot as plt
import numpy as np
from scipy import constants as cons
from scipy.constants import e, epsilon_0, m_e
from scipy.constants import speed_of_light as c0
from scipy.special import gamma

re = cons.physical_constants["classical electron radius"][0]


def calculate_mu2(omega0: np.ndarray, Ne: np.ndarray, Btot: np.ndarray, thetaB: np.ndarray, mode: str) -> np.ndarray:
    """Calculate mu2 accounting for gomagnetic field
        Eq. 2.77 in Ionospheric Radio Propagation, Davies.
    Args:
        omega0 (np.ndarray): angular frequency
        Ne (np.ndarray): electron density (e/m3)
        Btot (np.ndarray): Total geomagnetic field
        thetaB (np.ndarray): projection angle onto look direction

    Returns:
        np.ndarray: _description_
    """

    omega0 = np.atleast_1d(omega0)
    Ne = np.atleast_2d(Ne)

    # Calculate refractive index
    X = Ne * e**2 / (epsilon_0 * m_e * omega0[..., :] ** 2)
    BL = np.atleast_2d(Btot * np.cos(thetaB))
    BT = np.atleast_2d(Btot * np.sin(thetaB))

    YL = e / m_e * BL[..., None] / omega0[..., :]  # YL = e * BL / m_e / omega0
    YT = e / m_e * BT[..., None] / omega0[..., :]  # YT = e * BT / m_e / omega0

    # AppletonHartree =  [1 - (2 * X * (1 - X) ) / (2 * (1 - X) - YT**2 + np.sqrt(YT**4 + 4 * (1 - X)**2 * YL**2 )),
    #                     1 - (2 * X * (1 - X) ) / (2 * (1 - X) - YT**2 - np.sqrt(YT**4 + 4 * (1 - X)**2 * YL**2 ))] # [0] positive, Left / [1] negative, right

    C1 = 2 * (1 - X)
    YT2 = YT * YT
    YT4 = YT2 * YT2
    YL2 = YL * YL
    C2 = np.sqrt(YT4 + 4 * (1 - X) ** 2 * YL2)
    C3 = C1 - YT2

    if mode == "rx":
        signs1 = np.ones_like(C3)
        if np.any(np.cos(thetaB) < 0):
            signs1[np.where(BL < 0)] *= -1

        signs2 = -np.ones_like(C3)
        if np.any(np.cos(thetaB) < 0):
            signs2[np.where(BL < 0)] *= -1

    elif mode == "tx":
        signs1 = -np.ones_like(C3)
        if np.any(np.cos(thetaB) < 0):
            signs1[np.where(BL < 0)] *= -1

        signs2 = np.ones_like(C3)
        if np.any(np.cos(thetaB) < 0):
            signs2[np.where(BL < 0)] *= -1

    else:
        print("wrong mode")

    return np.stack(
        (1 - (X * C1) / (C3 + signs1 * C2), 1 - (X * C1) / (C3 + signs2 * C2)), axis=0
    )  # [0] positive, Left / [1] negative, right


class Chapman:
    def __init__(self, hsat: float, hstep: float, hmax: float, TECU: float):
        """_summary_

        Args:
            hsat (float): satellite height
            hstep (float): sampling step
            hmax (float): height of maximum ionization
            TECU (float): target TECU
        """
        self.__create_prof__(hsat, hstep, hmax, TECU)

    def evalh(self, h: float) -> float:
        """Interpolate electron sendity value at a given height

        Args:
            h (float): Height at which to evaluate the electron density[m]

        Returns:
            float: Ne at h [e/m3]
        """
        return np.interp(h, self.z_prof, self.Neh)

    def __create_prof__(self, hsat: float, hstep: float, hmax: float, TECU: float):
        """
        Create Chapman profile

        Args:
            hsat (float): satellite height
            hstep (float): sampling step
            hmax (float): height of maximum ionization
            TECU (float): target TECU
        """

        H = 10e3  # scale height (approx 10 km on ground)

        self.z_prof = np.arange(int(hsat / hstep)) * hstep

        Zeta = (self.z_prof - hmax) / H
        # Zeta2 = (z - zm) / H - np.log(1/cos_chi)

        N = np.exp(0.5 * (1 - Zeta - np.exp(-Zeta)))
        # N2 = np.exp(0.5 * (1 - Zeta2 - np.exp(- Zeta2)))

        TEC_init = np.sum(N * hstep)

        fac = TECU * 1e16 / TEC_init

        self.Neh = N * fac


def group_velocity(mu2: np.ndarray) -> np.ndarray:
    """Calcualte group velocity

    Args:
        mu2 (np.ndarray): refractive index squared

    Returns:
        np.ndarray: m/s
    """

    return c0 * np.sqrt(mu2)


def time_delay(vg: np.ndarray, dz: float) -> np.ndarray:
    """_summary_

    Args:
        vg (float): group velocities [m/s]
        dz (np.ndarray): traveled space [m]

    Returns:
        np.ndarray: group delay [s]
    """
    return dz * (1 / vg - 1 / c0)


def phase_advance(omega, mu2, dz):

    # return omega / c0 * (np.sqrt(mu2.mean(axis=0)) - 1).real * dz
    return omega / c0 * (np.sqrt(mu2) - 1).real * dz


def phase_velocity(mu2: np.ndarray) -> np.ndarray:
    """_summary_

    Args:
        mu2 (np.ndarray): refractive index squared

    Returns:
        np.ndarray: m/4
    """

    return c0 / np.sqrt(mu2)


def azimuth_shift(omega0, Ne1, Ne2, Btot, thetaB, nh, dh, vsat, kr, hNemax, hsat):
    # kr: adatp for bistatic Doppler rate
    # Approximated... might need to check for precise in bistatic

    t_int = 1 / vsat * 1e3
    omega0 = np.atleast_1d(omega0)
    vhiono = vsat * hNemax / hsat

    mu2_2 = np.empty((2, nh, len(omega0), 2), "float64")  # 2 refractive indexes, all positions, 2 Ne
    mu2_1 = np.empty((2, nh, len(omega0), 2), "float64")  # 2 refractive indexes, all positions, 2 Ne

    modes = ["tx", "rx"]

    for ii, mode in enumerate(modes):
        mu2_2[..., ii] = calculate_mu2(
            omega0,
            np.atleast_3d(Ne2[ii, :]),
            np.zeros_like(Btot)[ii, :],
            np.zeros_like(thetaB)[ii, :],
            mode,
        )[:, 0, :, :]

        mu2_1[..., ii] = calculate_mu2(
            omega0,
            np.atleast_3d(Ne1[ii, :]),
            np.zeros_like(Btot)[ii, :],
            np.zeros_like(thetaB)[ii, :],
            mode,
        )[:, 0, :, :]

    phase2 = phase_advance(omega0, mu2_2, dh).mean(0).sum(axis=0)[0, :]
    phase1 = phase_advance(omega0, mu2_1, dh).mean(0).sum(axis=0)[0, :]

    dphi = phase2 - phase1
    Df = 1 / (2 * np.pi) * dphi / t_int
    ta = Df / kr

    dam = ta * vhiono

    return dam[0]


class GenerateScintillation:
    def __init__(self, CkL, nu, lo, wl, a, b, inc_angle):
        self.CkL = CkL
        self.nu = nu
        self.p_2d = 2 * self.nu
        self.p_1d = self.p_2d - 1.0
        self.lo = lo
        self.ko = 2 * np.pi / self.lo
        self.wl = wl
        self.a = a
        self.b = b
        self.inc_angle = inc_angle
        self.__calc_const__()

    def __calc_const__(self):

        self.Const = (
            re**2
            * self.wl**2
            * (1 / np.cos(self.inc_angle) ** 2)
            * (2 * np.pi / 1000) ** (self.p_1d + 1)
            * (self.CkL)
            * (self.a * self.b)
        )

    def calculate_theoretical_phase_variance(self, dx=3.5, Nx=2048, savename=None):

        kx_max = 2 * np.pi / dx
        self.kx = np.fft.fftfreq(Nx) * kx_max

        Phi = self.Const / (self.ko**2 + self.kx**2) ** (self.p_1d / 2)

        DK = kx_max / Nx
        SF = DK / (2 * np.pi)

        # 1. Take only positive frequencies for plotting (drop DC at index 0)
        pos_mask = self.kx > 0
        kx_pos = self.kx[pos_mask]

        # 2. Theoretical PSD scaled for the discrete grid
        theoretical_psd_scaled = Phi[pos_mask] * SF

        fig, ax = plt.subplots()
        ax.loglog(kx_pos, theoretical_psd_scaled, "r--", linewidth=2, label=r"Theoretical Target ($\Phi \cdot SF$)")
        ax.set_xlabel(r"Wavenumber $k_x$ [rad/m]")
        ax.set_ylabel(r"Discrete Power Density [rad$^2$]")
        ax.set_title("1D Rino Phase Screen Power Spectral Density")
        ax.grid(True, which="both")
        fig.tight_layout()

        if savename is not None:
            fig.savefig(savename)

        theoretical_variance = self.Const * (
            gamma((self.p_1d - 1) / 2) / (2 * np.sqrt(np.pi) * gamma(self.p_1d / 2) * (self.ko ** (self.p_1d - 1)))
        )
        # print(f"Infinite Analytical Variance:     {theoretical_variance:.4f}")

        return theoretical_variance * 2  # account for two-way

    def PSD(self, dx, Nx):

        # dx = 1
        # Nx = 2048
        kx_max = 2 * np.pi / dx
        self.kx = np.fft.fftfreq(Nx) * kx_max

        Phi = self.Const / (self.ko**2 + self.kx**2) ** (self.p_1d / 2)

        DK = kx_max / Nx
        SF = DK / (2 * np.pi)

        white_noise_f = (np.random.normal(0, 1, Nx) + 1j * np.random.normal(0, 1, Nx)) / np.sqrt(2)
        # white_noise_f /= abs(white_noise_f)
        shaped_f = white_noise_f * np.sqrt(Phi * SF)

        shaped_f[0] = np.real(shaped_f[0])
        if Nx % 2 == 0:
            shaped_f[Nx // 2] = np.real(shaped_f[Nx // 2])

        for i in range(1, (Nx + 1) // 2):
            shaped_f[Nx - i] = np.conj(shaped_f[i])

        phase_time = (np.fft.ifft(shaped_f) * Nx).real
        phase_time -= phase_time.mean()

        empirical_variance = np.var(phase_time)
        numerical_integral_variance = np.sum(Phi * SF)  # * DK / (2 * np.pi) * Nx

        print(f"Empirical Variance from Screen:   {empirical_variance:.4f}")
        print(f"Discrete Integral Variance:       {numerical_integral_variance:.4f}")

        if False:
            # 1. Take only positive frequencies for plotting (drop DC at index 0)
            pos_mask = self.kx > 0
            kx_pos = self.kx[pos_mask]

            # 2. Theoretical PSD scaled for the discrete grid
            theoretical_psd_scaled = Phi[pos_mask] * SF

            # 3. Compute the Empirical PSD directly from your generated phase screen
            #    This lets you double-check that your generated signal matches the theoretical curve!
            fft_screen = np.fft.fft(phase_time)
            empirical_psd_scaled = (np.abs(fft_screen) ** 2 / Nx**2)[pos_mask]

            # --- Plotting ---
            plt.figure()
            plt.loglog(kx_pos, empirical_psd_scaled, color="gray", alpha=0.5, label="Generated Screen (Empirical)")
            plt.loglog(
                kx_pos, theoretical_psd_scaled, "r--", linewidth=2, label=r"Theoretical Target ($\Phi \cdot SF$)"
            )
            plt.xlabel(r"Wavenumber $k_x$ [rad/m]", fontsize=12)
            plt.ylabel(r"Discrete Power Density [rad$^2$]", fontsize=12)
            plt.title("1D Rino Phase Screen Power Spectral Density", fontsize=13)
            plt.grid(True, which="both", ls="--", alpha=0.5)
            plt.legend(fontsize=11)
            plt.tight_layout()

        return phase_time


if __name__ == "__main__":
    phase = GenerateScintillation(CkL=1e31, nu=1.3, lo=1e3, wl=6, a=5, b=1, inc_angle=np.deg2rad(0)).PSD(
        dx=3.5, Nx=2048
    )

    pdb.set_trace()
