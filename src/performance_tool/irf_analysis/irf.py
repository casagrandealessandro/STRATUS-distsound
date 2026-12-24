import numpy as np
import matplotlib.pyplot as plt
from scipy.constants import c
from scipy.signal import fftconvolve, windows
import pdb
from scipy.interpolate import CubicSpline, interp1d
import itertools


def make_window(spec, n):
    if callable(spec):
        w = np.asarray(spec(n), float)
    elif isinstance(spec, (list, np.ndarray)):
        w = np.asarray(spec, float)
    else:
        w = windows.get_window(spec, n, fftbins=False)
    if w.ndim != 1 or len(w) != n:
        raise ValueError(f"Window must contain {n} samples.")
    return w / np.max(np.abs(w))


def error_samples(error, t):
    """Error may be None, a scalar, an array, or a function error(t)."""
    if error is None:
        return np.zeros_like(t)
    x = error(t) if callable(error) else np.asarray(error)
    if np.ndim(x) == 0:
        return np.full_like(t, float(x))
    if len(x) != len(t):
        raise ValueError("Error array must have the same length as the chirp.")
    return np.asarray(x, float)


def generate_chirp_2(
    bandwidth,
    duration,
    fs,
    window=None,
    phase_error_time=None,
    amplitude_error_time=None,
    f_dependent_errors=None,
    textra=1e-4,
):
    """
    Baseband LFM chirp. Phase error is in rad; amplitude error is fractional:
    amplitude_error=0.05 means a local amplitude increase of 5%.
    """
    if bandwidth <= 0 or duration <= 0 or fs <= bandwidth:
        raise ValueError("Require bandwidth > 0, duration > 0 and fs > bandwidth.")

    n = int(np.ceil((duration + textra) * fs))
    n += n % 2 == 0
    t = (np.arange(n) - n // 2) / fs

    phase = np.pi * bandwidth / duration * t**2

    amplitude = 1.0

    chirp_time = amplitude * np.exp(1j * phase)
    chirp_time[abs(t) > duration / 2] = 0
    teval = t[abs(t) < duration / 2]

    if f_dependent_errors is not None:
        pdb.set_trace()
        aux = np.fft.ifft(
            np.fft.fft(chirp_time)
            * np.exp(-2j * np.pi * np.fft.fftfreq(n) * fs * f_dependent_errors.dt_disp.sum(-1).mean())
        )
        pdb.set_trace()

        # Calculate phase error
        tin = np.linspace(teval[0], teval[-1], len(f_dependent_errors.dphase))

        f = interp1d(
            tin,
            np.fft.fftshift(f_dependent_errors.dphase),
            kind="cubic",
            bounds_error=False,
            fill_value=0.0,
        )
        phase_out = f(teval)

        chirp_time[abs(t) < duration / 2] *= np.exp(-1j * (phase_out))

        chirp_time[abs(t) > duration / 2] = 0

        pdb.set_trace()
        plt.ion()

        plt.figure()
        plt.plot(t, chirp_time.real)

        pdb.set_trace()

    # chirp_time[abs(t) > duration / 2] = 0

    return t, chirp_time


def generate_chirp(
    bandwidth,
    duration,
    fs,
    window=None,
    phase_error_time=None,
    amplitude_error_time=None,
    f_dependent_errors=None,
    textra=1e-4,
    correct_Mxx=False,
):
    """
    Baseband LFM chirp. Phase error is in rad; amplitude error is fractional:
    amplitude_error=0.05 means a local amplitude increase of 5%.
    """
    if bandwidth <= 0 or duration <= 0 or fs <= bandwidth:
        raise ValueError("Require bandwidth > 0, duration > 0 and fs > bandwidth.")

    n = int(np.ceil((duration + textra) * fs))
    n += n % 2 == 0
    t = (np.arange(n) - n // 2) / fs

    phase = np.pi * bandwidth / duration * t**2

    amplitude = 1.0 + error_samples(amplitude_error_time, t)

    chirp_time = amplitude * np.exp(1j * (phase + error_samples(phase_error_time, t)))

    chirp_time[abs(t) > duration / 2] = 0

    # Apply window
    if window is not None:
        chirp_time[abs(t) <= duration / 2] *= make_window(window, (abs(t) <= duration / 2).sum())

    if f_dependent_errors is not None:
        # Then add errors in frequency domain
        chirp_freq = np.fft.fft(chirp_time)
        fr = np.fft.fftfreq(n) * fs + f_dependent_errors.f_vec[0]

        # Amplitude Multiplication (faraday rotation and x-talk)
        # pdb.set_trace()
        pairs = list(itertools.product(f_dependent_errors.pol_rx, f_dependent_errors.pol_tx))

        if f_dependent_errors.pol_type == "circular":  # Only consider the cross-pols
            pairs = [p for p in pairs if p[0] != p[1]]
            phase_out = np.empty((len(pairs), n), "float32")

        Mxx_out = np.empty((len(pairs), n), "complex64")

        for i, ii in enumerate(pairs):
            match ii:
                case ("H", "H") | ("L", "L"):
                    aux = "Mii"
                case ("H", "V") | ("L", "R"):
                    aux = "Mji"
                    if f_dependent_errors.pol_type == "circular":  # Only consider the cross-pols
                        if hasattr(f_dependent_errors, "dphase_lr"):
                            phase_out[i, :] = f_dependent_errors.interpolate(fr, "dphase_lr", fill_value=0.0)
                        elif hasattr(f_dependent_errors, "dphase_correction_lr"):
                            phase_out[i, :] = f_dependent_errors.interpolate(fr, "dphase_correction_lr", fill_value=0.0)
                        else:
                            raise AttributeError("Can't generate phase_out!")
                case ("V", "H") | ("R", "L"):
                    aux = "Mij"  # Note I exchanged Mij and Mji to that the S matrix is in the right order
                    if f_dependent_errors.pol_type == "circular":  # Only consider the cross-pols
                        if hasattr(f_dependent_errors, "dphase_lr"):
                            phase_out[i, :] = f_dependent_errors.interpolate(fr, "dphase_rl", fill_value=0.0)
                        elif hasattr(f_dependent_errors, "dphase_correction_lr"):
                            phase_out[i, :] = f_dependent_errors.interpolate(fr, "dphase_correction_rl", fill_value=0.0)
                        else:
                            raise AttributeError("Can't generate phase_out!")

                case ("V", "V") | ("R", "R"):
                    aux = "Mjj"

            if not correct_Mxx:  # introducing error
                Mxx_out[i, :] = f_dependent_errors.interpolate(fr, aux, fill_value=0.0)

            else:  # correcting
                if f_dependent_errors.pol_type == "circular":
                    # Don't correct for FR.
                    Mxx_out[i, :] = 1
                elif f_dependent_errors.pol_type == "linear":
                    Mxx_out[i, :] = 1

        chirp_freq = chirp_freq[None, :] * Mxx_out

        if f_dependent_errors.pol_type == "linear":
            # Phase multiplication
            if hasattr(f_dependent_errors, "dphase"):
                phase_out = f_dependent_errors.interpolate(fr, "dphase", fill_value=0.0)
            elif hasattr(f_dependent_errors, "dphase_correction"):
                phase_out = f_dependent_errors.interpolate(fr, "dphase_correction", fill_value=0.0)
            else:
                raise AttributeError("Can't generate phase_out!")
            chirp_freq *= np.exp(-1j * phase_out)[None, :]
        elif f_dependent_errors.pol_type == "circular":
            chirp_freq *= np.exp(-1j * phase_out)
        else:
            raise AttributeError("Can't generate phase_out!")

        # chirp_freq *= np.exp(-1j * phase_out)[None, :]

        chirp_time = np.fft.ifft(chirp_freq, axis=-1)

    return t, chirp_time


def compress_chirp(signal, reference, fs, window="boxcar"):
    reference = reference * make_window(window, len(reference))
    irf = fftconvolve(signal, np.conj(reference[::-1]), mode="full")
    lag = (np.arange(len(irf)) - len(reference) + 1) / fs
    return lag, irf / np.max(np.abs(irf))


def first_minimum(power, peak, step):
    i = peak + step
    while 0 < i < len(power) - 1:
        if power[i] <= power[i - step] and power[i] < power[i + step]:
            return i
        i += step
    raise RuntimeError("Could not find a mainlobe minimum.")


def crossing(axis, power, peak, step, level=0.5):
    i = peak
    while 0 <= i + step < len(power):
        j = i + step
        if power[j] <= level < power[i]:
            f = (level - power[i]) / (power[j] - power[i])
            return axis[i] + f * (axis[j] - axis[i])
        i = j
    return np.nan


def measure_irf(axis, irf):
    power = np.abs(irf) ** 2
    power /= power.max()
    peak = int(np.argmax(power))
    left = first_minimum(power, peak, -1)
    right = first_minimum(power, peak, 1)

    integrate = getattr(np, "trapezoid", np.trapezoid)
    main_energy = integrate(power[left : right + 1], axis[left : right + 1])
    side_energy = 0.0
    if left > 1:
        side_energy += integrate(power[:left], axis[:left])
    if len(power) - right > 2:
        side_energy += integrate(power[right + 1 :], axis[right + 1 :])

    sidelobes = np.r_[power[:left], power[right + 1 :]]
    x3_left = crossing(axis, power, peak, -1)
    x3_right = crossing(axis, power, peak, 1)

    return {
        "pslr_db": 10 * np.log10(sidelobes.max()),
        "islr_db": 10 * np.log10(side_energy / main_energy),
        "resolution_3db": x3_right - x3_left,
        "mainlobe_bounds": (axis[left], axis[right]),
        "power_db": 10 * np.log10(np.maximum(power, 1e-12)),
    }


def simulate_irf(
    bandwidth,
    duration_signal,
    duration_reference,
    oversampling,
    window_signal="hann",
    window_compression="boxcar",
    phase_error_time=None,
    amplitude_error_time=None,
    reference_phase_error=None,
    reference_amplitude_error=None,
    axis_scale=1.0,
    axis_name="Time",
    axis_unit="s",
    axis_name_freq="frequency",
    axis_unit_freq="Hz",
    sidelobes=200,
    f_dependent_errors=None,
    f_dependent_correction=None,
    correct_Mxx=False,
):
    fs = oversampling * bandwidth

    _, signal = generate_chirp(
        bandwidth, duration_signal, fs, window_signal, phase_error_time, amplitude_error_time, f_dependent_errors, 1e-4
    )

    # Apply FR correction on input signal
    if f_dependent_correction is not None:
        if (f_dependent_correction.pol_type == "linear") & (signal.shape[0] == 4):
            signal_corr = signal.reshape(2, 2, -1).transpose(2, 0, 1)
            fr = np.fft.fftfreq(signal.shape[-1]) * fs + f_dependent_correction.f_vec[0]
            Om = f_dependent_correction.interpolate(fr, "fr_total_correction", fill_value=0.0)
            R = np.zeros_like(signal)
            R[0, :] = np.cos(Om)
            R[1, :] = -np.sin(Om)
            R[2, :] = np.sin(Om)
            R[3, :] = np.cos(Om)
            R = R.reshape(2, 2, -1).transpose(2, 0, 1)
            signal = (
                np.fft.ifft((R @ np.fft.fft(signal_corr, axis=0) @ R), axis=0).transpose(1, 2, 0).reshape(4, -1)
            )  # [HH, VH, HV, VV]
            # pdb.set_trace()

    if duration_signal == duration_reference:
        _, reference = generate_chirp(
            bandwidth,
            duration_reference,
            fs,
            None,
            reference_phase_error,
            reference_amplitude_error,
            f_dependent_correction,
            1e-4,
            correct_Mxx,
        )
    else:  # unfocussed SAR
        n = len(signal)
        t = (np.arange(n) - n / 2) / fs
        reference = np.zeros(n, "complex64")
        reference[abs(t) <= duration_reference / 2] = 1
        reference /= abs(reference).sum()

    if f_dependent_errors is None:  # Solving nominal case
        lag, irf = compress_chirp(signal, reference, fs, window_compression)

        # Keep a large, bandwidth-scaled interval around the compressed peak.
        half_interval = min(np.max(np.abs(lag)), sidelobes / bandwidth)
        keep = np.abs(lag) <= half_interval
        axis = axis_scale * lag[keep]
        irf = irf[keep]

        result = {}
        result["XX"] = measure_irf(axis, irf)
        result["XX"].update(
            {
                "axis": axis,
                "irf": irf,
                "bandwidth": bandwidth,
                "sampling_frequency": fs,
                "axis_name": axis_name,
                "axis_unit": axis_unit,
                "axis_name_freq": axis_name_freq,
                "axis_unit_freq": axis_unit_freq,
            }
        )
    else:
        pairs = list(itertools.product(f_dependent_errors.pol_rx, f_dependent_errors.pol_tx))
        if f_dependent_errors.pol_type == "circular":  # Only consider the cross-pols
            pairs = [p for p in pairs if p[0] != p[1]]

        if signal.shape[0] != reference.shape[0]:
            aux = np.ones_like(signal) * reference[None, :]
            reference = aux

        result = {}
        for p, pp in enumerate(pairs):
            pol = pp[0] + pp[1]
            lag, irf = compress_chirp(signal[p, :], reference[p, :], fs, window_compression)
            half_interval = min(np.max(np.abs(lag)), sidelobes / bandwidth)
            keep = np.abs(lag) <= half_interval
            axis = axis_scale * lag[keep]
            irf = irf[keep]

            # pdb.set_trace()

            result[pol] = measure_irf(axis, irf)
            result[pol].update(
                {
                    "axis": axis,
                    "irf": irf,
                    "bandwidth": bandwidth,
                    "sampling_frequency": fs,
                    "axis_name": axis_name,
                    "axis_unit": axis_unit,
                    "axis_name_freq": axis_name_freq,
                    "axis_unit_freq": axis_unit_freq,
                }
            )

    return result


def doppler_bandwidth(
    synthetic_aperture_length,
    velocity,
    altitude,
    wavelength,
    incidence_angle_deg=0.0,
):
    """
    R = altitude / cos(incidence angle)
    Ka = 2*v^2 / (wavelength*R)
    B_D = Ka * synthetic_aperture_time
    """
    incidence = np.deg2rad(incidence_angle_deg)
    slant_range = altitude / np.cos(incidence)
    aperture_time = synthetic_aperture_length / velocity
    ka = 2.0 * velocity**2 / (wavelength * slant_range)
    return ka * aperture_time, aperture_time


def evaluate_sar(
    range_bandwidth,
    range_pulse_length,
    synthetic_aperture_length_signal,
    synthetic_aperture_length_reference,
    velocity,
    altitude,
    wavelength,
    oversampling=8,
    incidence_angle_deg=0.0,
    range_window="boxcar",
    azimuth_window="boxcar",
    range_phase_error=None,
    azimuth_phase_error=None,
    range_amplitude_error=None,
    azimuth_amplitude_error=None,
    sidelobes=200,
    doNominal=True,
    fr_dependent_errors=None,
    fa_dependent_errors=None,
    fr_dependent_correction=None,
    fa_dependent_correction=None,
    logger=None,
):
    if logger is not None:
        logger.debug(
            "Starting IRF evaluation: signal aperture=%.3f m, reference aperture=%.3f m",
            synthetic_aperture_length_signal,
            synthetic_aperture_length_reference,
        )

    doppler_bw, aperture_time_signal = doppler_bandwidth(
        synthetic_aperture_length_signal,
        velocity,
        altitude,
        wavelength,
        incidence_angle_deg,
    )

    if synthetic_aperture_length_signal != synthetic_aperture_length_reference:  # then to unfocussed SAR
        aperture_time_reference = synthetic_aperture_length_reference / velocity
    else:
        aperture_time_reference = aperture_time_signal

    # With corrections
    range_result = simulate_irf(
        range_bandwidth,
        range_pulse_length,
        range_pulse_length,  # TODO: maybe want to modify
        oversampling,
        ("tukey", 0.5),
        range_window,
        range_phase_error,
        range_amplitude_error,
        axis_scale=c / 2,
        axis_name="Range offset",
        axis_unit="m",
        axis_name_freq="Range frequency",
        axis_unit_freq="Hz",
        sidelobes=sidelobes,
        f_dependent_errors=fr_dependent_errors,
        f_dependent_correction=fr_dependent_correction,
        correct_Mxx=True,
    )

    azimuth_result = simulate_irf(
        doppler_bw,
        aperture_time_signal,
        aperture_time_reference,
        oversampling,
        "boxcar",
        azimuth_window,
        azimuth_phase_error,
        azimuth_amplitude_error,
        axis_scale=velocity,
        axis_name="Along-track offset",
        axis_unit="m",
        axis_name_freq="Doppler frequency",
        axis_unit_freq="Hz",
        sidelobes=sidelobes,
        f_dependent_errors=fa_dependent_errors,
        f_dependent_correction=fa_dependent_correction,
    )

    # Without corrections
    if not doNominal:
        range_result_no_correction = simulate_irf(
            range_bandwidth,
            range_pulse_length,
            range_pulse_length,
            oversampling,
            ("tukey", 0.5),
            range_window,
            range_phase_error,
            range_amplitude_error,
            axis_scale=c / 2,
            axis_name="Range offset",
            axis_unit="m",
            axis_name_freq="Range frquency",
            axis_unit_freq="Hz",
            sidelobes=sidelobes,
            f_dependent_errors=fr_dependent_errors,
            f_dependent_correction=None,
        )

        # azimuth_result_no_correction = simulate_irf(
        #     doppler_bw,
        #     aperture_time,
        #     oversampling,
        #     "boxcar",
        #     azimuth_window,
        #     azimuth_phase_error,
        #     azimuth_amplitude_error,
        #     axis_scale=velocity,
        #     axis_name="Along-track offset",
        #     axis_unit="m",
        #     axis_name_freq="Doppler frequency",
        #     axis_unit_freq="Hz",
        #     sidelobes=sidelobes,
        #     f_dependent_errors=fa_dependent_errors,
        #     f_dependent_correction=fa_dependent_correction,
        # )
    else:
        range_result_no_correction = None
        # azimuth_result_no_correction = None
    results = {
        "range": range_result,
        "azimuth": azimuth_result,
        "range_no_correction": range_result_no_correction,
        # "azimuth_no_correction": azimuth_result_no_correction,
        "doppler_bandwidth": doppler_bw,
        "aperture_time": aperture_time_signal,
        "range_fs": oversampling * range_bandwidth,
        "prf": oversampling * doppler_bw,
    }

    if logger is not None:
        logger.debug(
            "Completed IRF evaluation: Doppler bandwidth=%.3f Hz, aperture time=%.6f s",
            doppler_bw,
            aperture_time_signal,
        )

    return results


def print_results(results):
    print(f"Range sampling frequency : {results['range_fs'] / 1e6:.3f} MHz")
    print(f"Doppler bandwidth        : {results['doppler_bandwidth']:.3f} Hz")
    print(f"PRF                      : {results['prf']:.3f} Hz")
    print(f"Synthetic aperture time  : {results['aperture_time']:.6f} s\n")

    for name in ("range", "azimuth"):
        r = results[name]
        print(
            f"{name:8s}: PSLR = {r['pslr_db']:7.2f} dB, "
            f"ISLR = {r['islr_db']:7.2f} dB, "
            f"3-dB resolution = {r['resolution_3db']:.4f} {r['axis_unit']}"
        )


def plot_irf(result, xlim=None, ylim=(-70, 1), savename=None, logger=None):

    # pdb.set_trace()
    # plt.ion()

    fig, ax = plt.subplots(1, 2)
    # plt.figure()
    ax[0].plot(result["axis"], result["power_db"])
    for x in result["mainlobe_bounds"]:
        ax[0].axvline(x, linestyle="--")
    ax[0].set_xlabel(f"{result['axis_name']} [{result['axis_unit']}]")
    ax[0].set_ylabel("Normalized power [dB]")
    fig.suptitle(
        f"PSLR = {result['pslr_db']:.2f} dB, "
        f"ISLR = {result['islr_db']:.2f} dB, "
        f"3-dB = {result['resolution_3db']:.3g} {result['axis_unit']}"
    )
    ax[0].set_ylim(ylim)
    if xlim is not None:
        ax[0].set_xlim(xlim)
    ax[0].grid()
    fig.tight_layout()
    if savename is not None:
        fig.savefig(savename)
        if logger is not None:
            logger.debug("Saved IRF plot to %s", savename)

    f = np.fft.fftshift(np.fft.fftfreq(len(result["irf"])) * result["sampling_frequency"])
    f_keep = f[abs(f / 2) <= (result["bandwidth"] * 1.1 / 2)]
    # fig, ax = plt.subplots()
    ax[1].plot(f_keep, abs(np.fft.fftshift(np.fft.fft(result["irf"])))[abs(f / 2) <= (result["bandwidth"] * 1.1 / 2)])
    ax[1].set_xlabel(f"{result['axis_name_freq']} [{result['axis_unit_freq']}]")
    ax[1].set_ylabel("Magnitude")
    ax[1].grid()

    fig.tight_layout()
    if savename is not None:
        fig.savefig(savename)
    plt.close()


if __name__ == "__main__":

    def range_phase_error(t):
        x = t / np.max(np.abs(t))
        return np.deg2rad(20) * x**2

    def azimuth_amplitude_error(t):
        x = t / np.max(np.abs(t))
        return 0.10 * x**2

    results = evaluate_sar(
        range_bandwidth=10e6,
        range_pulse_length=80e-6,
        synthetic_aperture_length=30e3,
        velocity=7500.0,
        altitude=500e3,
        wavelength=6.7,
        oversampling=51,  # necessary for evaluation and plotting
        incidence_angle_deg=0.0,
        range_window="boxcar",
        azimuth_window="boxcar",
        range_phase_error=None,
        azimuth_phase_error=None,
        range_amplitude_error=None,
        azimuth_amplitude_error=None,
        sidelobes=200,  # number of sidelobes to evaluate
    )

    print_results(results)
    plot_irf(results["range"], xlim=(-200, 200))
    plot_irf(results["azimuth"], xlim=(-300, 300))
    plt.show()


# Example windows
# range_window="boxcar"
# range_window="hann"
# range_window="hamming"
# range_window="blackman"
# range_window=("kaiser", 6)
# range_window=("taylor", 4, 35)
# range_window=("chebwin", 40)
# range_window=("tukey", 0.5)
