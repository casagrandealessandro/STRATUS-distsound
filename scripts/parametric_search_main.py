import pandas as pd
from performance_tool.main import PerfomanceTool
from performance_tool import utils

GM_GANYMEDE = 9887.83e9  # Ganymede gravitational parameter [m^3/s^2] (IAU / JPL: 9887.83 km^3/s^2)

logger = utils.setup_logger("./data/logger")
pt = PerfomanceTool(logger=logger, input="./data/input/main.xml" )

scenarios = pd.DataFrame(dict(
    altitude = [490, 510, 528, 548, 567, 209, 1000, 100, 50, 25]  # [km]
    ))
scenarios["v_orbit"] = 0.0
scenarios["v_ground"] = 0.0
scenarios["surf_SNR"] = 0.0

for i, row in scenarios.iterrows():
    # Circular orbit around Ganymede; orbit.velocity is set to the nadir ground-track speed.
    scenarios.at[i, "v_orbit"] = pt.set_altitude(row.altitude * 1e3, gm=GM_GANYMEDE)
    scenarios.at[i, "v_ground"] = pt.scenario.orbit.velocity
    pt.compute()
    scenarios.at[i, "surf_SNR"] = pt.scenario.target[0].foc_snr_corr_dB
    # PRF feasibility (see performance_tool/prf_check.py).
    perf = pt.formation.performance
    scenarios.at[i, "doppler_spread"] = perf.doppler_spread          # to the horizon [Hz]
    scenarios.at[i, "prf_margin"] = perf.prf_doppler_margin          # PRF / Doppler spread
    scenarios.at[i, "echo_guard_ms"] = perf.eclipse_guard * 1e3      # < 0 -> eclipsed
    scenarios.at[i, "prf_ok"] = perf.doppler_ok and perf.eclipse_ok and perf.duty_ok and perf.limits_ok

scenarios["dv_ground"] = scenarios.v_ground - scenarios.v_ground.iloc[0]  # w.r.t. first altitude [m/s]
scenarios["dSNR"] = scenarios.surf_SNR - scenarios.surf_SNR.iloc[0]
scenarios = scenarios[["altitude", "v_orbit", "v_ground", "dv_ground", "surf_SNR", "dSNR",
                       "doppler_spread", "prf_margin", "echo_guard_ms", "prf_ok"]]
print(scenarios.round(2).to_string(index=False))

# Altitude bands where the nadir echo is eclipsed by a transmit pulse.
from performance_tool import prf_check
inst = pt.formation.tx[0]
bands = prf_check.blind_altitude_bands(
    inst.param.PRF, inst.param.chirp_pulse_width, pt.formation.performance.subsurface_delay, 2500e3)
print(f"\nEclipsed altitude bands (PRF {inst.param.PRF:.0f} Hz, tau {inst.param.chirp_pulse_width*1e6:.0f} us):")
for lo, hi in bands:
    print(f"  {lo/1e3:7.1f} - {hi/1e3:7.1f} km")

pass
