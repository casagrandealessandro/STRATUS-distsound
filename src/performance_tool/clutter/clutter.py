"""Surface clutter calculations and clutter-to-surface ratio utilities."""

import numpy as np
import pandas as pd
from scipy.constants import speed_of_light as c
from ..scenario import reflectivity


def rcs_per_area(surface_reflectivity, RMS_slope, theta_rad):
    """Return the normalized radar cross section using the Hagfors model."""

    if RMS_slope == 0:
        return np.zeros_like(np.asarray(theta_rad, dtype=float))

    C_s = 1/RMS_slope**2
    C = surface_reflectivity * C_s
    cos_t = np.cos(theta_rad)
    sin_t = np.sin(theta_rad)
    denominator = (cos_t**4 + C_s * sin_t**2)**1.5

    return (C / 2.0) / denominator

def across_track_patch(scenario, formation, logger, earth_geometry='flat'):
    """Build the across-track clutter patch grid for the scenario.

    The function uses the radar range resolution and the cumulative scenario depth
    to estimate the patch positions, widths, and incidence angles where ground
    clutter is sampled.
    """

    logger.info("Computing across-track patch grid for geometry=%s", earth_geometry)

    h = scenario.orbit.altitude
    r = scenario.orbit.target_radius
    d = r + h
    r_r = c / (2 * formation.instruments[0].param.bandwidth)

    z_max = getattr(scenario, "max_depth", 0.0)
    if z_max <= 0 and scenario.target:
        z_max = scenario.target[-1].depth + scenario.target[-1].thickness
    if z_max <= 0:
        z_max = r_r
    eps_ice = 1     #facciamoun eps_eff 
    max_k = int(np.ceil((z_max * np.sqrt(eps_ice)) / r_r)) + 1
    if max_k < 1:
        max_k = 1
    k = np.arange(1, max_k + 1)                     # 1-based indexing as in MATLAB

    # Pixel horizontal distance from Nadir [m] using Pythagoras (: h_vec [N,1] + k*Rr [1,K])
    y = np.sqrt((h + k * r_r)**2 - h**2)

    
    # Pixel Horizontal size on surface [m]
    dy = np.diff(y, axis=0)
    # reversed = dy[::-1]
    # reversed.append(y[0])
    # annulus_radii = np.append()
    #np.concatenate(([y[0]], dy))

    annulus_radii = np.concatenate(([y[0]], dy))

    # Incidence angle [deg] --> flat surface
    theta = np.degrees(np.arccos(h / (h + k * r_r)))

    if earth_geometry == 'flat':
        inc = theta
        act_res_dim = annulus_radii
    elif earth_geometry == 'spherical':
        inc = np.degrees(np.arcsin(np.sin(np.radians(theta))*((r+h)/r)))
        z = d*(np.cos(np.radians(theta))**2) - np.cos(np.radians(theta))*np.sqrt(r**2-d**2 *np.sin(np.radians(theta))**2)
        R = z*np.tan(np.radians(theta))
        dR = np.diff(R, axis=0)
        act_res_dim_sphe = np.concatenate(([R[0]], dR))
        act_res_dim = act_res_dim_sphe

    #act_res_dim = np.concatenate((y[0], dy))

    v = []                  #velocity in the medium per layer
    depth = []              #thickness of the layer
    n_bin_per_layer = []    #number of bins per layer
    res_per_layer = []      #vertical range resolution per layer

    for layer in scenario.target:
        eps_layer = layer.dielectric_permittivity
        v_layer = c/np.sqrt(eps_layer)
        v.append(v_layer)
        depth_layer = layer.thickness
        depth.append(depth_layer)
        res_per_layer.append(r_r/np.sqrt(eps_layer))
        n_bin_layer = depth_layer/(r_r/np.sqrt(eps_layer))
        n_bin_per_layer.append(n_bin_layer)


    bin_cumulative=[]
    patch_act_dimension = []
    patch_look_angle = []
    y_patch = []

    for i in np.arange(len(n_bin_per_layer)):
        bin_cumulative.append(np.sum(n_bin_per_layer[0:i+1]))
        index = min(int(np.floor(bin_cumulative[i])), len(act_res_dim) - 1)
        #patch_indexes.append(index-1)               #because in dy there is not te contribute from the first bin (bin '0')
        patch_act_dimension.append(act_res_dim[index])
        patch_look_angle.append(inc[index])
        y_patch.append(y[index])

    #patch_act_dimension = dy[patch_indexes]

    logger.debug(
        "Across-track patch grid built: %d layers, first patch at %.3f m, last patch at %.3f m",
        len(y_patch),
        y_patch[0] if y_patch else 0.0,
        y_patch[-1] if y_patch else 0.0,
    )
    return y_patch, patch_act_dimension, patch_look_angle


def patch_area(at_dim, act_dim):
    """Calculate the area of the surface having at_dim (azimuth resolution) 
    as along track dimension and act_dim (pulse limited) as the across track resolution"""
    patch_area = at_dim*act_dim 
    return patch_area


def clutter_power(formation, scenario, logger, mode='focused', earth_geometry='flat', losses=1):
    """Evaluate the clutter power for one processing mode and geometry.

    The power is computed for each target layer by combining the projected array
    factor, the local incidence angle, the patch area, and the surface scattering
    term.
    """
    logger.info('Computing clutter power.')
    altitude = formation.array_geom_rx['altitude']
    h = altitude
    r = scenario.orbit.target_radius
    wavelength = c / formation.instruments[0].param.central_frequency
    if mode == 'focused':
        at_dim = formation.instruments[0].resolutions.along_res_focused

        y_patch, patch_act_dimension, patch_look_angle = across_track_patch(scenario, formation, logger, earth_geometry)
        af_ground_tx, along_track_vec_tx, cross_track_vec_tx = formation.array_factor_ground_projected(scenario, formation.array_geom_tx)
        af_ground_rx, along_track_vec_rx, cross_track_vec_rx = formation.array_factor_ground_projected(scenario, formation.array_geom_rx)

        p_c = []
        for index in np.arange(len(scenario.target)):

            acrosstrack_idx = np.argmin(np.abs(y_patch[index]-cross_track_vec_tx))
            alongtrack_idx = np.argmin(np.abs(0.-along_track_vec_tx))
            if y_patch[index]-cross_track_vec_tx[acrosstrack_idx] < 0.:
                xp = [cross_track_vec_tx[acrosstrack_idx-1], cross_track_vec_tx[acrosstrack_idx]]
                fp_rx = [af_ground_rx[alongtrack_idx, acrosstrack_idx-1], af_ground_rx[alongtrack_idx, acrosstrack_idx]]
                fp_tx = [af_ground_tx[alongtrack_idx, acrosstrack_idx-1], af_ground_tx[alongtrack_idx, acrosstrack_idx]]
                x_new = [cross_track_vec_tx[acrosstrack_idx-1], y_patch[index], cross_track_vec_tx[acrosstrack_idx]]

                result_rx = np.interp(x_new, xp, fp_rx)
                result_tx = np.interp(x_new, xp, fp_tx)

                af_ground_rx_tgt_coord = result_rx[1]
                af_ground_tx_tgt_coord = result_tx[1]


            elif y_patch[index]-cross_track_vec_tx[acrosstrack_idx] >= 0.:
                xp = [cross_track_vec_tx[acrosstrack_idx], cross_track_vec_tx[acrosstrack_idx+1]]
                fp_rx = [af_ground_rx[alongtrack_idx, acrosstrack_idx], af_ground_rx[alongtrack_idx, acrosstrack_idx+1]]
                fp_tx = [af_ground_tx[alongtrack_idx, acrosstrack_idx], af_ground_tx[alongtrack_idx, acrosstrack_idx+1]]
                x_new = [cross_track_vec_tx[acrosstrack_idx], y_patch[index], cross_track_vec_tx[acrosstrack_idx+1]]

                result_rx = np.interp(x_new, xp, fp_rx)
                result_tx = np.interp(x_new, xp, fp_tx)

                af_ground_rx_tgt_coord = result_rx[1]
                af_ground_tx_tgt_coord = result_tx[1]
            

            first = formation.tgt_backscattered_power_sphe(0, y_patch[index], altitude, af_ground_tx_tgt_coord, af_ground_rx_tgt_coord)
            sigma_0 = rcs_per_area(reflectivity(1, scenario.target[0].dielectric_permittivity), scenario.target[index].rms_slope, patch_look_angle[index] )

            if earth_geometry == 'flat':
                fresnel_radius = np.sqrt(h*wavelength/2)
            elif earth_geometry == 'spherical':
                fresnel_radius = np.sqrt(wavelength*h*r/2*(h+r))
            
            if patch_act_dimension[index] > fresnel_radius:
                act_dim = fresnel_radius
            elif patch_act_dimension[index] <= fresnel_radius:
                act_dim = patch_act_dimension[index]

            area = patch_area(at_dim, act_dim )
            second =sigma_0*area
            p_c.append(2.*first*second/losses)

    elif mode == 'unfocused':
        
        at_dim =  formation.instruments[0].resolutions.along_res_unfocused

        y_patch, patch_act_dimension, patch_look_angle = across_track_patch(scenario, formation, logger, earth_geometry)
        af_ground_tx, along_track_vec_tx, cross_track_vec_tx  = formation.array_factor_ground_projected(scenario, formation.array_geom_tx)
        af_ground_rx, along_track_vec_rx, cross_track_vec_rx  = formation.array_factor_ground_projected(scenario, formation.array_geom_rx)

        p_c = []
        for index in np.arange(len(scenario.target)):

            acrosstrack_idx = np.argmin(np.abs(y_patch[index]-cross_track_vec_tx))
            alongtrack_idx = np.argmin(np.abs(0.-along_track_vec_tx))
            if y_patch[index]-cross_track_vec_tx[acrosstrack_idx] < 0.:
                xp = [cross_track_vec_tx[acrosstrack_idx-1], cross_track_vec_tx[acrosstrack_idx]]
                fp_rx = [af_ground_rx[alongtrack_idx, acrosstrack_idx-1], af_ground_rx[alongtrack_idx, acrosstrack_idx]]
                fp_tx = [af_ground_tx[alongtrack_idx, acrosstrack_idx-1], af_ground_tx[alongtrack_idx, acrosstrack_idx]]
                x_new = [cross_track_vec_tx[acrosstrack_idx-1], y_patch[index], cross_track_vec_tx[acrosstrack_idx]]

                result_rx = np.interp(x_new, xp, fp_rx)
                result_tx = np.interp(x_new, xp, fp_tx)

                af_ground_rx_tgt_coord = result_rx[1]
                af_ground_tx_tgt_coord = result_tx[1]


            elif y_patch[index]-cross_track_vec_tx[acrosstrack_idx] >= 0.:
                xp = [cross_track_vec_tx[acrosstrack_idx], cross_track_vec_tx[acrosstrack_idx+1]]
                fp_rx = [af_ground_rx[alongtrack_idx, acrosstrack_idx], af_ground_rx[alongtrack_idx, acrosstrack_idx+1]]
                fp_tx = [af_ground_tx[alongtrack_idx, acrosstrack_idx], af_ground_tx[alongtrack_idx, acrosstrack_idx+1]]
                x_new = [cross_track_vec_tx[acrosstrack_idx], y_patch[index], cross_track_vec_tx[acrosstrack_idx+1]]

                result_rx = np.interp(x_new, xp, fp_rx)
                result_tx = np.interp(x_new, xp, fp_tx)

                af_ground_rx_tgt_coord = result_rx[1]
                af_ground_tx_tgt_coord = result_tx[1]
            
            first = formation.tgt_backscattered_power_sphe(0., y_patch[index], altitude, af_ground_tx_tgt_coord, af_ground_rx_tgt_coord)
            sigma_0 = rcs_per_area(reflectivity(1, scenario.target[0].dielectric_permittivity), scenario.target[index].rms_slope, patch_look_angle[index] )

            if earth_geometry == 'flat':
                fresnel_radius = np.sqrt(h*wavelength/2)
            elif earth_geometry == 'spherical':
                fresnel_radius = np.sqrt(wavelength*h*r/2*(h+r))
            if patch_act_dimension[index] > fresnel_radius:
                act_dim = fresnel_radius
            elif patch_act_dimension[index] <= fresnel_radius:
                act_dim = patch_act_dimension[index]

            area = patch_area(at_dim, act_dim)
            second = sigma_0*area
            p_c.append(2.*first*second/losses)


    else:
        logger.error('Azimuth focusing method shall be "focused" or "unfocused"')
        raise ValueError('Azimuth focusing method shall be "focused" or "unfocused"')

    return p_c, patch_look_angle


def scr(clutter_power, surface_power, logger):
    """Return clutter-to-surface ratio in linear scale and dB."""
    logger.info('Computing SCR')
    clutter = np.asarray(clutter_power, dtype=float)
    surface = np.asarray(surface_power, dtype=float)
    ratio = surface / clutter
    return ratio, 10 * np.log10(ratio)


def clutter_metrics(formation, scenario, logger):
    """Build a dataframe of clutter and SCR values for export.

    The function evaluates both spherical and flat geometries and both focused
    and unfocused modes, returning a tabular representation of angle-dependent
    clutter metrics.
    """
    logger.info("Building clutter metrics CSV rows")
    rows = []
    for earth_geometry in ("spherical", "flat"):
        for mode in ("focused", "unfocused"):
            powers, angles = clutter_power(
                formation, scenario, logger=logger, mode=mode, earth_geometry=earth_geometry
            )
            surface_power = (
                scenario.target[0].received_power_focused
                if mode == "focused"
                else scenario.target[0].received_power_unfocused
            )
            ratios, ratios_db = scr(powers, surface_power, logger=logger)
            for layer, power, angle, ratio, ratio_db in zip(
                scenario.target, powers, angles, ratios, ratios_db
            ):
                rows.append(
                    {
                        "geometry": earth_geometry,
                        "mode": mode,
                        "layer_index": layer.index,
                        "look_angle [deg]": angle,
                        "clutter_power [dB]": 10 * np.log10(power),
                        "surface_power [dB]": 10 * np.log10(surface_power),
                        "scr [dB]": ratio_db,
                    }
                )
    return pd.DataFrame(rows)
