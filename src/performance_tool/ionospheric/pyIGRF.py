import datetime
import os

# import igrf_utils as iut
import warnings

import numpy as np
from scipy import interpolate


def year_fraction(year, month, day):
    date = datetime.datetime(year, month, day)
    start = datetime.date(date.year, 1, 1).toordinal()
    year_length = datetime.date(date.year + 1, 1, 1).toordinal() - start
    return date.year + float(date.toordinal() - start) / year_length


class igrf:  # A simple class to put the igrf file values into
    def __init__(self, time, coeffs, parameters):
        self.time = time
        self.coeffs = coeffs
        self.parameters = parameters


def load_shcfile(filepath, leap_year=None):
    """
    Load shc-file and return coefficient arrays.

    Parameters
    ----------
    filepath : str
        File path to spherical harmonic coefficient shc-file.
    leap_year : {True, False}, optional
        Take leap year in time conversion into account (default). Otherwise,
        use conversion factor of 365.25 days per year.

    Returns
    -------
    time : ndarray, shape (N,)
        Array containing `N` times for each model snapshot in modified
        Julian dates with origin January 1, 2000 0:00 UTC.
    coeffs : ndarray, shape (nmax(nmax+2), N)
        Coefficients of model snapshots. Each column is a snapshot up to
        spherical degree and order `nmax`.
    parameters : dict, {'SHC', 'nmin', 'nmax', 'N', 'order', 'step'}
        Dictionary containing parameters of the model snapshots and the
        following keys: ``'SHC'`` shc-file name, `nmin` minimum degree,
        ``'nmax'`` maximum degree, ``'N'`` number of snapshot models,
        ``'order'`` piecewise polynomial order and ``'step'`` number of
        snapshots until next break point. Extract break points of the
        piecewise polynomial with ``breaks = time[::step]``.

    """
    leap_year = True if leap_year is None else leap_year

    with open(filepath, "r") as f:
        data = np.array([])
        for line in f.readlines():
            if line[0] == "#":
                continue

            read_line = np.fromstring(line, sep=" ")
            if read_line.size == 7:
                name = os.path.split(filepath)[1]  # file name string
                values = [name] + read_line.astype("int").tolist()

            else:
                data = np.append(data, read_line)

        # unpack parameter line
        keys = ["SHC", "nmin", "nmax", "N", "order", "step", "start_year", "end_year"]
        parameters = dict(zip(keys, values))

        time = data[: parameters["N"]]
        coeffs = data[parameters["N"] :].reshape((-1, parameters["N"] + 2))
        coeffs = np.squeeze(coeffs[:, 2:])  # discard columns with n and m

    return igrf(time, coeffs, parameters)


def check_float(s):
    """Convert to float."""
    try:
        return s.astype(float)
    except ValueError:
        raise ValueError(f"Could not convert {s} to float.")


def check_float_single(s):
    """Convert to float."""
    try:
        return float(s)
    except ValueError:
        raise ValueError(f"Could not convert {s} to float.")


def coordinates_transform(lats, lons, alts, date):

    # Check format of input arrays
    lats = check_float(lats)
    lons = check_float(lons)
    alts = check_float(alts)
    date = check_float_single(date)

    # Check that inputs are correct
    if (lats < -90).any() or (lats > 90).any():
        raise ValueError("Some latitude is wrong ")

    if (lons < -180).any() or (lons > 360).any():
        raise ValueError("Some longitude is wrong ")

    if date < 1900 or date > 2030:
        raise ValueError("Date is  wrong ")

    lats = lats.flatten()
    colats = 90 - lats.flatten()
    lons = lons.flatten()
    alts = alts.flatten()

    alts, colats, sd, cd = gg_to_geo(alts, colats)

    date = (
        np.ones(
            len(lons),
        )
        * date
    )

    return date, alts, lats, colats, lons, sd, cd


def gg_to_geo(h, gdcolat):
    """
    Compute geocentric colatitude and radius from geodetic colatitude and
    height.

    Parameters
    ----------
    h : ndarray, shape (...)
        Altitude in kilometers.
    gdcolat : ndarray, shape (...)
        Geodetic colatitude

    Returns
    -------
    radius : ndarray, shape (...)
        Geocentric radius in kilometers.
    theta : ndarray, shape (...)
        Geocentric colatitude in degrees.

    sd : ndarray shape (...)
        rotate B_X to gd_lat
    cd :  ndarray shape (...)
        rotate B_Z to gd_lat

    References
    ----------
    Equations (51)-(53) from "The main field" (chapter 4) by Langel, R. A. in:
    "Geomagnetism", Volume 1, Jacobs, J. A., Academic Press, 1987.

    Malin, S.R.C. and Barraclough, D.R., 1981. An algorithm for synthesizing
    the geomagnetic field. Computers & Geosciences, 7(4), pp.401-405.

    """
    # Use WGS-84 ellipsoid parameters

    eqrad = 6378.137  # equatorial radius
    flat = 1 / 298.257223563
    plrad = eqrad * (1 - flat)  # polar radius
    ctgd = np.cos(np.deg2rad(gdcolat))
    stgd = np.sin(np.deg2rad(gdcolat))
    a2 = eqrad * eqrad
    a4 = a2 * a2
    b2 = plrad * plrad
    b4 = b2 * b2
    c2 = ctgd * ctgd
    s2 = 1 - c2
    rho = np.sqrt(a2 * s2 + b2 * c2)

    rad = np.sqrt(h * (h + 2 * rho) + (a4 * s2 + b4 * c2) / rho**2)

    cd = (h + rho) / rad
    sd = (a2 - b2) * ctgd * stgd / (rho * rad)

    cthc = ctgd * cd - stgd * sd  # Also: sthc = stgd*cd + ctgd*sd
    thc = np.rad2deg(np.arccos(cthc))  # arccos returns values in [0, pi]

    return rad, thc, sd, cd


def synth_values(coeffs, radius, theta, phi, nmax=None, nmin=None, grid=None):
    """
    Based on chaosmagpy from Clemens Kloss (DTU Space, Copenhagen)
    Computes radial, colatitude and azimuthal field components from the
    magnetic potential field in terms of spherical harmonic coefficients.
    A reduced version of the DTU synth_values chaosmagpy code

    Parameters
    ----------

    coeffs : ndarray, shape (..., N)
        Coefficients of the spherical harmonic expansion. The last dimension is
        equal to the number of coefficients, `N` at the grid points.
    radius : float or ndarray, shape (...)
        Array containing the radius in kilometers.
    theta : float or ndarray, shape (...)
        Array containing the colatitude in degrees
        :math:`[0^\\circ,180^\\circ]`.
    phi : float or ndarray, shape (...)
        Array containing the longitude in degrees.
    nmax : int, positive, optional
        Maximum degree up to which expansion is to be used (default is given by
        the ``coeffs``, but can also be smaller if specified
        :math:`N` :math:`\\geq` ``nmax`` (``nmax`` + 2)
    nmin : int, positive, optional
        Minimum degree from which expansion is to be used (defaults to 1).
        Note that it will just skip the degrees smaller than ``nmin``, the
        whole sequence of coefficients 1 through ``nmax`` must still be given
        in ``coeffs``.
        Magnetic field source (default is an internal source).
    grid : bool, optional
        If ``True``, field components are computed on a regular grid. Arrays
        ``theta`` and ``phi`` must have one dimension less than the output grid
        since the grid will be created as their outer product (defaults to
        ``False``).

    Returns
    -------
    B_radius, B_theta, B_phi : ndarray, shape (...)
        Radial, colatitude and azimuthal field components.

    Notes
    -----
    The function can work with different grid shapes, but the inputs have to
    satisfy NumPy's `broadcasting rules \\
    <https://docs.scipy.org/doc/numpy-1.15.0/user/basics.broadcasting.html>`_
    (``grid=False``, default). This also applies to the dimension of the
    coefficients ``coeffs`` excluding the last dimension.

    The optional parameter ``grid`` is for convenience. If set to ``True``,
    a singleton dimension is appended (prepended) to ``theta`` (``phi``)
    for broadcasting to a regular grid. The other inputs ``radius`` and
    ``coeffs`` must then be broadcastable as before but now with the resulting
    regular grid.

    Examples
    --------
    The most straight forward computation uses a fully specified grid. For
    example, compute the magnetic field at :math:`N=50` grid points on the
    surface.

    .. code-block:: python

      import igrf_utils as iut
      import numpy as np

      N = 13
      coeffs = np.ones((3,))  # degree 1 coefficients for all points
      radius = 6371.2 * np.ones((N,))  # radius of 50 points in km
      phi = np.linspace(-180., 180., num=N)  # azimuth of 50 points in deg.
      theta = np.linspace(0., 180., num=N)  # colatitude of 50 points in deg.

      B = iut.synth_values(coeffs, radius, theta, phi)
      print([B[num].shape for num in range(3)])  # (N,) shaped output

    Instead of `N` points, compute the field on a regular
    :math:`N\\times N`-grid in azimuth and colatitude (slow).

    .. code-block:: python

      radius_grid = 6371.2 * np.ones((N, N))
      phi_grid, theta_grid = np.meshgrid(phi, theta)  # regular NxN grid

      B = iut.synth_values(coeffs, radius_grid, theta_grid, phi_grid)
      print([B[num].shape for num in range(3)])  # NxN output

    But this is slow since some computations on the grid are executed several
    times. The preferred method is to use NumPy's broadcasting rules (fast).

    .. code-block:: python

      radius_grid = 6371.2  # float, () or (1,)-shaped array broadcasted to NxN
      phi_grid = phi[None, ...]  # prepend singleton: 1xN
      theta_grid = theta[..., None]  # append singleton: Nx1

      B = iut.synth_values(coeffs, radius_grid, theta_grid, phi_grid)
      print([B[num].shape for num in range(3)])  # NxN output

    For convenience, you can do the same by using ``grid=True`` option.

    .. code-block:: python

      B = iut.synth_values(coeffs, radius_grid, theta, phi, grid=True)
      print([B[num].shape for num in range(3)])  # NxN output

    Remember that ``grid=False`` (or left out completely) will result in
    (N,)-shaped outputs as in the first example.

    """

    # ensure ndarray inputs
    coeffs = np.array(coeffs, dtype="float32")
    radius = np.array(radius, dtype="float32") / 6371.2  # Earth's average radius
    theta = np.array(theta, dtype="float32")
    phi = np.array(phi, dtype="float32")

    if np.amin(theta) <= 0.0 or np.amax(theta) >= 180.0:
        if np.amin(theta) == 0.0 or np.amax(theta) == 180.0:
            warnings.warn("The geographic poles are included.")
        else:
            raise ValueError("Colatitude outside bounds [0, 180].")

    if nmin is None:
        nmin = 1
    else:
        assert nmin > 0, "Only positive nmin allowed."

    # handle optional argument: nmax
    nmax_coeffs = int(np.sqrt(coeffs.shape[-1] + 1) - 1)  # degree
    if nmax is None:
        nmax = nmax_coeffs
    else:
        assert nmax > 0, "Only positive nmax allowed."

    if nmax > nmax_coeffs:
        warnings.warn(
            "Supplied nmax = {0} and nmin = {1} is "
            "incompatible with number of model coefficients. "
            "Using nmax = {2} instead.".format(nmax, nmin, nmax_coeffs)
        )
        nmax = nmax_coeffs

    if nmax < nmin:
        raise ValueError(f"Nothing to compute: nmax < nmin ({nmax} < {nmin}.)")

    # handle grid option
    grid = False if grid is None else grid

    # manually broadcast input grid on surface
    if grid:
        theta = theta[..., None]  # first dimension is theta
        phi = phi[None, ...]  # second dimension is phi

    # get shape of broadcasted result
    try:
        b = np.broadcast(radius, theta, phi, np.broadcast_to(0, coeffs.shape[:-1]))
    except ValueError:
        print("Cannot broadcast grid shapes (excl. last dimension of coeffs):")
        print(f"radius: {radius.shape}")
        print(f"theta:  {theta.shape}")
        print(f"phi:    {phi.shape}")
        print(f"coeffs: {coeffs.shape[:-1]}")
        raise

    grid_shape = b.shape

    # initialize radial dependence given the source
    r_n = radius ** (-(nmin + 2))

    # compute associated Legendre polynomials as (n, m, theta-points)-array
    Pnm = legendre_poly(nmax, theta)

    # save sinth for fast access
    sinth = Pnm[1, 1]

    # calculate cos(m*phi) and sin(m*phi) as (m, phi-points)-array
    phi = np.deg2rad(phi)
    cmp = np.cos(np.multiply.outer(np.arange(nmax + 1), phi))
    smp = np.sin(np.multiply.outer(np.arange(nmax + 1), phi))

    # allocate arrays in memory
    B_radius = np.zeros(grid_shape)
    B_theta = np.zeros(grid_shape)
    B_phi = np.zeros(grid_shape)

    num = nmin**2 - 1
    for n in range(nmin, nmax + 1):
        B_radius += (n + 1) * Pnm[n, 0] * r_n * coeffs[..., num]

        B_theta += -Pnm[0, n + 1] * r_n * coeffs[..., num]

        num += 1

        for m in range(1, n + 1):
            B_radius += (n + 1) * Pnm[n, m] * r_n * (coeffs[..., num] * cmp[m] + coeffs[..., num + 1] * smp[m])

            B_theta += -Pnm[m, n + 1] * r_n * (coeffs[..., num] * cmp[m] + coeffs[..., num + 1] * smp[m])

            with np.errstate(divide="ignore", invalid="ignore"):
                # handle poles using L'Hopital's rule
                div_Pnm = np.where(theta == 0.0, Pnm[m, n + 1], Pnm[n, m] / sinth)
                div_Pnm = np.where(theta == np.rad2deg(np.pi), -Pnm[m, n + 1], div_Pnm)

            B_phi += m * div_Pnm * r_n * (coeffs[..., num] * smp[m] - coeffs[..., num + 1] * cmp[m])

            num += 2

        r_n = r_n / radius  # equivalent to r_n = radius**(-(n+2))

    return B_radius, B_theta, B_phi


def legendre_poly(nmax, theta):
    """
    Returns associated Legendre polynomials `P(n,m)` (Schmidt quasi-normalized)
    and the derivative :math:`dP(n,m)/d\\theta` evaluated at :math:`\\theta`.

    Parameters
    ----------
    nmax : int, positive
        Maximum degree of the spherical expansion.
    theta : ndarray, shape (...)
        Colatitude in degrees :math:`[0^\\circ, 180^\\circ]`
        of arbitrary shape.

    Returns
    -------
    Pnm : ndarray, shape (n, m, ...)
          Evaluated values and derivatives, grid shape is appended as trailing
          dimensions. `P(n,m)` := ``Pnm[n, m, ...]`` and `dP(n,m)` :=
          ``Pnm[m, n+1, ...]``

    """

    costh = np.cos(np.deg2rad(theta))
    sinth = np.sqrt(1 - costh**2)

    Pnm = np.zeros((nmax + 1, nmax + 2) + costh.shape)
    Pnm[0, 0] = 1  # is copied into trailing dimenions
    Pnm[1, 1] = sinth  # write theta into trailing dimenions via broadcasting

    rootn = np.sqrt(np.arange(2 * nmax**2 + 1))

    # Recursion relations after Langel "The Main Field" (1987),
    # eq. (27) and Table 2 (p. 256)
    for m in range(nmax):
        Pnm_tmp = rootn[m + m + 1] * Pnm[m, m]
        Pnm[m + 1, m] = costh * Pnm_tmp

        if m > 0:
            Pnm[m + 1, m + 1] = sinth * Pnm_tmp / rootn[m + m + 2]

        for n in np.arange(m + 2, nmax + 1):
            d = n * n - m * m
            e = n + n - 1
            Pnm[n, m] = (e * costh * Pnm[n - 1, m] - rootn[d - e] * Pnm[n - 2, m]) / rootn[d]

    # dP(n,m) = Pnm(m,n+1) is the derivative of P(n,m) vrt. theta
    Pnm[0, 2] = -Pnm[1, 1]
    Pnm[1, 2] = Pnm[1, 0]
    for n in range(2, nmax + 1):
        Pnm[0, n + 1] = -np.sqrt((n * n + n) / 2) * Pnm[n, 1]
        Pnm[1, n + 1] = (np.sqrt(2 * (n * n + n)) * Pnm[n, 0] - np.sqrt((n * n + n - 2)) * Pnm[n, 2]) / 2

        for m in np.arange(2, n):
            Pnm[m, n + 1] = 0.5 * (
                np.sqrt((n + m) * (n - m + 1)) * Pnm[n, m - 1] - np.sqrt((n + m + 1) * (n - m)) * Pnm[n, m + 1]
            )

        Pnm[n, n + 1] = np.sqrt(2 * n) * Pnm[n, n - 1] / 2

    return Pnm


def xyz2dhif(x, y, z):
    """Calculate D, H, I and F from (X, Y, Z)

    Based on code from D. Kerridge, 2019

    Parameters
    ---------------
    X: north component (nT) : float
    Y: east component (nT) : float
    Z: vertical component (nT) : float

    Returns
    ------
    A tuple: (D, H, I, F) : float
    D: declination (rad) : float
    H: horizontal intensity (nT) : float
    I: inclination (rad) : float
    F: total intensity (nT) : float


    """
    hsq = x * x + y * y
    hoz = np.sqrt(hsq)
    eff = np.sqrt(hsq + z * z)
    dec = np.arctan2(y, x)
    inc = np.arctan2(z, hoz)

    return dec, hoz, inc, eff


def mag_field_calc(lons, lats, alts, date, calc_angles=False):
    """
    :param lons: array of longitudes [rad]
    :param lats: array of latitudes [rad]
    :param alts: array of altidudes from surface of ellipsoid [km]
    :param date: date in decimal year
    :param calc_angles: True if magnetic declination and inclination angles [rad] want to be calculated, as well asa horizontal component and total magnitude

    :return
        X component of magnetic field (North) [nT]
        Y component of magnetic field (East)  [nT]
        Z component of magnetic field (Down)  [nT]

        magnetic declination angle [rad]
        horizontal component of magnetic field [nT]
        magnetic inclination angle [rad]
        magnetic field mafnitude [nT]
    """

    # Load in the file of coefficients
    dir_path = os.path.dirname(os.path.realpath(__file__))
    IGRF_FILE = dir_path + "/IGRF14.shc"
    igrf = load_shcfile(IGRF_FILE, None)

    Na, Nr = lats.shape

    date, alts, lats, colats, lons, sd, cd = coordinates_transform(np.rad2deg(lats), np.rad2deg(lons), alts, date)

    # Interpolate the geomagnetic coefficients to the desired date(s)
    # -=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=
    f = interpolate.interp1d(igrf.time, igrf.coeffs, fill_value="extrapolate")
    coeffs = np.array(f(date))

    # Compute the main field B_r, B_theta and B_phi value for the location(s)
    Br, Bt, Bp = synth_values(coeffs.T, alts, colats, lons, igrf.parameters["nmax"])

    # Rearrange to X, Y, Z components
    X = -Bt
    Y = Bp
    Z = -Br

    t = X
    X = X * cd + Z * sd
    Z = Z * cd - t * sd

    if calc_angles == True:
        # Compute the four non-linear components
        dec, hoz, inc, eff = xyz2dhif(X, Y, Z)

        #   return X.reshape([Na, Nr]), Y.reshape([Na, Nr]), Z.reshape([Na, Nr]), dec.reshape([Na, Nr]), hoz.reshape([Na, Nr]), inc.reshape([Na, Nr]), eff.reshape([Na, Nr])
        return np.stack(
            [
                X.reshape([Na, Nr]),
                Y.reshape([Na, Nr]),
                Z.reshape([Na, Nr]),
                dec.reshape([Na, Nr]),
                hoz.reshape([Na, Nr]),
                inc.reshape([Na, Nr]),
                eff.reshape([Na, Nr]),
            ],
            axis=-1,
        )

    else:
        #   return X.reshape([Na, Nr]), Y.reshape([Na, Nr]), Z.reshape([Na, Nr])
        return np.stack([X.reshape([Na, Nr]), Y.reshape([Na, Nr]), Z.reshape([Na, Nr])], axis=-1)
