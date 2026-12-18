import re
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
from scipy.constants import c

from .splinterp import splinterp


def getcoords(file):
    """Extract positions and Julian dates from a Horizons vector table.

    Parameters
    ----------
    file : sequence of str
        Text lines from a labeled, non-CSV Horizons vector table. Each date
        line starts with a Julian date followed by ``= A.D.`` and each
        position line contains labeled X, Y, and Z components.

    Returns
    -------
    x, y, z : numpy.ndarray
        Position components in table order and in the table's distance units.
    time : numpy.ndarray
        Julian dates in table order and in the table's time scale.

    Raises
    ------
    ValueError
        A matched position or date line contains a nonnumeric value.

    Notes
    -----
    This parser ignores lines for other quantities. Use ``_read_vectors`` to
    validate a complete table, including its date and position counts.

    Examples
    --------
    >>> x, y, z, time = getcoords([
    ...     '2456705.75 = A.D. 2014-Feb-17 06:00:00 UTC',
    ...     ' X =1.0 Y =2.0 Z =3.0',
    ... ])
    >>> time.tolist()
    [2456705.75]
    """
    x, y, z, time = [], [], [], []
    for i in np.arange(len(file)):
        # Use regular expressions to match strings enclosed between X,
        # Y, Z and end of line
        m = re.search(r'\bX\s*=(.*)Y\s*=(.*)Z\s*=(.*)$', file[i])
        if m is not None:
            x.append(np.double(m.group(1)))
            y.append(np.double(m.group(2)))
            z.append(np.double(m.group(3)))
        # Match first word which is followed by ' = A'
        t = re.search('(.+) = A', file[i])
        if t is not None:
            time.append(np.double(t.group(1)))
    # return numpy arrays
    return np.array(x), np.array(y), np.array(z), np.array(time)


def _read_vectors(text, source):
    """Parse and validate an entire Horizons vector table.

    Parameters
    ----------
    text : str
        Table text, including the ``$$SOE`` and ``$$EOE`` delimiters.
    source : str or os.PathLike
        Description or filename to show in validation errors.

    Returns
    -------
    x, y, z : numpy.ndarray
        Finite position components in the table's distance units.
    time : numpy.ndarray
        Corresponding, strictly increasing Julian dates in the table's time
        scale.

    Raises
    ------
    ValueError
        No complete table is delimited, the rows are invalid or out of
        order, or fewer than four complete vectors are available for cubic
        interpolation.
    """
    _, start, body = text.partition('$$SOE')
    rows, end, _ = body.partition('$$EOE')
    if not (start and end):
        raise ValueError(f'{source} has no complete Horizons vector table.')

    vectors = getcoords(rows.splitlines())
    x, y, z, time = vectors
    # Dates and positions are parsed from separate lines. Cubic interpolation
    # needs one vector per date and at least four ordered points.
    if (len(time) < 4 or x.shape != time.shape or y.shape != time.shape or
            z.shape != time.shape or not np.all(np.isfinite(vectors)) or
            np.any(np.diff(time) <= 0)):
        raise ValueError(f'{source} must contain at least four finite '
                         'Horizons vectors with strictly increasing times.')
    return vectors


def _check_coverage(obst, time, source):
    """Check that the requested times are within the ephemeris bounds.

    Parameters
    ----------
    obst : numpy.ndarray
        Requested observation times as Julian dates. The first and last table
        dates are allowed.
    time : numpy.ndarray
        Nonempty array of increasing ephemeris Julian dates in the same time
        scale as ``obst``.
    source : str or os.PathLike
        Description or filename to show when reporting insufficient coverage.

    Raises
    ------
    ValueError
        An observation time is nonfinite or outside the ephemeris range.
    """
    if not np.all(np.isfinite(obst)):
        raise ValueError('Horizons correction requires finite times.')
    # The spline would otherwise extrapolate outside the table without error.
    if obst.size and (obst.min() < time[0] or obst.max() > time[-1]):
        raise ValueError(
            f'Horizons table {source} covers JD {time[0]:.9f} to '
            f'{time[-1]:.9f}, but the observations require JD '
            f'{obst.min():.9f} to {obst.max():.9f}. Supply a table covering '
            "the full observation or set horizonsfile to 'auto' for WFC3.")


def download_hst_vectors(start_jd, stop_jd, cache_dir):
    """Find or download a JPL Horizons table for WFC3 barycentric timing.

    Query geometric HST positions relative to the Solar System barycenter
    in the ICRF frame, in kilometers, at one-minute UTC resolution. Pad the
    requested interval by at least one hour on both sides. Reuse an existing
    cache entry if it passes validation and covers the requested interval.

    Parameters
    ----------
    start_jd : float
        Start of the earliest exposure as a Julian date in UTC.
    stop_jd : float
        End of the latest exposure as a Julian date in UTC.
    cache_dir : str or os.PathLike
        Directory for the cached Horizons tables. It is created if needed.

    Returns
    -------
    pathlib.Path
        Path to the validated, cached vector table.

    Raises
    ------
    ValueError
        The exposure dates are nonfinite or the end precedes the start.
    RuntimeError
        The Horizons request fails or returns an invalid table or one with
        insufficient date coverage.
    OSError
        The local cache cannot be accessed or written.
    """
    obst = np.array([start_jd, stop_jd], dtype=float)
    if not np.all(np.isfinite(obst)) or start_jd > stop_jd:
        raise ValueError('HST exposure times must be finite and ordered.')
    # Round to whole hours for cache reuse and pad the observation so the
    # requested times fall well inside the interpolation range.
    start = (np.floor(start_jd * 24) - 1) / 24
    stop = (np.ceil(stop_jd * 24) + 1) / 24
    path = Path(cache_dir) / f'hst_{start:.6f}_{stop:.6f}.vec'
    if path.is_file():
        try:
            *_, time = _read_vectors(path.read_text(encoding='utf-8'), path)
            _check_coverage(obst, time, path)
        except ValueError:
            pass  # Replace an invalid cached response after a valid download.
        else:
            return path

    # Target -48 is HST and center 500@0 is the Solar System barycenter.
    # UTC keeps the table on the same time scale as the WFC3 read times.
    query = urlencode({
        'format': 'text', 'COMMAND': "'-48'", 'CENTER': "'500@0'",
        'EPHEM_TYPE': 'VECTORS', 'REF_PLANE': 'FRAME', 'REF_SYSTEM': 'ICRF',
        'TIME_TYPE': 'UT', 'OUT_UNITS': 'KM-S', 'VEC_TABLE': '1',
        'CAL_FORMAT': 'BOTH', 'START_TIME': f"'JD{start:.9f}'",
        'STOP_TIME': f"'JD{stop:.9f}'", 'STEP_SIZE': "'1 m'",
    })
    url = f'https://ssd.jpl.nasa.gov/api/horizons.api?{query}'
    try:
        with urlopen(url, timeout=30) as response:
            text = response.read().decode('utf-8')
        *_, time = _read_vectors(text, 'JPL Horizons response')
        _check_coverage(obst, time, 'JPL Horizons response')
    except (URLError, TimeoutError, ValueError) as exc:
        raise RuntimeError('Could not get HST vectors from JPL Horizons for '
                           f'JD {start_jd:.9f} to {stop_jd:.9f}. '
                           'Supply a local horizonsfile or try again. '
                           f'{exc}') from exc

    # Publish the validated response atomically so concurrent readers cannot
    # open a partially written table.
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                             delete=False)
    temporary_path = Path(tmp.name)
    try:
        with tmp:
            tmp.write(text)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return path


def suntimecorr(ra, dec, obst, coordtable, verbose=False):
    r"""Calculate the light-travel-time correction to a reference position.

    Interpolate the observer's position from a JPL Horizons table and
    project it onto the target's line of sight. The target coordinates and
    the table vectors must use the same equatorial frame.

    Parameters
    ----------
    ra : float
        Right ascension of target object in radians.
    dec : float
        Declination of target object in radians.
    obst : float or array_like
        Finite observation times as Julian dates in the table's time scale.
        All times must fall within the range of the table, endpoints included.
    coordtable : str or os.PathLike
        Path to a JPL Horizons vector table of observer positions in
        kilometers relative to the reference position.
    verbose : bool, optional
        If True, print the interpolated X, Y, and Z coordinates.

    Returns
    -------
    float or numpy.ndarray
        Light-travel-time correction in seconds, in the same shape and order
        as ``obst``. Add it to the observation time after converting seconds
        to days to obtain the time the photons cross the plane through the
        reference position perpendicular to their path.

    Raises
    ------
    ValueError
        The table is invalid or an observation time is nonfinite or outside
        the table's range.
    OSError
        The table file cannot be read.

    Notes
    -----
    The position vectors from coordtable are given in the following
    coordinate system:
    Reference epoch : J2000.0
    xy-plane : plane of the Earth's mean equator at the reference epoch
    x-axis : out along ascending node of instantaneous plane of the Earth's
    orbit and the Earth's mean equator at the reference epoch
    z-axis : along the Earth mean north pole at the reference epoch

    Ephemerides are often calculated for BJD, barycentric Julian date.
    That is, they are correct for observations taken at the solar
    system barycenter's distance from the target.  The BJD of our
    observation is the time the photons we observe would have crossed
    the sphere centered on the object and containing the barycenter.
    We must thus add the light-travel time from our observatory to
    this sphere.  For non-solar-system observations, we approximate
    the sphere as a plane, and calculate the dot product of the vector
    from the barycenter to the telescope and a unit vector to from the
    barycenter to the target, and divide by the speed of light.

    Properly, the coordinates should point from the standard location
    to the object.  Practically, for objects outside the solar system,
    the adjustment from, e.g., geocentric (RA-DEC) coordinates to
    barycentric coordinates has a negligible effect on the trig
    functions used in the routine.

    Examples
    --------
    A synthetic table with a constant X coordinate equal to one light-second
    gives a one-second correction toward a target on the positive X axis.

    >>> from tempfile import TemporaryDirectory
    >>> with TemporaryDirectory() as directory:
    ...     table = Path(directory) / 'example.vec'
    ...     rows = [f'{jd} = A.D. UTC\n X ={c / 1000} Y =0 Z =0'
    ...             for jd in range(2456705, 2456709)]
    ...     text = '\n'.join(['$$SOE', *rows, '$$EOE'])
    ...     _ = table.write_text(text, encoding='utf-8')
    ...     correction = suntimecorr(0.0, 0.0, 2456706.5, table)
    >>> round(float(correction), 9)
    1.0
    """
    text = Path(coordtable).read_text(encoding='utf-8')
    x, y, z, time = _read_vectors(text, coordtable)
    obst = np.asarray(obst, dtype=float)
    _check_coverage(obst, time, coordtable)

    # Interpolate to observing times:
    # We must preserve the shape and order of obst.  Spline takes
    # monotonic input and produces linear output.  x, y, z, time are
    # sorted as HORIZONS produces them.

    # Save shape of obst
    tshape = np.shape(obst)

    # Reshape to 1D and sort
    obstime = obst.flatten()
    ti = np.argsort(obstime)   # indexes of sorted array by time
    tsize = np.size(obstime)

    # Allocate output arrays
    obsx = np.zeros(tsize)
    obsy = np.zeros(tsize)
    obsz = np.zeros(tsize)

    # Interpolate sorted arrays
    obsx[ti] = splinterp(obstime[ti], time, x)
    obsy[ti] = splinterp(obstime[ti], time, y)
    obsz[ti] = splinterp(obstime[ti], time, z)

    if verbose:
        print('X, Y, Z = ', obsx, obsy, obsz)

    # Change ra and dec into unit vector n_hat
    object_unit_x = np.cos(dec) * np.cos(ra)
    object_unit_y = np.cos(dec) * np.sin(ra)
    object_unit_z = np.sin(dec)

    # Dot product the vectors with n_hat
    rdotnhat = (obsx * object_unit_x +
                obsy * object_unit_y +
                obsz * object_unit_z)

    # Reshape back to the original shape
    rdotnhat = rdotnhat.reshape(tshape)

    # Time correction is: dt = length/velocity
    # Divide by the speed of light and return
    return rdotnhat/(c/1000.0)
