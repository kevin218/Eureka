import numpy as np
import pandas as pd
from exotic_ld import StellarLimbDarkening
from scipy.interpolate import interp1d

from . import plots_s4


def exotic_ld(meta, spec, log, white=False):
    '''Generate limb-darkening coefficients using the exotic_ld package.

    Parameters
    ----------
    meta : eureka.lib.readECF.MetaClass
        The metadata object.
    spec :  Astreaus object
        Data object of wavelength-like arrays.
    log : logedit.Logedit
        The open log in which notes from this step can be added.
    white : bool; optional
        If True, compute the limb-darkening parameters for the white-light
        light curve. Defaults to False.

    Returns
    -------
    ld_coeffs : tuple
        Linear, Quadratic, Non-linear (3 and 4) limb-darkening coefficients
    '''
    # Set the observing mode
    custom_wavelengths = None
    custom_throughput = None

    if meta.exotic_ld_file is not None:
        mode = 'custom'
        log.writelog("Using custom throughput file " +
                     meta.exotic_ld_file,
                     mute=(not meta.verbose))
        # load custom file
        custom_data = pd.read_csv(meta.exotic_ld_file)
        custom_wavelengths = custom_data['wave'].values
        custom_throughput = custom_data['tp'].values
        if (custom_wavelengths[0] > 0.3) and (custom_wavelengths[0] < 30):
            log.writelog("Custom wavelengths appear to be in microns. " +
                         "Converting to Angstroms.")
            custom_wavelengths *= 1e4
    elif meta.inst == 'miri':
        mode = 'JWST_MIRI_' + meta.filter
    elif meta.inst == 'nircam':
        filter = meta.filter
        if filter.lower() == 'f444w':
            filter = 'F444'
        mode = 'JWST_NIRCam_' + filter
    elif meta.inst == 'nirspec':
        filter = meta.filter
        if filter.lower() == 'prism':
            filter = 'prism'
        elif filter.upper() in ('G140H', 'G140M'):
            # meta.filter holds GRATING for NIRSpec, not the FITS FILTER.
            nirspec_filter = meta.nirspec_filter
            if nirspec_filter is None:
                raise ValueError('NIRSpec G140 limb darkening requires the '
                                 'FITS FILTER keyword. Set nirspec_filter to '
                                 'F070LP or F100LP in the Stage 4 ECF.')
            suffix = {'F070LP': 'f070', 'F100LP': 'f100'}
            nirspec_filter = nirspec_filter.strip().upper()
            if nirspec_filter not in suffix:
                raise ValueError('Unsupported NIRSpec G140 FILTER '
                                 f'{nirspec_filter} is not one of '
                                 f'{list(suffix.keys())}.')
            meta.nirspec_filter = nirspec_filter
            filter = filter.upper() + '-' + suffix[nirspec_filter]
        mode = 'JWST_NIRSpec_' + filter
    elif meta.inst == 'niriss':
        mode = 'JWST_NIRISS_SOSSo' + str(meta.s4_order)
    elif meta.inst == 'wfc3':
        mode = 'HST_WFC3_' + meta.filter

    # Compute wavelength ranges
    if white:
        wavelength_range = np.array([meta.wave_min, meta.wave_max],
                                    dtype=float)
        wavelength_range = np.repeat(wavelength_range[np.newaxis],
                                     meta.nspecchan, axis=0)
    else:
        wsdata = np.array(meta.wave_low, dtype=float)
        wsdata = np.append(wsdata, meta.wave_hi[-1])
        wavelength_range = []
        for i in range(meta.nspecchan):
            wavelength_range.append([wsdata[i], wsdata[i+1]])
        wavelength_range = np.array(wavelength_range, dtype=float)

    # wavelength range needs to be in Angstrom
    if spec.wave_1d.attrs['wave_units'] == 'microns':
        wavelength_range *= 1e4

    # compute stellar limb darkening model
    if meta.exotic_ld_grid == 'custom':
        # read the wavelengths, Mus, and intensity grid from file
        # 1st column is the wavelengths. Skip the header and row of Mus
        # also convert to angstrom!
        s_wvs = (np.genfromtxt(meta.custom_si_grid,
                               skip_header=2, usecols=[0]).T)*1e4
        # 1st row after the header is the Mus. Skip header, read 1 line
        # file has increasing Mus, Exotic requires decreasing, so flip
        s_mus = np.flip(np.genfromtxt(meta.custom_si_grid,
                                      skip_header=1, max_rows=1))
        # Now get the rest of the file. Skip header and row of Mus.
        # file has increasing Mus, Exotic requires decreasing, so flip
        custom_si = np.flip(np.genfromtxt(meta.custom_si_grid,
                                          skip_header=2)[:, 1:], axis=1)

        sld = StellarLimbDarkening(ld_data_path=meta.exotic_ld_direc,
                                   ld_model="custom",
                                   custom_wavelengths=s_wvs,
                                   custom_mus=s_mus,
                                   custom_stellar_model=custom_si)

    else:
        sld = StellarLimbDarkening(meta.metallicity, meta.teff, meta.logg,
                                   meta.exotic_ld_grid, meta.exotic_ld_direc)

    # Now if Phoenix, rescale the mu grid
    if meta.exotic_ld_grid == 'phoenix' and meta.rescale_phoenix:
        log.writelog('Rescaling Phoenix model', mute=(not meta.verbose))
        # Only rescale the wavelengths needed for the requested bandpass.
        valid = ((sld.stellar_wavelengths >= wavelength_range[0][0]) &
                 (sld.stellar_wavelengths <= wavelength_range[-1][-1]))
        if not np.any(valid):
            raise ValueError("No PHOENIX wavelengths overlap the requested "
                             "band for rescaling.")

        rescaled_intensities = []
        for wi in np.where(valid)[0]:
            interp_mus, interp_I_mu, _ = phoenix_rescaled(
                sld.mus, sld.stellar_intensities[wi, :]
            )
            rescaled_intensities.append(interp_I_mu)

        wvs_new = sld.stellar_wavelengths[valid]
        mus_new = np.flip(interp_mus)
        sis_new = np.flip(np.asarray(rescaled_intensities), axis=1)
        sld_new = StellarLimbDarkening(ld_data_path=meta.exotic_ld_direc,
                                       ld_model="custom",
                                       custom_wavelengths=wvs_new,
                                       custom_mus=mus_new,
                                       custom_stellar_model=sis_new)
        if meta.isplots_S4 >= 3:
            sld._integrate_I_mu([meta.wave_min*1e4, meta.wave_max*1e4],
                                mode, None, None)
            sld_new._integrate_I_mu([meta.wave_min*1e4, meta.wave_max*1e4],
                                    mode, None, None)
            plots_s4.plot_rescaled_phoenix(meta, sld, sld_new)

        sld = sld_new

    if mode != 'custom':
        # Figure out if we need to extrapolate the throughput, since the
        # ExoTiC-LD throughput files don't go close enough to the edges of
        # some filters
        throughput_wavelengths, throughput = sld._read_sensitivity_data(mode)
        throughput_edges = throughput_wavelengths[[0, -1]]
        if (mode == 'JWST_NIRCam_F444' and
                wavelength_range[:, 1].max() > throughput_edges[1]):
            # Extrapolate throughput to the red edge of the filter if needed
            log.writelog("WARNING: Extrapolating ExoTiC-LD throughput file to "
                         "get closer to the red edge of the filter. "
                         "Fig4303 shows the extrapolated throughput curve.")

            # The following polynomial was estimated by TJB on July 10, 2024
            ind_use = throughput_wavelengths > 42000
            poly = np.polyfit(throughput_wavelengths[ind_use],
                              throughput[ind_use], deg=7)
            # Skip the first point to avoid repeating the join wavelength
            wav_poly = np.linspace(throughput_wavelengths[-1], 50450,
                                   1001)[1:]
            throughput_poly = np.polyval(poly, wav_poly)
            # Make sure the throughput is always > 0
            throughput_poly[throughput_poly < 0] = 0
            # Append extrapolated throughput and then switch to custom
            # throughput mode
            custom_wavelengths = np.append(throughput_wavelengths, wav_poly)
            custom_throughput = np.append(throughput, throughput_poly)
            old_mode = mode
            mode = 'custom'
        elif (mode.startswith(('JWST_NIRSpec_G140', 'JWST_NIRSpec_G235')) and
                wavelength_range[:, 0].min() < throughput_edges[0]):
            log.writelog("WARNING: Extrapolating ExoTiC-LD throughput file to "
                         "get closer to the blue edge of the filter.")

            # Fit the first 0.05 microns for G140, or 0.30 microns for G235
            # to average over its local blue-edge plateau and ripples.
            # Anchor at the first throughput to keep the join continuous.
            # A low-order fit avoids high-order polynomial excursions.
            fit_width = 3000 if mode.startswith('JWST_NIRSpec_G235') else 500
            nfit = max(2, np.searchsorted(
                throughput_wavelengths, throughput_edges[0] + fit_width))
            delta_wave = (throughput_wavelengths[:nfit] -
                          throughput_edges[0])
            slope = np.dot(delta_wave, throughput[:nfit] - throughput[0])
            slope /= np.dot(delta_wave, delta_wave)
            wav_poly = np.linspace(wavelength_range[:, 0].min(),
                                   throughput_edges[0], 1000, endpoint=False)
            throughput_poly = np.maximum(
                throughput[0] + slope*(wav_poly - throughput_edges[0]), 0)
            custom_wavelengths = np.append(wav_poly, throughput_wavelengths)
            custom_throughput = np.append(throughput_poly, throughput)
            old_mode = mode
            mode = 'custom'
        elif (mode.startswith('JWST_NIRSpec_G395') and
                wavelength_range[:, 0].min() < throughput_edges[0]):
            # Extrapolate throughput to the blue edge of the filter if needed
            log.writelog("WARNING: Extrapolating ExoTiC-LD throughput file to "
                         "get closer to the blue edge of the filter.")

            # The following polynomial was estimated by TJB on July 10, 2024
            ind_use = np.logical_or(throughput_wavelengths > 32000,
                                    throughput_wavelengths < 30000)
            poly = np.polyfit(throughput_wavelengths[ind_use],
                              throughput[ind_use], deg=7)
            wav_poly = np.linspace(2.733*1e4, throughput_wavelengths[0],
                                   10000, endpoint=False)
            throughput_poly = np.polyval(poly, wav_poly) - 0.015
            # Make sure the throughput is always > 0
            throughput_poly[throughput_poly < 0] = 0
            # Prepend extrapolated throughput and then switch to custom
            # throughput mode
            custom_wavelengths = np.append(wav_poly, throughput_wavelengths)
            custom_throughput = np.append(throughput_poly, throughput)
            old_mode = mode
            mode = 'custom'
        elif (mode == 'JWST_MIRI_LRS' and
                wavelength_range[:, 0].min() < throughput_edges[0]):
            # Extrapolate throughput to the blue edge of the filter if needed
            log.writelog("WARNING: Extrapolating ExoTiC-LD throughput file to "
                         "get closer to the blue edge of the filter.")

            # The following polynomial was estimated by TJB on Dec 19, 2025
            ind_use = throughput_wavelengths < 100000
            poly = np.polyfit(throughput_wavelengths[ind_use],
                              throughput[ind_use], deg=3)
            wav_poly = np.linspace(4e4, throughput_wavelengths[0], 1000,
                                   endpoint=False)
            throughput_poly = np.polyval(poly, wav_poly)
            # Make sure the throughput is always > 0
            throughput_poly[throughput_poly < 0] = 0
            # Prepend extrapolated throughput and then switch to custom
            # throughput mode
            custom_wavelengths = np.append(wav_poly, throughput_wavelengths)
            custom_throughput = np.append(throughput_poly, throughput)
            old_mode = mode
            mode = 'custom'

        if mode == 'custom' and meta.isplots_S4 >= 3:
            plots_s4.plot_extrapolated_throughput(meta, throughput_wavelengths,
                                                  throughput, wav_poly,
                                                  throughput_poly, old_mode)

    lin = np.zeros((meta.nspecchan, 1))
    quad = np.zeros((meta.nspecchan, 2))
    kipping2013 = np.zeros((meta.nspecchan, 2))
    sqrt = np.zeros((meta.nspecchan, 2))
    nonlin_3 = np.zeros((meta.nspecchan, 3))
    nonlin_4 = np.zeros((meta.nspecchan, 4))
    for i in range(meta.nspecchan):
        # generate limb-darkening coefficients for each bin
        lin[i] = sld.compute_linear_ld_coeffs(
            wavelength_range[i], mode, custom_wavelengths,
            custom_throughput, mu_min=meta.minmu)[0]
        quad[i] = sld.compute_quadratic_ld_coeffs(
            wavelength_range[i], mode, custom_wavelengths,
            custom_throughput, mu_min=meta.minmu)
        kipping2013[i] = sld.compute_kipping_ld_coeffs(
            wavelength_range[i], mode, custom_wavelengths,
            custom_throughput, mu_min=meta.minmu)
        sqrt[i] = sld.compute_squareroot_ld_coeffs(
            wavelength_range[i], mode, custom_wavelengths,
            custom_throughput, mu_min=meta.minmu)
        nonlin_3[i] = sld.compute_3_parameter_non_linear_ld_coeffs(
            wavelength_range[i], mode, custom_wavelengths,
            custom_throughput, mu_min=meta.minmu)
        nonlin_4[i] = sld.compute_4_parameter_non_linear_ld_coeffs(
            wavelength_range[i], mode, custom_wavelengths,
            custom_throughput, mu_min=meta.minmu)

    return lin, quad, kipping2013, sqrt, nonlin_3, nonlin_4


def spam_ld(meta, white=False):
    '''Read limb-darkening coefficients generated using SPAM.

    Parameters
    ----------
    meta : eureka.lib.readECF.MetaClass
        The metadata object.
    white : bool; optional
        If True, compute the limb-darkening parameters for the white-light
        light curve. Defaults to False.

    Returns
    -------
    ld_coeffs : tuple
        Linear, Quadratic, Non-linear (3 and 4) limb-darkening coefficients
    '''
    # Compute wavelength ranges
    if white:
        wavelength_range = np.array([meta.wave_min, meta.wave_max],
                                    dtype=float)
        wavelength_range = np.repeat(wavelength_range[np.newaxis],
                                     meta.nspecchan, axis=0)
    else:
        wsdata = np.array(meta.wave_low, dtype=float)
        wsdata = np.append(wsdata, meta.wave_hi[-1])
        wavelength_range = []
        for i in range(meta.nspecchan):
            wavelength_range.append([wsdata[i], wsdata[i+1]])
        wavelength_range = np.array(wavelength_range, dtype=float)

    # Load SPAM file
    # First column is wavelength in microns
    # Remaining 1-4 colums are LD parameters
    sld = np.genfromtxt(meta.spam_file, unpack=True)
    sld_wave = sld[0]

    num_ld_coef = sld.shape[0] - 1
    ld_coeffs = np.zeros((meta.nspecchan, num_ld_coef))
    for i in range(meta.nspecchan):
        # Find valid indices
        wl_bin = wavelength_range[i]
        ii = (sld_wave >= wl_bin[0]) & (sld_wave <= wl_bin[1])
        # Average limb-darkening coefficients for each bin
        for j in range(num_ld_coef):
            ld_coeffs[i, j] = np.mean(sld[j+1, ii])

    # Create list of NaNs
    nan1 = np.empty([meta.nspecchan, 1])*np.nan
    nan2 = np.empty([meta.nspecchan, 2])*np.nan
    nan3 = np.empty([meta.nspecchan, 3])*np.nan
    nan4 = np.empty([meta.nspecchan, 4])*np.nan
    ld_list = [nan1, nan2, nan3, nan4]
    # Replace relevant item with actual values
    ld_list[num_ld_coef-1] = ld_coeffs
    return ld_list


def phoenix_rescaled(mus, I_mu, n_interp=50, edge_buffer=4):
    """Rescale the Phoenix spherical-model mu grid before fitting.

    Phoenix intensity profiles contain very sharp, low-mu limb points that can
    make the original grid difficult to fit with a limb-darkening law. This
    function applies the common spherical-grid rescaling

        mu_scaled = (mu - mu_cri) / (1 - mu_cri)

    where ``mu_cri`` is selected just inside the largest intensity-gradient
    point, then interpolates the rescaled profile onto a fixed 0..1 mu grid.

    Parameters
    ----------
    mus : array-like
        Original mu values from the Phoenix model grid.
    I_mu : array-like
        Intensity values corresponding to ``mus``.
    n_interp : int, optional
        Number of points to use when interpolating onto the rescaled 0..1 mu
        grid. Defaults to 50.
    edge_buffer : int, optional
        Number of points to move back from the largest intensity-gradient index
        when selecting the critical mu value. Defaults to 4.

    Returns
    -------
    interp_mus : ndarray
        Interpolated mu values on the uniform 0..1 grid.
    interp_I_mu : ndarray
        Interpolated intensities evaluated at ``interp_mus``.
    mu_cri : float
        The critical mu value used for the rescaling transformation.
    """
    mus = np.asarray(mus, dtype=float)
    I_mu = np.asarray(I_mu, dtype=float)

    finite = np.isfinite(mus) & np.isfinite(I_mu)
    mus = mus[finite]
    I_mu = I_mu[finite]
    if mus.size < 4:
        raise ValueError(
            "Need at least four finite Phoenix mu points to rescale the grid."
        )

    dy_dx = np.gradient(I_mu, mus)
    max_derivative_index = int(np.nanargmax(dy_dx))
    mu_cri_index = max(max_derivative_index - edge_buffer, 0)
    mu_cri = mus[mu_cri_index]
    if (not np.isfinite(mu_cri)) or np.isclose(mu_cri, 1.0):
        raise ValueError(
            "Could not identify a valid Phoenix critical mu for rescaling."
        )

    mu_scaled = (mus - mu_cri) / (1.0 - mu_cri)
    good = (np.isfinite(mu_scaled) & np.isfinite(I_mu) &
            (mu_scaled > 0.0) & (mu_scaled <= 1.0 + 1e-12))
    if np.sum(good) < 4:
        raise ValueError(
            "Too few Phoenix mu points remain after rescaling; try reducing "
            "PHOENIX_EDGE_BUFFER."
        )

    x = mu_scaled[good]
    y = I_mu[good]
    order = np.argsort(x)
    x = x[order]
    y = y[order]
    x, unique = np.unique(x, return_index=True)
    y = y[unique]

    interp_kind = 'cubic' if x.size >= 4 else 'linear'
    intensity_interp = interp1d(x, y, kind=interp_kind,
                                fill_value='extrapolate',
                                bounds_error=False)
    interp_mus = np.linspace(0.0, 1.0, n_interp)
    interp_I_mu = intensity_interp(interp_mus)

    return interp_mus, interp_I_mu, mu_cri
