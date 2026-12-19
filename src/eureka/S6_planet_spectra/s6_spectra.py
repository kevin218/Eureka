
import json
import os
import re
import time as time_pkg
from copy import copy, deepcopy
from glob import glob
from types import SimpleNamespace

import jax
import numpy as np
import pandas as pd
from astraeus import xarrayIO as xrio
from astropy import constants, units
from matplotlib.pyplot import rcParams
from scipy.special import ndtr
from tqdm import tqdm

try:
    from harmonica import HarmonicaTransit
except ModuleNotFoundError:
    # Harmonica hasn't been installed
    HarmonicaTransit = None

from ..lib import astropytable, logedit, util
from ..lib import manageevent as me
from ..lib.readEPF import Parameters
from ..S5_lightcurve_fitting.jax_models.AstroModel import (
    eclipse_midpoint_jax, orbital_phase_jax)
from ..S5_lightcurve_fitting.jax_models.JaxoplanetStarryModels import (
    build_planet_surface, planet_surface_flux)
from ..S5_lightcurve_fitting.jax_models.QuasiLambertianPhaseCurve import (
    quasi_lambertian_flux)
from ..S5_lightcurve_fitting.jax_models.SinusoidPhaseCurve import (
    sinusoidal_flux)
from ..S5_lightcurve_fitting.models.PoetModels import poet_phase_flux
from ..version import version
from . import plots_s6 as plots
from .s6_meta import S6MetaClass

POSTERIOR_SAMPLERS = ('dynamicdynesty', 'dynesty', 'jaxns', 'emcee', 'nuts')
THREE_SIGMA_QUANTILE = ndtr(3.)


def plot_spectra(eventlabel, ecf_path=None, s5_meta=None, input_meta=None):
    '''Gathers together different wavelength fits and makes
    transmission/emission spectra.

    Parameters
    ----------
    eventlabel : str
        The unique identifier for these data.
    ecf_path : str; optional
        The absolute or relative path to where ecfs are stored.
        Defaults to None which resolves to './'.
    s5_meta : eureka.lib.readECF.MetaClass; optional
        The metadata object from Eureka!'s S5 step (if running S5
        and S6 sequentially). Defaults to None.
    input_meta : eureka.lib.readECF.MetaClass; optional
        An optional input metadata object, so you can manually edit the meta
        object without having to edit the ECF file.

    Returns
    -------
    meta : eureka.lib.readECF.MetaClass
        The metadata object with attributes added by S6.
    lc : Astraeus object
        Data object of time-like arrays (light curve).
    '''
    s5_meta = deepcopy(s5_meta)
    input_meta = deepcopy(input_meta)

    if input_meta is None:
        # Load Eureka! control file and store values in Event object
        ecffile = 'S6_' + eventlabel + '.ecf'
        meta = S6MetaClass(ecf_path, ecffile)
    else:
        meta = S6MetaClass(**input_meta.__dict__)

    meta.version = version
    meta.eventlabel = eventlabel
    meta.datetime = time_pkg.strftime('%Y-%m-%d')

    if s5_meta is None:
        # Locate the old MetaClass savefile, and load new ECF into
        # that old MetaClass
        s5_meta, meta.inputdir, meta.inputdir_raw = \
            me.findevent(meta, 'S5', allowFail=False)
    else:
        # Running these stages sequentially, so can safely assume
        # the path hasn't changed
        meta.inputdir = s5_meta.outputdir
        meta.inputdir_raw = meta.inputdir[len(meta.topdir):]

    meta = S6MetaClass(**me.mergeevents(meta, s5_meta).__dict__)
    meta.set_defaults()
    meta = me.filter_allapers_inputdir(meta)

    if not meta.allapers:
        # The user indicated in the ecf that they only want to consider one
        # aperture in which case the code will consider only the one which
        # made s5_meta. Alternatively, if S4 or S5 was run without allapers,
        # S6 will already only consider that one
        meta.spec_hw_range = [meta.spec_hw, ]
        meta.bg_hw_range = [meta.bg_hw, ]

    # Create directories for Stage 6 outputs
    # Cache the clean base dir since meta.outputdir_raw gets overwritten
    # below each time meta.outputdir is set to a per-pair directory
    base_outputdir_raw = meta.outputdir_raw
    meta.run_s6 = None
    for spec_hw_val, bg_hw_val in me.get_allapers_pairs(meta):
        # Directory structure should not use expanded HW values
        spec_hw_val, bg_hw_val = util.get_unexpanded_hws(
            meta.expand, spec_hw_val, bg_hw_val)
        meta.run_s6 = util.makedirectory(
            meta, 'S6', meta.run_s6, ap=spec_hw_val, bg=bg_hw_val,
            outputdir_raw=base_outputdir_raw)

    allapers_pairs = me.get_allapers_pairs(meta)
    for spec_hw_val in meta.spec_hw_range:
        for bg_hw_val in meta.bg_hw_range:
            if (spec_hw_val, bg_hw_val) not in allapers_pairs:
                continue

            t0 = time_pkg.time()

            # Load in the S5 metadata used for this particular aperture pair
            if (meta.data_format == 'eureka' and
                    (meta.spec_hw != spec_hw_val or meta.bg_hw != bg_hw_val)):
                meta.spec_hw = spec_hw_val
                meta.bg_hw = bg_hw_val
                meta = load_specific_s5_meta_info(meta)
            elif meta.data_format != 'eureka':
                meta.spec_hw = spec_hw_val
                meta.bg_hw = bg_hw_val

            # Directory structure should not use expanded HW values
            spec_hw_val, bg_hw_val = util.get_unexpanded_hws(
                meta.expand, spec_hw_val, bg_hw_val)
            # Get the directory for Stage 6 processing outputs
            meta.outputdir = util.pathdirectory(
                meta, 'S6', meta.run_s6, ap=spec_hw_val, bg=bg_hw_val,
                outputdir_raw=base_outputdir_raw)

            # Copy existing S5 log file and resume log
            meta.s6_logname = meta.outputdir+'S6_'+meta.eventlabel+'.log'
            log = logedit.Logedit(meta.s6_logname, read=meta.s5_logname)
            log.writelog("\nStarting Stage 6: Plot Spectra\n")
            log.writelog(f"Eureka! Version: {meta.version}", mute=True)
            log.writelog(f"Input directory: {meta.inputdir}")
            log.writelog(f"Output directory: {meta.outputdir}")
            me.log_allapers_inputdir_glob(meta, log)

            # Copy ecf
            log.writelog('Copying S6 control file')
            meta.copy_ecf()

            # Get the wavelength values
            meta.wave_low = np.array(meta.wave_low)
            meta.wave_hi = np.array(meta.wave_hi)
            meta.wavelengths = np.mean(np.append(meta.wave_low.reshape(1, -1),
                                       meta.wave_hi.reshape(1, -1), axis=0),
                                       axis=0)
            meta.wave_errs = (meta.wave_hi-meta.wave_low)/2

            # FINDME: For now this is assuming that the data is in units of
            # microns We should add something to S3 that notes what the units
            # of the wavelength were in the FITS file
            meta.wavelengths *= units.um.to(meta.x_unit,
                                            equivalencies=units.spectral())
            meta.wave_errs *= units.um.to(meta.x_unit,
                                          equivalencies=units.spectral())
            physical_type = str(meta.x_unit.physical_type).title()
            if physical_type == 'Length':
                physical_type = 'Wavelength'
            label_unit = meta.x_unit.name
            if label_unit == 'um':
                label_unit = r'$\mu$m'
            meta.xlabel = physical_type+' ('+label_unit+')'

            fit_methods = meta.fit_method

            zipped_vals = zip(meta.y_params, meta.y_scalars, meta.y_labels,
                              meta.y_label_units)
            for vals in zipped_vals:
                (meta.y_param, meta.y_scalar,
                 meta.y_label, meta.y_label_unit) = vals
                log.writelog(f'Plotting {meta.y_param}...')

                meta.y_param_basic = meta.y_param.split('_pl')[0]
                meta.y_param_basic = meta.y_param_basic.split('_ch')[0]
                meta.y_param_basic = meta.y_param_basic.split('^')[0]
                if meta.y_param[-2:] == '^2':
                    meta.y_param_basic += '^2'

                # Figure out which channel we're working with
                channelNumber = meta.y_param.split('_ch')[-1]
                channelNumber = channelNumber.split('_pl')[0]
                channelNumber = channelNumber.split('^')[0]
                if channelNumber.isnumeric():
                    channelNumber = int(channelNumber)
                else:
                    channelNumber = 0
                meta.channelNumber = channelNumber

                # Figure out which planet we're working with
                planetNumber = meta.y_param.split('_pl')[-1]
                planetNumber = planetNumber.split('_ch')[0]
                planetNumber = planetNumber.split('^')[0]
                if planetNumber.isnumeric():
                    planetNumber = int(planetNumber)
                else:
                    # This is a parameter that changes with planet
                    planetNumber = 0
                meta.planetNumber = planetNumber

                meta.spectrum_median = None
                meta.spectrum_err = None
                meta.upper_limits = False

                # Read in S5 fitted values
                if meta.y_param_basic == 'fn':
                    # Compute nightside flux
                    meta = compute_fn(meta, log, fit_methods)
                elif meta.y_param_basic == 'fp':
                    # Compute dayside flux
                    meta = compute_fp(meta, log, fit_methods)
                elif 'offset_order' in meta.y_param:
                    # Compute phase curve offset of given order
                    meta = compute_offset(meta, log, fit_methods)
                elif 'amp_order' in meta.y_param:
                    # Compute phase curve amplitude of given order
                    meta = compute_amp(meta, log, fit_methods)
                elif 'pc_offset' in meta.y_param:
                    # Compute phase curve offset from all orders
                    meta = compute_pc_offset(meta, log, fit_methods)
                elif 'pc_amp' in meta.y_param:
                    # Compute phase curve amplitude from all orders
                    meta = compute_pc_amp(meta, log, fit_methods)
                elif 'morning_limb' in meta.y_param:
                    # Compute Harmonica's planet transmission strings
                    meta = compute_strings(meta, log, fit_methods,
                                           limb='morning')
                elif 'evening_limb' in meta.y_param:
                    # Compute Harmonica's planet transmission strings
                    meta = compute_strings(meta, log, fit_methods,
                                           limb='evening')
                else:
                    # Just load the parameter
                    if meta.sharedp:
                        meta = parse_s5_saves(meta, log, fit_methods, 'shared')
                    else:
                        meta = parse_unshared_saves(meta, log, fit_methods)

                if ((meta.spectrum_median is None)
                        or all(x is None for x in meta.spectrum_median)):
                    # The parameter could not be found - skip it
                    continue

                # Manipulate fitted values if needed
                if (meta.y_param_basic[:2] == 'rp' and
                        meta.y_param_basic[-2:] == '^2'):
                    meta = compute_transit_depth(meta)
                elif meta.y_param_basic in ['1/r1', '1/r3']:
                    meta = compute_timescale(meta)

                planetSuffix = getPlanetSuffix(meta)
                channelSuffix = getChannelSuffix(meta)

                if meta.y_label is None:
                    # Provide some default formatting
                    if (meta.y_param_basic[:2] == 'rp' and
                            meta.y_param_basic[-2:] == '^2'):
                        # Transit depth
                        suffix = planetSuffix+channelSuffix
                        meta.y_label = '$(R_{\\rm p'+suffix+'}/R_{\\rm *})^2$'
                    elif meta.y_param_basic[:2] == 'rp':
                        # Radius ratio
                        suffix = planetSuffix+channelSuffix
                        meta.y_label = '$R_{\\rm p'+suffix+'}/R_{\\rm *}$'
                    elif meta.y_param_basic in ['fp', 'fpfs']:
                        # Eclipse depth
                        suffix = planetSuffix+channelSuffix
                        meta.y_label = '$F_{\\rm p'+suffix+',day}/F_{\\rm *}$'
                    elif meta.y_param_basic == 'fn':
                        # Nightside emission
                        suffix = planetSuffix+channelSuffix
                        meta.y_label = ('$F_{\\rm p'+suffix + ',night'
                                        '}/F_{\\rm *}$')
                    elif meta.y_param_basic == 't0':
                        # Time of transit
                        suffix = planetSuffix+channelSuffix
                        meta.y_label = '$t_{\\rm 0'+suffix+'}$'
                    elif meta.y_param_basic == 'AmpSin1':
                        # Sine amplitude
                        suffix = planetSuffix+channelSuffix
                        meta.y_label = 'Amplitude of $\\sin(\\phi)$'+suffix
                    elif meta.y_param_basic == 'AmpSin2':
                        # Sine2 amplitude
                        suffix = planetSuffix+channelSuffix
                        meta.y_label = 'Amplitude of $\\sin(2\\phi)$'+suffix
                    elif meta.y_param_basic == 'AmpCos1':
                        # Cosine amplitude
                        suffix = planetSuffix+channelSuffix
                        meta.y_label = 'Amplitude of $\\cos(\\phi)$'+suffix
                    elif meta.y_param_basic == 'AmpCos2':
                        # Cosine2 amplitude
                        suffix = planetSuffix+channelSuffix
                        meta.y_label = 'Amplitude of $\\cos(2\\phi)$'+suffix
                    elif meta.y_param_basic == 'pc_offset':
                        # Phase Curve Offset, first order
                        suffix = planetSuffix+channelSuffix
                        meta.y_label = 'Phase Curve Offset'+suffix
                        if meta.y_label_unit is None:
                            meta.y_label_unit = '($^{\\circ}$E)'
                    elif meta.y_param_basic == 'pc_amp':
                        # Phase Curve Amplitude, first order
                        suffix = planetSuffix+channelSuffix
                        meta.y_label = 'Phase Curve Amplitude'+suffix
                    elif meta.y_param_basic[:12] == 'offset_order':
                        # Phase Curve Offset, nth order
                        suffix = planetSuffix+channelSuffix
                        meta.y_label = (f'Order {meta.y_param_basic[12:]}\n' +
                                        'Phase Curve Offset' + suffix)
                        if meta.y_label_unit is None:
                            meta.y_label_unit = '($^{\\circ}$E)'
                    elif meta.y_param_basic[:9] == 'amp_order':
                        # Phase Curve Amplitude, nth order
                        suffix = planetSuffix+channelSuffix
                        meta.y_label = (f'Order {meta.y_param_basic[9:]}\n' +
                                        'Phase Curve Amplitude' + suffix)
                    elif meta.y_param_basic in [f'u{i}' for i in range(1, 5)]:
                        # Limb darkening parameter
                        suffix = channelSuffix
                        meta.y_label = '$u_{\\rm '+meta.y_param_basic[-1]+'}$'
                        # Figure out which limb darkening law was used
                        epf_name = glob(meta.inputdir+'*.epf')[0]
                        with open(epf_name, 'r') as file:
                            for line in file.readlines():
                                if line.startswith('limb_dark'):
                                    limb_law = line.split()[1]
                        # Remove the quotation marks
                        limb_law = limb_law[1:-1]
                        if limb_law == 'kipping2013':
                            limb_law = 'Kipping (2013)'
                        meta.y_label += ' for '+limb_law+suffix
                    elif meta.y_param_basic in [f'c{i}' for i in range(0, 10)]:
                        # Polynomial in time coefficient
                        suffix = channelSuffix
                        meta.y_label = ('$c_{\\rm '+meta.y_param_basic[1:] +
                                        '}$'+suffix)
                    elif meta.y_param_basic in [f'r{i}' for i in range(6)]:
                        # Exponential ramp parameters
                        suffix = channelSuffix
                        meta.y_label = ('$r_{\\rm '+meta.y_param_basic[1:] +
                                        '}$'+suffix)
                    elif meta.y_param_basic in ['1/r1', '1/r3']:
                        # Exponential ramp timescales
                        suffix = channelSuffix
                        meta.y_label = ('$1/r_{\\rm '+meta.y_param_basic[-1] +
                                        '}$'+suffix)
                    else:
                        meta.y_label = meta.y_param

                if meta.y_label_unit is None:
                    if meta.y_scalar == 1e6:
                        meta.y_label_unit = ' (ppm)'
                    elif meta.y_scalar == 100:
                        meta.y_label_unit = r' (%)'
                    elif meta.y_scalar != 1:
                        meta.y_label_unit = f' * {meta.y_scalar}'
                    else:
                        meta.y_label_unit = ''
                elif meta.y_label_unit[0] != ' ':
                    # Make sure there's a leading space for proper formatting
                    meta.y_label_unit = ' '+meta.y_label_unit

                if (rcParams['text.usetex'] and
                        (meta.y_label_unit.count(r'\%') !=
                         meta.y_label_unit.count('%'))):
                    # Need to escape % with \ for LaTeX
                    meta.y_label_unit = meta.y_label_unit.replace('%', r'\%')

                # Add any units to the y label
                meta.y_label += meta.y_label_unit

                if meta.model_spectrum is not None:
                    model_x, model_y = load_model(meta, log, meta.x_unit)
                else:
                    model_x = None
                    model_y = None

                # Make the spectrum plot
                if meta.isplots_S6 >= 1:
                    plots.plot_spectrum(meta, model_x, model_y, meta.y_scalar,
                                        meta.y_label, meta.xlabel)

                # Should we also make the scale_height version of the figure?
                make_fig6301 = (meta.isplots_S6 >= 3 and meta.has_fig6301reqs
                                and meta.y_param[:2] == 'rp')
                if make_fig6301:
                    # Make spectrum plot with scale height on the 2nd y-axis
                    scale_height = compute_scale_height(meta, log)
                    plots.plot_spectrum(meta, model_x, model_y, meta.y_scalar,
                                        meta.y_label, meta.xlabel,
                                        scale_height, meta.planet_R0)

                save_table(meta, log)

            # Copy S5 text files to a single h5 file
            meta, lc = convert_s5_LC(meta, log)

            # make citations for current stage
            util.make_citations(meta, 6)

            # Save results
            log.writelog('Saving results')
            fname = meta.outputdir+'S6_'+meta.eventlabel+"_Meta_Save"
            me.saveevent(meta, fname, save=[])

            # Calculate total time
            total = (time_pkg.time() - t0) / 60.
            log.writelog('\nTotal time (min): ' + str(np.round(total, 2)))

            log.closelog()

    return meta, lc


def _select_s5_fitter(meta, fit_methods):
    """Select the Stage 5 result files to use in Stage 6.

    Parameters
    ----------
    meta : S6MetaClass
        Stage 6 metadata. When ``dynesty`` is requested,
        ``meta.run_dynamic`` selects between its dynamic and static output.
    fit_methods : str or iterable of str
        Stage 5 method names. A string may use the comma-separated ECF
        syntax with optional brackets and quotes.

    Returns
    -------
    str
        Method label used in Stage 5 filenames. Precedence is dynesty
        (including dynamic dynesty), jaxns, emcee, nuts, lsq, lsq_jax,
        optimistix, and exoplanet, regardless of the order in
        ``fit_methods``.

    Raises
    ------
    ValueError
        If no method in ``fit_methods`` is recognized.
    """
    if isinstance(fit_methods, str):
        fit_methods = fit_methods.strip().strip('[]').split(',')
    methods = {name.strip().strip("'\"") for name in fit_methods}
    if 'dynesty' in methods:
        return 'dynamicdynesty' if meta.run_dynamic else 'dynesty'
    for fitter in POSTERIOR_SAMPLERS + ('lsq', 'lsq_jax', 'optimistix',
                                       'exoplanet'):
        if fitter in methods:
            return fitter
    raise ValueError(f'No recognized fitters in fit_methods = {fit_methods}')


def _saved_parameter_key(name, keys):
    """Find a saved parameter, accepting both spellings of Ylm names."""
    canonical = util.canonical_harmonic_name(name)
    if canonical in keys:
        return canonical
    if name in keys:
        return name
    return next((key for key in keys
                 if util.canonical_harmonic_name(key) == canonical), None)


def _spectrum_parameter_keys(name, full_keys, meta, channel_key):
    """Resolve saved names in spectral channel order."""
    canonical = util.canonical_harmonic_name(name)
    if (channel_key == 'shared' and
            re.fullmatch(r'Y\d+_-?\d+(?:_pl\d+)?', canonical)):
        saved = SimpleNamespace(dict=util.canonicalize_harmonic_parameters(
            dict.fromkeys(full_keys)))
        groups = getattr(meta, 'wl_groups', None)
        return [_saved_parameter_key(util.resolve_param_key(
            canonical, saved, channel=channel,
            wl=groups[channel] if groups is not None else 0), full_keys)
                for channel in range(meta.nspecchan)]

    candidates = [f'{name}_ch{c}' if c else name
                  for c in range(meta.nspecchan)]
    keys = [_saved_parameter_key(key, full_keys) for key in candidates]
    return [key for key in keys if key is not None]


def parse_s5_saves(meta, log, fit_methods, channel_key='shared'):
    """Read parameter estimates and errors from a Stage 5 fit summary CSV.

    Parameters
    ----------
    meta : eureka.lib.readECF.MetaClass
        Stage 6 metadata with the input directory, requested parameter, and
        number of spectral channels.
    log : eureka.lib.logedit.Logedit
        Open log for reporting missing parameters.
    fit_methods : sequence of str
        Stage 5 fitters that produced the available summaries.
    channel_key : str, optional
        Saved file suffix such as ``'ch0'`` or ``'shared'``.

    Returns
    -------
    meta : eureka.lib.readECF.MetaClass
        The same metadata object. When the parameter is found, sets
        ``spectrum_median`` to its estimates and ``spectrum_err`` to a
        two-row array of lower and upper errors. Point fits have NaN errors.

    Raises
    ------
    FileNotFoundError
        The expected summary file is missing.
    ValueError
        None of the supplied fitters has a supported save format.
    """
    if (meta.y_param_basic[:2] == 'rp' and
            meta.y_param_basic[-2:] == '^2'):
        y_param = meta.y_param[:-2]
    elif meta.y_param_basic in ['1/r1', '1/r3']:
        y_param = meta.y_param[2:]
    else:
        y_param = meta.y_param

    fitter = _select_s5_fitter(meta, fit_methods)

    fname = f'S5_{fitter}_fitparams_{channel_key}.csv'
    fitted_values = pd.read_csv(meta.inputdir+fname, escapechar='#',
                                skipinitialspace=True)
    full_keys = list(fitted_values['Parameter'])
    keys = _spectrum_parameter_keys(y_param, full_keys, meta, channel_key)
    if all(key is None for key in keys):
        log.writelog(f'  Parameter {y_param} was not in the list of '
                     'fitted parameters which includes:\n  ['
                     + ', '.join(full_keys)+']')
        log.writelog(f'  Skipping {y_param}')
        return meta

    lowers = []
    uppers = []
    medians = []

    if fitter in POSTERIOR_SAMPLERS:
        for key in keys:
            if key is None:
                lowers.append(np.nan)
                uppers.append(np.nan)
                medians.append(np.nan)
                continue
            ind = full_keys.index(key)
            lowers.append(fitted_values["50th"][ind]
                          - fitted_values["16th"][ind])
            uppers.append(fitted_values["84th"][ind]
                          - fitted_values["50th"][ind])
            medians.append(fitted_values["50th"][ind])

        errs = np.array([lowers, uppers])
    else:
        column = '50th' if '50th' in fitted_values else 'Mean'
        medians = [np.nan if key is None else
                   fitted_values[column][full_keys.index(key)] for key in keys]
        # Point estimates have no posterior uncertainties.
        errs = np.full((2, len(medians)), np.nan)

    meta.spectrum_median = np.asarray(medians)
    meta.spectrum_err = errs

    return meta


def parse_unshared_saves(meta, log, fit_methods):
    """Load in the many S5 save files for an unshared fit.

    Parameters
    ----------
    meta : eureka.lib.readECF.MetaClass
        The current meta data object.
    log : logedit.Logedit
        The open log in which notes from this step can be added.
    fit_methods : list
        The fitting methods used in S5.

    Returns
    -------
    meta : eureka.lib.readECF.MetaClass
        The updated meta data object.
    """
    spectrum_median = []
    spectrum_err = []
    for channel in range(meta.nspecchan):
        ch_number = str(channel).zfill(len(str(meta.nspecchan)))
        channel_key = f'ch{ch_number}'
        try:
            meta = parse_s5_saves(meta, log, fit_methods, channel_key)
        except FileNotFoundError:
            # This channel was skipped or was all masked.
            # Insert NaNs in its place.
            spectrum_median.extend([np.nan,])
            spectrum_err.extend([[np.nan, np.nan]])
            continue
        if meta.spectrum_median is None:
            # Parameter wasn't found, so don't keep looking for it
            meta.spectrum_median = np.array([None for _ in
                                             range(meta.nspecchan)])
            meta.spectrum_err = np.array([None for _ in range(meta.nspecchan)])
            return meta
        spectrum_median.extend(meta.spectrum_median)
        spectrum_err.extend(meta.spectrum_err.T)

    meta.spectrum_median = np.array(spectrum_median)
    meta.spectrum_err = np.array(spectrum_err).T

    return meta


def compute_transit_depth(meta):
    """Convert the fitted rp values to transit depth.

    Parameters
    ----------
    meta : eureka.lib.readECF.MetaClass
        The current meta data object.

    Returns
    -------
    meta : eureka.lib.readECF.MetaClass
        The updated meta data object.
    """
    if not np.all(np.isnan(meta.spectrum_err)):
        lower = meta.spectrum_median - meta.spectrum_err[0, :]
        upper = meta.spectrum_median + meta.spectrum_err[1, :]

    meta.spectrum_median *= np.abs(meta.spectrum_median)

    if not np.all(np.isnan(meta.spectrum_err)):
        lower = meta.spectrum_median - lower*np.abs(lower)
        upper = upper*np.abs(upper) - meta.spectrum_median
        meta.spectrum_err = np.append(lower.reshape(1, -1),
                                      upper.reshape(1, -1), axis=0)

    return meta


def compute_timescale(meta):
    """Convert the fitted r1 or r3 value to a timescale.

    Parameters
    ----------
    meta : eureka.lib.readECF.MetaClass
        The current meta data object.

    Returns
    -------
    meta : eureka.lib.readECF.MetaClass
        The updated meta data object.
    """
    median = meta.spectrum_median
    if not np.all(np.isnan(meta.spectrum_err)):
        lower = meta.spectrum_err[0, :]
        upper = meta.spectrum_err[1, :]
        lower = 1/(median-lower) - 1/median
        upper = 1/median - 1/(median+upper)
        meta.spectrum_err = np.append(lower.reshape(1, -1),
                                      upper.reshape(1, -1), axis=0)
    meta.spectrum_median = 1/median

    return meta


def convert_s5_LC(meta, log):
    '''
    Loads spectroscopic light curves save files from S5 and write as
    single Xarray save file.

    Parameters
    ----------
    meta : eureka.lib.readECF.MetaClass
        The current meta data object.
    log : logedit.Logedit
        The open log in which notes from this step can be added.

    Returns
    -------
    meta : eureka.lib.readECF.MetaClass
        The updated meta data object.
    lc : Astraeus object
        Data object of time-like arrays (light curve).
    '''
    # Directory structure should not use expanded HW values
    spec_hw_val, bg_hw_val = util.get_unexpanded_hws(
        meta.expand, meta.spec_hw, meta.bg_hw)
    event_ap_bg = (meta.eventlabel+"_ap"+str(spec_hw_val) +
                   '_bg' + str(bg_hw_val))

    if meta.sharedp:
        niter = 1
    else:
        niter = meta.nspecchan
    wavelengths = np.unique(meta.wavelengths)
    lc_array_setup = False
    for ch in range(niter):
        # Get the channel key
        if meta.sharedp:
            channel_key = 'shared'
        else:
            nzfill = int(np.floor(np.log10(meta.nspecchan))+1)
            channel_key = 'ch'+str(ch).zfill(nzfill)

        # Load text file
        fname = f'S5_{event_ap_bg}_Table_Save_{channel_key}.txt'
        full_fname = meta.inputdir+fname
        try:
            lc_table = astropytable.readtable(full_fname)
        except FileNotFoundError:
            # This channel was skipped or was all masked.
            # We'll insert NaNs in its place lower down.
            continue

        # Assign known values to array
        lc_table.remove_column('wavelength')
        lc_table.remove_column('bin_width')
        if not lc_array_setup:
            lc_array_setup = True
            # Record time array
            time = lc_table['time']
            lc_table.remove_column('time')
            # Get remaining column names and number
            colnames = lc_table.colnames
            n_col = len(colnames)
            n_int = len(time)
            # Create numpy array to hold data
            lc_array = np.ones((n_col, niter, n_int))*np.nan
        else:
            lc_table.remove_column('time')
        # Assign remaining values to array
        for i, col in enumerate(lc_table.itercols()):
            lc_array[i, ch] = col.value

    # Create Xarray DataArrays and dictionary
    flux_units = 'Normalized'
    wave_units = meta.wave_units
    time_units = meta.time_units
    lc_da = []
    dict = {}
    for i in range(n_col):
        lc_da.append(xrio.makeLCDA(lc_array[i], wavelengths, time, flux_units,
                                   wave_units, time_units, name=colnames[i]))
        dict[colnames[i]] = lc_da[-1]

    # Create Xarray Dataset
    lc = xrio.makeDataset(dict)
    # Write to file
    meta.lc_filename_s6 = (meta.outputdir+'S6_'+event_ap_bg + "_LC")
    xrio.writeXR(meta.lc_filename_s6, lc)
    return meta, lc


def load_s5_saves(meta, log, fit_methods, n_samples=1):
    """Load a parameter's per-channel draws, using NaNs for absent results."""
    meta.fitter = _select_s5_fitter(meta, fit_methods)
    draws = [None] * meta.nspecchan
    name = util.canonical_harmonic_name(meta.y_param)
    for channel, parameters in _iter_fit_parameters(meta):
        if re.search(r'_(?:ch|wl)\d+$', name):
            key = name
        else:
            groups = getattr(meta, 'wl_groups', None)
            wl = groups[channel] if groups is not None else 0
            key = util.resolve_param_key(
                name, SimpleNamespace(dict=parameters), channel=channel, wl=wl)
        draws[channel] = _broadcast_parameter(parameters,
                                              parameters.get(key, np.nan))
    if meta.fitter not in POSTERIOR_SAMPLERS:
        return np.asarray([np.full(1, np.nan) if value is None else value
                           for value in draws])
    return [np.full(n_samples, np.nan) if value is None else value
            for value in draws]


def _read_fixed_parameters(meta, key, epf):
    """Load the fit's constants, with the archived EPF as a legacy fallback."""
    path = os.path.join(meta.inputdir, f'S5_{meta.fitter}_fixed_{key}.json')
    try:
        with open(path) as fd:
            return json.load(fd)
    except FileNotFoundError:
        return epf


def _iter_fit_parameters(meta):
    """Yield saved parameter mappings in spectral channel order."""
    epf = {}
    filename = getattr(meta, 'fit_par', None)
    if filename:
        try:
            parameters = Parameters(meta.inputdir, os.path.basename(filename))
        except FileNotFoundError:
            pass
        else:
            epf = {name: entry[0] for name, entry in parameters.dict.items()
                   if entry[1] in ('fixed', 'independent')}

    if meta.sharedp:
        files = [('shared', range(meta.nspecchan))]
    else:
        digits = len(str(meta.nspecchan))
        files = [(f'ch{channel:0{digits}d}', [channel])
                 for channel in range(meta.nspecchan)]

    for key, channels in files:
        fixed = _read_fixed_parameters(meta, key, epf)
        stem = os.path.join(meta.inputdir, f'S5_{meta.fitter}')
        if meta.fitter in POSTERIOR_SAMPLERS:
            dataset = xrio.readXR(f'{stem}_samples_{key}.h5', verbose=False)
            if dataset is not None:
                with dataset as ds:
                    # Build the mapping while the dataset is open. The channel
                    # calculation consumes any lazy draws before advancing.
                    variables = getattr(ds, 'data_vars', ds.variables)
                    saved = {name: ds[name] for name in variables}
                    parameters = util.canonicalize_harmonic_parameters(fixed)
                    parameters.update(util.canonicalize_harmonic_parameters(
                        saved))
                    for channel in channels:
                        yield channel, parameters
        else:
            try:
                table = pd.read_csv(f'{stem}_fitparams_{key}.csv',
                                    escapechar='#', skipinitialspace=True,
                                    index_col='Parameter')
            except FileNotFoundError:
                continue
            saved = table['50th' if '50th' in table else 'Mean'].to_dict()
            parameters = (util.canonicalize_harmonic_parameters(fixed) |
                          util.canonicalize_harmonic_parameters(saved))
            for channel in channels:
                yield channel, parameters


def _broadcast_parameter(parameters, value):
    """Expand a fixed value onto the joint draws of its fit."""
    values = np.asarray(value, dtype=float)
    if values.ndim:
        return values
    size = next((np.shape(draw)[0] for draw in parameters.values()
                 if np.ndim(draw)), 1)
    return np.full(size, values)


def _channel_suffixes(meta, channel):
    groups = getattr(meta, 'wl_groups', None)
    wl = groups[channel] if groups is not None else 0
    return util.orbital_parameter_suffixes(getattr(meta, 'planetNumber', 0),
                                           getattr(meta, 'channelNumber', 0)
                                           or channel, wl)


def _parameter_values(parameters, name, suffixes, default=None):
    value = next((parameters[name + suffix] for suffix in suffixes
                  if name + suffix in parameters), default)
    if value is None:
        return None
    return _broadcast_parameter(parameters, value)


def _resolved_draws(parameters, names, suffixes):
    group = util.resolve_parameter_group(parameters, names, suffixes)
    values = (value for value in group.values() if value is not None)
    value = next(values, None)
    return None if value is None else _broadcast_parameter(parameters, value)


def _harmonica_draws(meta, channel, parameters):
    """Load aligned radius and Fourier draws with the Stage 5 precedence."""
    suffixes = _channel_suffixes(meta, channel)
    rp = _resolved_draws(parameters, ('rp', 'rprs'), suffixes)
    names = ('a1', 'b1', 'a2', 'b2', 'a3', 'b3')
    if rp is None:
        return np.empty((0, len(names) + 1))
    columns = [rp] + [_parameter_values(parameters, name, suffixes, 0.)
                      for name in names]
    if any(column.shape != rp.shape for column in columns):
        raise ValueError(f'Harmonica channel {channel} has unaligned draws.')
    draws = np.column_stack(columns)
    return draws[np.isfinite(draws).all(axis=1)]


def compute_strings(meta, log, fit_methods, limb):
    """Compute a morning- or evening-limb transit depth spectrum.

    Evaluate the saved Harmonica draws on the selected angular interval,
    square the radii, and take percentiles of the mean depth of each draw. Each
    wavelength channel is evaluated with its own draws.

    Parameters
    ----------
    meta : eureka.lib.readECF.MetaClass
        Stage 6 metadata with the saved fits, selected planet and channel,
        full limb angle in degrees, and posterior draw stride.
    log : eureka.lib.logedit.Logedit
        Open log for reporting a spectrum with no usable radius draws.
    fit_methods : sequence of str
        Stage 5 fitters that were run.
    limb : {'morning', 'evening'}
        Limb to evaluate. The angular interval is centered at zero for the
        morning limb and at pi radians for the evening limb.

    Returns
    -------
    meta : eureka.lib.readECF.MetaClass
        Updated metadata with the selected ``fitter``, one transit depth per
        wavelength channel in ``spectrum_median``, and upper and lower
        errors in ``spectrum_err``. Unavailable channels have NaN values and
        point fits have NaN errors. Both spectrum attributes are None if no
        channel yields a usable depth.

    Raises
    ------
    ImportError
        Harmonica is unavailable.
    ValueError
        No supported fitter is present or a channel's saved radius and
        Fourier coefficients have incompatible draw shapes.
    """
    if HarmonicaTransit is None:
        raise ImportError("Could not import harmonica. Make sure it is "
                          "installed.")

    meta.fitter = _select_s5_fitter(meta, fit_methods)
    medians = np.full(meta.nspecchan, np.nan)
    errors = np.full((2, meta.nspecchan), np.nan)

    # Convert full angle in degrees to half angle in radians
    # e.g., an angle of 60 degrees spans -30 to +30 degrees
    rad = meta.strings_angle*np.pi/360
    if limb == 'morning':
        theta = np.linspace(-rad, rad, 100)
    elif limb == 'evening':
        theta = np.linspace(np.pi-rad, np.pi+rad, 100)

    ht = HarmonicaTransit()
    for channel, parameters in tqdm(_iter_fit_parameters(meta),
                                    total=meta.nspecchan):
        draws = _harmonica_draws(meta, channel, parameters)
        if not len(draws):
            continue
        ht.set_planet_transmission_string(draws[::meta.strings_stepsize])
        samples = ht.get_planet_transmission_string(theta)
        depth = np.mean(samples**2, axis=1)
        lower, median, upper = np.percentile(depth, [16., 50., 84.])
        medians[channel] = median
        if meta.fitter in POSTERIOR_SAMPLERS:
            errors[:, channel] = [median - lower, upper - median]

    if np.all(np.isnan(medians)):
        meta.spectrum_median = None
        meta.spectrum_err = None
        log.writelog(f'  No usable Harmonica radius draws for {meta.y_param}.')
    else:
        meta.spectrum_median = medians
        meta.spectrum_err = errors

    return meta


def _summarize_observable(meta, log, draws, *, limits=False, circular_order=0):
    """Reduce draws to per-channel medians and lower and upper errors."""
    median = np.full(meta.nspecchan, np.nan)
    errors = np.full((2, meta.nspecchan), np.nan)
    meta.upper_limits_3sig = np.full(meta.nspecchan, np.nan)
    meta.upper_limits_bool = np.zeros(meta.nspecchan, dtype=bool)
    for channel, values in draws:
        values = np.asarray(values)
        values = values[np.isfinite(values)]
        if not len(values):
            continue
        if circular_order:
            period = 360. / circular_order
            center = np.angle(np.mean(np.exp(2j * np.pi * values / period)))
            center *= period / (2. * np.pi)
            half_period = period / 2.
            values = center + (values - center + half_period) % period
            values -= half_period
        lower, middle, upper = np.percentile(values, [16., 50., 84.])
        median[channel] = (middle + period/2.) % period - period/2. \
            if circular_order else middle
        if meta.fitter in POSTERIOR_SAMPLERS:
            errors[:, channel] = [middle - lower, upper - middle]
            if limits:
                meta.upper_limits_bool[channel] = middle - 3*(middle-lower) < 0
                meta.upper_limits_3sig[channel] = np.quantile(
                    values, THREE_SIGMA_QUANTILE)

    meta.spectrum_median = median if np.any(np.isfinite(median)) else None
    meta.spectrum_err = errors if meta.spectrum_median is not None else None
    meta.upper_limits_ind = np.flatnonzero(meta.upper_limits_bool).tolist()
    meta.upper_limits = bool(meta.upper_limits_ind)
    if meta.upper_limits:
        log.writelog(f'  Upper limits reported for {meta.y_param} in channels '
                     f'{meta.upper_limits_ind}')
    if meta.spectrum_median is None:
        log.writelog(f'  No usable Stage 5 draws for {meta.y_param}.')
    return meta


def _planet_flux_draws(meta):
    for channel, parameters in _iter_fit_parameters(meta):
        flux = _resolved_draws(parameters, ('fp', 'fpfs'),
                               _channel_suffixes(meta, channel))
        if flux is not None:
            yield channel, flux


def compute_fp(meta, log, fit_methods):
    """Summarize the fitted eclipse flux for each spectral channel."""
    meta.fitter = _select_s5_fitter(meta, fit_methods)
    return _summarize_observable(meta, log, _planet_flux_draws(meta),
                                 limits=True)


@jax.jit
def _starry_flux(harmonics, flux, theta):
    """Evaluate an unocculted starry map for each aligned posterior draw."""
    def evaluate(coeffs, fp, angles):
        return planet_surface_flux(build_planet_surface(coeffs, fp), angles)

    return jax.vmap(evaluate)(harmonics, flux, theta)


def _phase_curve(parameters, suffixes, models, phase_grid, stride=1):
    """Return disk-integrated flux at transit or over a full orbit."""
    def get(name, default=None):
        values = _parameter_values(parameters, name, suffixes, default)
        return values[::stride] if values is not None else None

    starry = 'starry' in models
    sinusoid = 'sinusoid_pc' in models
    quasi = 'quasilambert_pc' in models
    poet = 'poet_pc' in models
    fp = _resolved_draws(parameters, ('fp', 'fpfs'), suffixes)
    if fp is None:
        # Match the Stage 5 normalization for phase-only models.
        if not (sinusoid or quasi or poet) or starry:
            return None
        fp = _broadcast_parameter(parameters, 1.)
    fp = fp[::stride]
    if not (starry or sinusoid or quasi or poet):
        return None

    ecc_group = util.resolve_parameter_group(
        parameters, ('ecc', 'ecosw', 'esinw'), suffixes)
    if ecc_group['ecc'] is None:
        # A more specific vector component may inherit its companion.
        vector = [
            _broadcast_parameter(parameters, value)[::stride]
            if value is not None else get(name, 0.)
            for name, value in ecc_group.items() if name != 'ecc']
        ecc = np.hypot(*vector)
        omega = np.arctan2(vector[1], vector[0])
    else:
        ecc = _broadcast_parameter(parameters, ecc_group['ecc'])[::stride]
        omega = np.deg2rad(get('w', 90.))

    orbit = dict(ecc=ecc[:, None], w_rad=omega[:, None],
                 per=get('per', 1.)[:, None], t0=get('t0', 0.)[:, None])
    epoch = get('t_secondary')
    if epoch is not None:
        orbit['t_secondary'] = epoch[:, None]
    eclipse = eclipse_midpoint_jax(orbit)

    if phase_grid is None:
        mean_phase = 2. * np.pi * (orbit['t0'] - eclipse) / orbit['per']
        true_phase = orbital_phase_jax(orbit, orbit['t0'])
    else:
        mean_phase = np.broadcast_to(phase_grid, (len(fp), len(phase_grid)))
        # Starry rotates uniformly in time. Any additional phase function
        # must be evaluated at the same time as the rotating map.
        true_phase = (orbital_phase_jax(
            orbit, eclipse + orbit['per'] * mean_phase / (2. * np.pi))
                      if starry else mean_phase)

    if starry:
        harmonics = {}
        bases = {re.sub(r'(?:_(?:pl|ch|wl)\d+)+$', '', key)
                 for key in parameters}
        for name in sorted(bases):
            match = re.fullmatch(r'Y(\d+)_(-?\d+)', name)
            if match:
                value = get(name)
                if value is not None:
                    harmonics[tuple(map(int, match.groups()))] = value
        # Limit device memory for long posterior chains and fine phase grids.
        blocks = []
        for start in range(0, len(fp), 256):
            sl = slice(start, start + 256)
            coeffs = {key: value[sl] for key, value in harmonics.items()}
            blocks.append(np.asarray(_starry_flux(
                coeffs, fp[sl], mean_phase[sl])))
        flux = np.concatenate(blocks, axis=0)
    else:
        flux = fp[:, None]

    if sinusoid:
        coefficients = [get(name, 0.)[:, None] for name in
                        ('AmpCos1', 'AmpSin1', 'AmpCos2', 'AmpSin2')]
        flux = flux * sinusoidal_flux(true_phase, *coefficients)
    if quasi:
        flux = flux * quasi_lambertian_flux(
            true_phase, get('quasi_gamma', 0.)[:, None],
            get('quasi_offset', 0.)[:, None])
    if poet:
        coefficients = [get(name, 0.)[:, None] for name in
                        ('cos1_amp', 'cos1_off', 'cos2_amp', 'cos2_off')]
        flux = flux * np.asarray(poet_phase_flux(mean_phase, *coefficients))
    return np.asarray(flux)


def _phase_observable_draws(meta, models, observable, order):
    if observable == 'nightside':
        grid, stride = None, 1
    else:
        grid = np.linspace(-np.pi, np.pi, meta.pc_nstep, endpoint=False)
        stride = meta.pc_stepsize
    for channel, parameters in _iter_fit_parameters(meta):
        flux = _phase_curve(parameters, _channel_suffixes(meta, channel),
                            models, grid, stride)
        if flux is None:
            continue
        if observable == 'nightside':
            values = flux[:, 0]
        elif order:
            cos = 2. * np.mean(flux * np.cos(order * grid), axis=1)
            sin = 2. * np.mean(flux * np.sin(order * grid), axis=1)
            amp = 2. * np.hypot(cos, sin)
            values = amp
            if observable == 'offset':
                threshold = 1e-12 * np.max(np.abs(flux), axis=1)
                values = np.where(amp > threshold,
                                  -np.rad2deg(np.arctan2(sin, cos))/order,
                                  np.nan)
        elif observable == 'amplitude':
            values = np.ptp(flux, axis=1)
        else:
            threshold = 1e-12 * np.max(np.abs(flux), axis=1)
            values = np.where(np.ptp(flux, axis=1) > threshold,
                              -np.rad2deg(grid[np.argmax(flux, axis=1)]),
                              np.nan)
        yield channel, values


def _summarize_phase(meta, log, fit_methods, observable, *, order=0,
                     models=None):
    meta.fitter = _select_s5_fitter(meta, fit_methods)
    if models is None:
        models = getattr(meta, 'run_myfuncs', ())
    return _summarize_observable(
        meta, log, _phase_observable_draws(meta, models, observable, order),
        limits=observable == 'nightside' and
        getattr(meta, 'force_positivity', False),
        circular_order=(order or 1) if observable == 'offset' else 0)


def compute_fn(meta, log, fit_methods):
    """Report the unocculted planet flux at inferior conjunction."""
    return _summarize_phase(meta, log, fit_methods, 'nightside')


def compute_offset(meta, log, fit_methods):
    """Report the peak offset of the requested phase-curve harmonic."""
    order = 2 if 'offset_order2' in meta.y_param else 1
    return _summarize_phase(meta, log, fit_methods, 'offset', order=order)


def compute_amp(meta, log, fit_methods):
    """Report the peak-to-peak amplitude of the requested harmonic."""
    order = 2 if 'amp_order2' in meta.y_param else 1
    return _summarize_phase(meta, log, fit_methods, 'amplitude', order=order)


def compute_pc_offset(meta, log, fit_methods):
    """Report the fitted phase curve's peak offset before eclipse."""
    return _summarize_phase(meta, log, fit_methods, 'offset')


def compute_pc_amp(meta, log, fit_methods):
    """Report the fitted phase curve's maximum minus minimum flux."""
    return _summarize_phase(meta, log, fit_methods, 'amplitude')


def compute_pc_offset_poet(meta, log, fit_methods):
    return _summarize_phase(meta, log, fit_methods, 'offset',
                            models=('poet_pc',))


def compute_pc_amp_poet(meta, log, fit_methods):
    return _summarize_phase(meta, log, fit_methods, 'amplitude',
                            models=('poet_pc',))


def compute_fn_poet(meta, log, fit_methods):
    return _summarize_phase(meta, log, fit_methods, 'nightside',
                            models=('poet_pc',))


def compute_scale_height(meta, log):
    """Compute the atmospheric scale height for a planet.

    Parameters
    ----------
    meta : eureka.lib.readECF.MetaClass
        The current meta data object.
    log : logedit.Logedit
        The open log in which notes from this step can be added.

    Returns
    -------
    meta : eureka.lib.readECF.MetaClass
        The updated meta data object.
    """
    if meta.planet_Rad is None:
        meta.planet_Rad = meta.spectrum_median
        if (meta.y_param_basic[:2] == 'rp' and
                meta.y_param_basic[-2:] == '^2'):
            meta.planet_Rad = np.sqrt(meta.planet_Rad)
        meta.planet_Rad = np.nanmean(meta.planet_Rad)
        meta.planet_Rad *= (meta.star_Rad*constants.R_sun /
                            constants.R_jup).si.value
    if meta.planet_R0 is not None:
        meta.planet_R0 *= (constants.R_jup/(meta.star_Rad *
                                            constants.R_sun)).si.value
    meta.planet_g = ((constants.G*meta.planet_Mass*constants.M_jup) /
                     (meta.planet_Rad*constants.R_jup)**2).si.value
    log.writelog(f'  Calculated g={np.round(meta.planet_g, 2)} m/s^2 '
                 f'with Rp={np.round(meta.planet_Rad, 2)} R_jup '
                 f'and Mp={meta.planet_Mass} M_jup')
    scale_height = (constants.k_B*(meta.planet_Teq*units.K) /
                    ((meta.planet_mu*units.u) *
                     (meta.planet_g*units.m/units.s**2)))
    scale_height = scale_height.si.to('km')
    log.writelog(f'  Calculated H={np.round(scale_height, 2)} with '
                 f'g={np.round(meta.planet_g, 2)} m/s^2, '
                 f'Teq={meta.planet_Teq} K, and '
                 f'mu={meta.planet_mu} u')
    scale_height /= meta.star_Rad*constants.R_sun
    scale_height = scale_height.si.value

    return scale_height


def load_specific_s5_meta_info(meta):
    """Load in the MetaClass object from the particular aperture pair being
    used.

    Parameters
    ----------
    meta : eureka.lib.readECF.MetaClass
        The current meta data object.

    Returns
    -------
    meta : eureka.lib.readECF.MetaClass
        The current meta data object with values from earlier stages.
    """
    # Directory structure should not use expanded HW values
    spec_hw_val, bg_hw_val = util.get_unexpanded_hws(
        meta.expand, meta.spec_hw, meta.bg_hw)
    inputdir = me.get_allapers_specific_inputdir(
        meta, meta.spec_hw, meta.bg_hw)
    if inputdir is None:
        inputdir = os.sep.join(meta.inputdir.split(os.sep)[:-2]) + os.sep
        inputdir += f'ap{spec_hw_val}_bg{bg_hw_val}'+os.sep
    # Locate the old MetaClass savefile, and load new ECF into
    # that old MetaClass
    meta.inputdir = inputdir
    s5_meta, meta.inputdir, meta.inputdir_raw = \
        me.findevent(meta, 'S5', allowFail=False)
    # Merge S6 meta into old S5 meta
    meta = S6MetaClass(**me.mergeevents(meta, s5_meta).__dict__)

    return meta


def load_model(meta, log, x_unit):
    """Load in a model to plot above/below the fitted data.

    Parameters
    ----------
    meta : eureka.lib.readECF.MetaClass
        The current meta data object.
    log : logedit.Logedit
        The open log in which notes from this step can be added.
    x_unit : str
        The astropy.units unit that will be used in the plot.

    Returns
    -------
    meta : eureka.lib.readECF.MetaClass
        The updated meta data object.

    Raises
    ------
    AssertionError
        Unknown conversion between y_param and model_y_param.
    """
    if meta.model_y_param != meta.y_param:
        # Need to make sure this model is relevant for this current plot
        model_y_param = copy(meta.model_y_param)
        y_param = copy(meta.y_param)
        # Strip off any unimportant characters
        for key in ['(', ')', '^2', '{', '}', '[', ']']:
            model_y_param = model_y_param.replace(key, '')
            y_param = y_param.replace(key, '')
        if model_y_param != y_param:
            # This model is not relevant for this plot, so skipping it
            log.writelog(f'The model_y_param ({meta.model_y_param}) does not '
                         f'match the current y_param ({meta.y_param}), so not '
                         'using the model for this plot')
            return None, None

    model_path = os.path.join(meta.topdir, *meta.model_spectrum.split(os.sep))
    model_x, model_y = np.loadtxt(model_path, delimiter=meta.model_delimiter).T
    # Convert model_x_unit to x_unit if needed
    model_x_unit = getattr(units, meta.model_x_unit)
    model_x_unit = model_x_unit.to(x_unit, equivalencies=units.spectral())
    model_x *= model_x_unit
    # Figure out if model needs to be converted to Rp/Rs
    sqrt_model = ((meta.model_y_param[:2] == 'rp'
                   and meta.model_y_param[-2:] == '^2')
                  and meta.model_y_param != meta.y_param)
    # Figure out if model needs to be converted to (Rp/Rs)^2
    sq_model = ((meta.model_y_param[:2] == 'rp'
                 and meta.model_y_param[-2:] != '^2')
                and meta.model_y_param != meta.y_param)
    if sqrt_model:
        model_y = np.sqrt(model_y)
    elif sq_model:
        model_y *= model_y
    elif meta.model_y_param != meta.y_param:
        raise AssertionError('Unknown conversion between y_param '
                             f'{meta.y_param} and model_y_param '
                             f'{meta.model_y_param}')

    # Convert the model y-units if needed to match the data
    # y-units requested
    if meta.model_y_scalar != 1:
        model_y *= meta.model_y_scalar

    return model_x, model_y*meta.y_scalar


def save_table(meta, log):
    """Clean y_param for filenames and save the table of values.

    Also calls transit_latex_table().

    Parameters
    ----------
    meta : eureka.lib.readECF.MetaClass
        The current meta data object.
    log : logedit.Logedit
        The open log in which notes from this step can be added.
    """
    log.writelog('  Saving results as an astropy table')

    # Directory structure should not use expanded HW values
    spec_hw_val, bg_hw_val = util.get_unexpanded_hws(
        meta.expand, meta.spec_hw, meta.bg_hw)
    event_ap_bg = (meta.eventlabel+"_ap"+str(spec_hw_val) +
                   '_bg' + str(bg_hw_val))
    clean_y_param = re.sub(r"[/\\?%*:|\"<>\x7F\x00-\x1F]", "-", meta.y_param)
    meta.tab_filename_s6 = (meta.outputdir+'S6_'+event_ap_bg+'_' +
                            clean_y_param+"_Table_Save.txt")
    wavelengths = np.mean(np.append(meta.wave_low.reshape(1, -1),
                                    meta.wave_hi.reshape(1, -1),
                                    axis=0), axis=0)
    wave_errs = (meta.wave_hi-meta.wave_low)/2
    # Trim repeated wavelengths for multwhite fits
    if len(set(wavelengths)) == 1:
        wavelengths = wavelengths[0]
        wave_errs = wave_errs[0]
    if meta.upper_limits:
        astropytable.savetable_S6_ul(meta.tab_filename_s6, meta.y_param,
                                     wavelengths, wave_errs,
                                     meta.spectrum_median, meta.spectrum_err,
                                     meta.upper_limits_3sig,
                                     meta.upper_limits_bool)
    else:
        astropytable.savetable_S6(meta.tab_filename_s6, meta.y_param,
                                  wavelengths, wave_errs, meta.spectrum_median,
                                  meta.spectrum_err)

    transit_latex_table(meta, log)

    return


def roundToSigFigs(x, sigFigs=2):
    """Round a value to a requested number of significant figures.

    Parameters
    ----------
    x : numerical type
        A float or int to be rounded.
    sigFigs : int; optional
        The number of significant figures desired, by default 2.

    Returns
    -------
    nDec : int
        The number of decimals corresponding to sigFigs where nDec = -1 for
        a value rounded to the ten's place (e.g. 101 -> 100 if nDec = -1).
    output : str
        x formatted as a string with the requested number of significant
        figures.
    """
    if not np.isfinite(x) or not np.isfinite(np.log10(np.abs(x))):
        return np.nan, ""
    elif not np.isfinite(sigFigs):
        return 10, str(np.round(x, 10))

    nDec = -int(np.floor(np.log10(np.abs(x))))+sigFigs-1
    rounded = np.round(x, nDec)
    if nDec <= 0:
        # format this as an integer
        return nDec, f"{rounded:g}"
    else:
        # format this as a float
        return nDec, f"{rounded:.{nDec}f}"


def roundToDec(x, nDec=2):
    """Round a value to a requested number of decimals.

    Parameters
    ----------
    x : numerical type
        A float or int to be rounded.
    nDec : int
        The number of decimals desired, by default 2.

    Returns
    -------
    output : str
        x formatted as a string with the requested number of decimals.
    """
    if not np.isfinite(nDec):
        return str(x)

    if isinstance(nDec, float):
        nDec = int(np.round(nDec))

    rounded = np.round(x, nDec)
    if nDec <= 0:
        # format this as an integer
        return f"{rounded:g}"
    else:
        # format this as a float
        return f"{rounded:.{nDec}f}"


def transit_latex_table(meta, log):
    """Write a nicely formatted LaTeX table for each plotted value.

    Parameters
    ----------
    meta : eureka.lib.readECF.MetaClass
        The current meta data object.
    log : logedit.Logedit
        The open log in which notes from this step can be added.
    """
    log.writelog('  Saving results as a LaTeX table')

    data = pd.read_csv(meta.tab_filename_s6, comment='#', sep=r'\s+')

    # Figure out the number of rows and columns in the table
    nvals = data.shape[0]
    rows = int(np.ceil(nvals/meta.ncols))

    # Figure out the labels for the columns
    if (meta.y_param_basic[:2] == 'rp' and
            meta.y_param_basic[-2:] == '^2'):
        suffix = getPlanetSuffix(meta)+getChannelSuffix(meta)
        colhead = '\\colhead{Transit Depth'+suffix+'}'
    elif meta.y_param_basic in ['rp', 'rprs']:
        suffix = getPlanetSuffix(meta)+getChannelSuffix(meta)
        colhead = '\\colhead{$R_{\\rm p}/R_{\\rm *}$'+suffix+'}'
    elif meta.y_param_basic in ['fp', 'fpfs']:
        suffix = getPlanetSuffix(meta)+getChannelSuffix(meta)
        colhead = '\\colhead{Eclipse Depth'+suffix+'}'
    elif meta.y_param_basic in ['fn']:
        suffix = getPlanetSuffix(meta)+getChannelSuffix(meta)
        colhead = '\\colhead{Nightside Flux'+suffix+'}'
    else:
        colhead = f"\\colhead{{{meta.y_label}}}"

    # Begin the table
    out = "\\begin{deluxetable}{"
    # Center each column
    for i in range(meta.ncols):
        out += "CC|"
    out = out[:-1]+"}\n"
    # Give the table a caption based on the tabulated data
    if meta.y_param_basic[:2] == 'rp':
        out += "\\tablecaption{\\texttt{Eureka!}'s Transit Spectroscopy "
        out += "Results \\label{tab:eureka_transit_spectra}}\n"
    elif meta.y_param_basic in ['fp', 'fpfs']:
        out += "\\tablecaption{\\texttt{Eureka!}'s Eclipse Spectroscopy "
        out += "Results \\label{tab:eureka_eclipse_spectra}}\n"
    # Label each column
    out += "\\tablehead{\n"
    for i in range(meta.ncols):
        out += "\\colhead{Wavelength} & "+colhead+" &"
    out = out[:-1]+" \\\\\n"
    # Provide each column's unit
    for i in range(meta.ncols):
        if meta.x_unit == 'um':
            xunit = '$\\mu$m'
        else:
            xunit = meta.xunit
        if meta.y_label_unit == '':
            y_unit = ''
        else:
            # Trim off the leading space
            y_unit = meta.y_label_unit[1:]
            # Need to make sure to escape % with \ for LaTeX
            if (meta.y_label_unit.count(r'\%') !=
                    meta.y_label_unit.count('%')):
                y_unit = y_unit.replace('%', r'\%')
        out += "\\colhead{("+xunit+")} & \\colhead{"+y_unit+"} &"
    out = out[:-1]+"\n}\n"
    # Begin tabulating the data
    out += "\\startdata\n"
    for i in range(rows):
        for j in range(meta.ncols):
            if j == meta.ncols-1:
                # Last column, add a newline
                end = '\\\\\n'
            else:
                # Not the last column, add an ampersand
                end = ' & '

            if i+rows*j >= nvals:
                # Ran out of values - put blanks
                out += "&"+end
                continue
            line = data.iloc[i+rows*j]

            # Round values to the correct number of significant figures
            val = line[meta.y_param+'_value']*meta.y_scalar
            upper = line[meta.y_param+'_errorpos']
            lower = line[meta.y_param+'_errorneg']
            if not (np.isfinite(upper) or np.isfinite(lower)):
                nDec = 10
            else:
                nDec1, _ = roundToSigFigs(upper*meta.y_scalar)
                nDec2, _ = roundToSigFigs(lower*meta.y_scalar)
                nDec = np.nanmax([nDec1, nDec2])
                if not np.isfinite(nDec):
                    nDec = 10
                else:
                    nDec = int(nDec)
            val = roundToDec(val, nDec)
            upper = roundToDec(upper, nDec)
            lower = roundToDec(lower, nDec)

            # Wavelength
            out += f"{np.round(line['wavelength'], 2):.2f} & "
            # val^{+upper}_{-lower}
            out += f"{val}^{{+{upper}}}_{{-{lower}}}$"
            out += end

    # End the table
    out += "\\enddata\n"
    out += "\\end{deluxetable}"

    # Save the table as a txt file
    meta.tab_filename_s6_latex = meta.tab_filename_s6[:-4]+'_LaTeX.txt'
    with open(meta.tab_filename_s6_latex, 'w') as file:
        file.write(out)

    return


def getPlanetSuffix(meta):
    suffix = ''
    if meta.planetNumber > 0:
        suffix += f', pl{meta.planetNumber}'
    return suffix


def getChannelSuffix(meta):
    suffix = ''
    if meta.channelNumber > 0:
        suffix += f', ch{meta.channelNumber}'
    return suffix
