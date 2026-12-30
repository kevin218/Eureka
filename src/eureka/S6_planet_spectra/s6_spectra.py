
import os
import re
import time as time_pkg
from contextlib import nullcontext
from copy import copy, deepcopy
from glob import glob
from types import SimpleNamespace

import numpy as np
import pandas as pd
from astraeus import xarrayIO as xrio
from astropy import constants, units
from matplotlib.pyplot import rcParams
from tqdm import tqdm

try:
    from harmonica import HarmonicaTransit
except ModuleNotFoundError:
    # Harmonica hasn't been installed
    HarmonicaTransit = None

from ..lib import astropytable, logedit, util
from ..lib import manageevent as me
from ..version import version
from . import plots_s6 as plots
from .s6_meta import S6MetaClass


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
            # Convert the values and not just the unit, since frequencies and
            # energies are inversely proportional to the wavelength
            meta.wavelengths = (meta.wavelengths*units.um).to_value(
                meta.x_unit, equivalencies=units.spectral())
            edges = [(np.array(edge)*units.um).to_value(
                meta.x_unit, equivalencies=units.spectral())
                for edge in (meta.wave_low, meta.wave_hi)]
            meta.wave_errs = np.abs(edges[1]-edges[0])/2
            physical_type = str(meta.x_unit.physical_type).title()
            if physical_type == 'Length':
                physical_type = 'Wavelength'
            label_unit = meta.x_unit.name
            if label_unit == 'um':
                label_unit = r'$\mu$m'
            meta.xlabel = physical_type+' ('+label_unit+')'

            fit_methods = meta.fit_method.strip('[').strip(']').strip()
            fit_methods = fit_methods.split(',')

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
                    scale_height, planet_R0 = compute_scale_height(meta, log)
                    plots.plot_spectrum(meta, model_x, model_y, meta.y_scalar,
                                        meta.y_label, meta.xlabel,
                                        scale_height, planet_R0)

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


def _get_s5_fitter(meta, fit_methods):
    """Choose the fitter name used in Stage 5 output filenames.

    Parameters
    ----------
    meta : eureka.lib.readECF.MetaClass
        Fit metadata. ``run_dynamic`` selects the dynamic dynesty filename
        when dynesty was used.
    fit_methods : sequence of str
        Stage 5 fitters that were run. The priority is dynesty, emcee, lsq,
        nuts, then exoplanet.

    Returns
    -------
    str
        Saved-file fitter name, including ``dynamicdynesty`` when applicable.

    Raises
    ------
    ValueError
        The sequence has no supported fitter.
    """
    # Preserve Stage 6's fitter preference when Stage 5 saved multiple fits.
    if 'dynesty' in fit_methods:
        return 'dynamicdynesty' if meta.run_dynamic else 'dynesty'
    for fitter in ('emcee', 'lsq', 'nuts', 'exoplanet'):
        if fitter in fit_methods:
            return fitter
    raise ValueError(f'No recognized fitter in fit_methods = {fit_methods}')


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

    fitter = _get_s5_fitter(meta, fit_methods)

    lowers = []
    uppers = []
    medians = []
    errs = []

    if fitter in ['dynamicdynesty', 'dynesty', 'emcee', 'nuts']:
        fname = f'S5_{fitter}_fitparams_{channel_key}.csv'
        fitted_values = pd.read_csv(meta.inputdir+fname, escapechar='#',
                                    skipinitialspace=True)
        full_keys = list(fitted_values["Parameter"])

        fname = f'S5_{fitter}_samples_{channel_key}'

        temp_keys = [y_param+f'_ch{c}' if c > 0 else y_param
                     for c in range(meta.nspecchan)]
        keys = [key for key in temp_keys if key in full_keys]
        if len(keys) == 0:
            log.writelog(f'  Parameter {y_param} was not in the list of '
                         'fitted parameters which includes:\n  ['
                         + ', '.join(full_keys)+']')
            log.writelog(f'  Skipping {y_param}')
            return meta

        for key in keys:
            ind = np.where(fitted_values["Parameter"] == key)[0][0]
            lowers.append(fitted_values["50th"][ind]
                          - fitted_values["16th"][ind])
            uppers.append(fitted_values["84th"][ind]
                          - fitted_values["50th"][ind])
            medians.append(fitted_values["50th"][ind])

        errs = np.array([lowers, uppers])
        medians = np.array(medians)
    else:
        fname = f'S5_{fitter}_fitparams_{channel_key}.csv'
        fitted_values = pd.read_csv(meta.inputdir+fname, escapechar='#',
                                    skipinitialspace=True)
        full_keys = list(fitted_values["Parameter"])
        temp_keys = [y_param+f'_ch{c}' if c > 0 else y_param
                     for c in range(meta.nspecchan)]
        keys = [key for key in temp_keys if key in full_keys]
        if len(keys) == 0:
            log.writelog(f'Parameter {y_param} was not in the list of '
                         'fitted parameters which includes:\n['
                         + ', '.join(full_keys)+']')
            log.writelog(f'Skipping {y_param}')
            return meta

        medians = []
        for key in keys:
            ind = np.where(fitted_values["Parameter"] == key)[0][0]
            if "50th" in fitted_values.keys():
                medians.append(fitted_values["50th"][ind])
            else:
                medians.append(fitted_values["Mean"][ind])
        medians = np.array(medians)

        # if lsq or exoplanet, no uncertainties
        errs = np.ones((2, len(medians)))*np.nan

    meta.spectrum_median = medians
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
        # The upper error on the rate gives the lower error on the timescale
        timescale_lower = 1/median - 1/(median+upper)
        timescale_upper = 1/(median-lower) - 1/median
        meta.spectrum_err = np.append(timescale_lower.reshape(1, -1),
                                      timescale_upper.reshape(1, -1), axis=0)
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

    # A shared fit of spectroscopic channels saves all channels in one table
    # while a multwhite fit has a different time axis for each channel
    split_shared = meta.sharedp and not meta.multwhite
    if meta.sharedp:
        niter = 1
        wavelengths = np.unique(meta.wavelengths)
        if split_shared:
            wavelengths = meta.wavelengths[:len(meta.nints)]
    else:
        niter = meta.nspecchan
        wavelengths = np.unique(meta.wavelengths)
    nchan = len(meta.nints) if split_shared else niter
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
            if split_shared:
                # The time axis is repeated for each channel
                n_int = n_int // nchan
                time = time[:n_int]
            # Create numpy array to hold data
            lc_array = np.ones((n_col, nchan, n_int))*np.nan
        else:
            lc_table.remove_column('time')
        # Assign remaining values to array
        for i, col in enumerate(lc_table.itercols()):
            values = np.ma.filled(np.ma.asarray(col.value, dtype=float),
                                  np.nan)
            if split_shared:
                lc_array[i] = values.reshape(nchan, n_int)
            else:
                lc_array[i, ch] = values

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
    """Load saved draws or point estimates for one fitted parameter.

    Parameters
    ----------
    meta : eureka.lib.readECF.MetaClass
        Stage 6 metadata with the saved outputs' directory, parameter name,
        and channel layout. This function sets ``meta.fitter``.
    log : eureka.lib.logedit.Logedit
        Open log used when reading point-fit summaries.
    fit_methods : sequence of str
        Stage 5 fitters that were run.
    n_samples : int, optional
        Initial length of the zero-filled array for a missing sampled
        parameter. If the first file contains the parameter, its draw count
        is used for missing values in subsequent files.

    Returns
    -------
    samples : list of numpy.ndarray or numpy.ndarray
        For a sampling fitter, a list of arrays in file order with one
        entry per unshared channel or one entry for a shared fit. For a
        point fitter, an array of estimates, with a zero-filled column when
        the parameter is absent from every channel.

    Raises
    ------
    ValueError
        None of the supplied fitters has a supported save format.
    """
    fitter = _get_s5_fitter(meta, fit_methods)
    meta.fitter = fitter

    if fitter in ['dynamicdynesty', 'dynesty', 'emcee', 'nuts']:
        if meta.sharedp:
            niter = 1
        else:
            niter = meta.nspecchan
        samples = []
        for ch in range(niter):
            # Get the channel key
            if meta.sharedp:
                channel_key = 'shared'
            else:
                nzfill = int(np.floor(np.log10(meta.nspecchan))+1)
                channel_key = 'ch'+str(ch).zfill(nzfill)

            fname = f'S5_{fitter}_samples_{channel_key}'

            # Load HDF5 files
            full_fname = meta.inputdir+fname+'.h5'
            dataset = xrio.readXR(full_fname, verbose=False)
            # readXR returns None when a channel's file cannot be read.
            with (nullcontext() if dataset is None else dataset) as ds:
                if ds is not None and meta.y_param in ds.variables:
                    sample = ds[meta.y_param].values
                    if ch == 0:
                        n_samples = len(sample)
                else:
                    sample = np.zeros(n_samples)
            samples.append(sample)
    else:
        # No samples for lsq, so just shape it as a single value
        if meta.sharedp:
            meta = parse_s5_saves(meta, log, fit_methods, 'shared')
        else:
            meta = parse_unshared_saves(meta, log, fit_methods)
        samples = np.array(meta.spectrum_median)
        if all(x is None for x in samples):
            samples = np.zeros((meta.nspecchan, 1))

    return samples


def _iter_harmonica_parameters(meta):
    """Iterate over the Stage 5 parameters available for Harmonica spectra.

    Parameters
    ----------
    meta : eureka.lib.readECF.MetaClass
        Stage 6 metadata with the input directory, selected fitter, number
        of spectral channels, and shared-fit flag.

    Yields
    ------
    channel : int
        Zero-based spectral channel index. Missing files are skipped.
    parameters : mapping or pandas.Series
        Mapping from saved parameter names to posterior draws or point
        estimates. Consume sampled values before advancing the iterator
        because the dataset closes when processing of that file finishes.
    """
    if meta.sharedp:
        files = [('shared', range(meta.nspecchan))]
    else:
        # Match the channel number padding used in Stage 5 filenames.
        digits = len(str(meta.nspecchan))
        files = [(f'ch{channel:0{digits}d}', [channel])
                 for channel in range(meta.nspecchan)]

    for key, channels in files:
        if meta.fitter in ['dynamicdynesty', 'dynesty', 'emcee', 'nuts']:
            path = os.path.join(meta.inputdir,
                                f'S5_{meta.fitter}_samples_{key}.h5')
            dataset = xrio.readXR(path, verbose=False)
            if dataset is not None:
                # Keep the file open while its channels read the lazy draws.
                with dataset as ds:
                    for channel in channels:
                        yield channel, ds.data_vars
        else:
            path = os.path.join(meta.inputdir,
                                f'S5_{meta.fitter}_fitparams_{key}.csv')
            try:
                table = pd.read_csv(path, escapechar='#',
                                    skipinitialspace=True,
                                    index_col='Parameter')
            except FileNotFoundError:
                continue
            values = table['50th' if '50th' in table else 'Mean']
            for channel in channels:
                yield channel, values


def _harmonica_draws(meta, channel, parameters):
    """Build the aligned radius and Fourier draws for one spectral channel.

    Parameters
    ----------
    meta : eureka.lib.readECF.MetaClass
        Stage 6 metadata describing the shared-fit setting, selected planet
        and channel, and any wavelength groups used for parameter lookup.
    channel : int
        Zero-based spectral channel index for this spectrum bin.
    parameters : mapping or pandas.Series
        Saved parameter names mapped to one-dimensional posterior arrays or
        scalar estimates from a point fit.

    Returns
    -------
    draws : numpy.ndarray
        Array with columns ``rp``, ``a1``, ``b1``, ``a2``, ``b2``, ``a3``,
        and ``b3``. Missing Fourier coefficients are zero and rows with any
        nonfinite value are discarded together. The result has zero rows
        when the radius is absent or there are no finite draws.

    Raises
    ------
    ValueError
        A saved Fourier coefficient and the radius have different draw
        shapes in this channel.
    """
    names = ('rp', 'a1', 'b1', 'a2', 'b2', 'a3', 'b3')
    if meta.sharedp:
        # Expose saved names through the Stage 5 resolver's dict interface
        # to preserve the fit's suffix precedence.
        groups = getattr(meta, 'wl_groups', None)
        wl = 0 if groups is None else groups[channel]
        saved = SimpleNamespace(dict=parameters)
        keys = [util.resolve_param_key(name, saved, pid=meta.planetNumber,
                                       channel=meta.channelNumber or channel,
                                       wl=wl) for name in names]
    else:
        suffix = f'_pl{meta.planetNumber}' if meta.planetNumber else ''
        if meta.channelNumber:
            suffix += f'_ch{meta.channelNumber}'
        keys = [name + suffix for name in names]

    if keys[0] not in parameters:
        return np.empty((0, len(names)))
    rp = np.atleast_1d(np.asarray(parameters[keys[0]], dtype=float))
    draws = [rp]
    for key in keys[1:]:
        if key in parameters:
            coeff = np.atleast_1d(np.asarray(parameters[key], dtype=float))
            if coeff.shape != rp.shape:
                raise ValueError(f'Harmonica channel {channel} has unaligned '
                                 f'posterior draws for {keys[0]} and {key}.')
        else:
            # Each channel can have a different number of radius draws.
            coeff = np.zeros_like(rp)
        draws.append(coeff)
    aligned = np.column_stack(draws)
    # Drop whole draws to preserve the pairing of radius and coefficients.
    return aligned[np.isfinite(aligned).all(axis=1)]


def compute_strings(meta, log, fit_methods, limb):
    """Compute a morning- or evening-limb transit depth spectrum.

    Evaluate the saved Harmonica draws on the selected angular interval,
    square the radii, and average the depth percentiles over angle. Each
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

    meta.fitter = _get_s5_fitter(meta, fit_methods)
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
    for channel, parameters in tqdm(_iter_harmonica_parameters(meta),
                                    total=meta.nspecchan):
        draws = _harmonica_draws(meta, channel, parameters)
        if not np.any(draws[:, 0]):
            continue
        ht.set_planet_transmission_string(draws[::meta.strings_stepsize])
        samples = ht.get_planet_transmission_string(theta)
        sm_16, sm_50, sm_84 = np.percentile(samples**2, [16., 50., 84.],
                                            axis=0)
        sm_mean = np.mean(sm_50)
        medians[channel] = sm_mean
        if meta.fitter not in ['lsq', 'exoplanet']:
            errors[:, channel] = [np.mean(sm_84)-sm_mean,
                                  sm_mean-np.mean(sm_16)]

    if np.all(np.isnan(medians)):
        meta.spectrum_median = None
        meta.spectrum_err = None
        log.writelog(f'  No usable Harmonica radius draws for {meta.y_param}.')
    else:
        meta.spectrum_median = medians
        meta.spectrum_err = errors

    return meta


def compute_offset(meta, log, fit_methods):
    # Save meta.y_param
    y_param = meta.y_param

    # Figure out the desired order
    orderSuffix = meta.y_param[-1]
    if not orderSuffix.isnumeric():
        # First order doesn't have a numeric suffix
        orderSuffix = '1'

    suffix = ''
    if meta.planetNumber > 0:
        suffix += f'_pl{meta.planetNumber}'
    if meta.channelNumber > 0:
        suffix += f'_ch{meta.channelNumber}'

    # Load sine amplitude
    meta.y_param = 'AmpSin'+orderSuffix+suffix
    ampsin = load_s5_saves(meta, log, fit_methods)
    if all(np.all(v == 0) for v in ampsin):
        meta.y_param = f'Y{orderSuffix}1{suffix}'
        ampsin = [-1*i for i in load_s5_saves(meta, log, fit_methods)]
        if all(np.all(v == 0) for v in ampsin):
            # The parameter could not be found - skip it
            log.writelog(f'  Parameter {meta.y_param} was not in the list of '
                         'fitted parameters')
            log.writelog(f'  Skipping {y_param}')
            return meta

    # Load cosine amplitude
    meta.y_param = 'AmpCos'+orderSuffix+suffix
    ampcos = load_s5_saves(meta, log, fit_methods)
    if all(np.all(v == 0) for v in ampcos):
        meta.y_param = f'Y{orderSuffix}0{suffix}'
        ampcos = load_s5_saves(meta, log, fit_methods)
        if all(np.all(v == 0) for v in ampcos):
            # The parameter could not be found - skip it
            log.writelog(f'  Parameter {meta.y_param} was not in the list of '
                         'fitted parameters')
            log.writelog(f'  Skipping {y_param}')
            return meta

    # Reset meta.y_param
    meta.y_param = y_param

    meta.spectrum_median = []
    meta.spectrum_err = []

    for i in range(meta.nspecchan):
        offsets = -np.arctan2(ampsin[i], ampcos[i])*180/np.pi
        if orderSuffix == '2':
            offsets /= 2
        offset = np.percentile(np.array(offsets), [16, 50, 84])[[1, 2, 0]]
        offset[1] -= offset[0]
        offset[2] = offset[0]-offset[2]
        meta.spectrum_median.append(offset[0])
        meta.spectrum_err.append(offset[1:])

    # Convert the lists to an array
    meta.spectrum_median = np.array(meta.spectrum_median)
    if meta.fitter == 'lsq':
        meta.spectrum_err = np.ones((2, meta.nspecchan))*np.nan
    else:
        meta.spectrum_err = np.array(meta.spectrum_err).T

    return meta


def compute_amp(meta, log, fit_methods):
    # Save meta.y_param
    y_param = meta.y_param

    # Figure out the desired order
    orderSuffix = meta.y_param[-1]
    if not orderSuffix.isnumeric():
        # First order doesn't have a numeric suffix
        orderSuffix = '1'

    suffix = ''
    if meta.planetNumber > 0:
        suffix += f'_pl{meta.planetNumber}'
    if meta.channelNumber > 0:
        suffix += f'_ch{meta.channelNumber}'

    # Load eclipse depth
    meta.y_param = 'fp'+suffix
    fp = load_s5_saves(meta, log, fit_methods)
    if all(np.all(v == 0) for v in fp):
        meta.y_param = 'fpfs'+suffix
        fp = load_s5_saves(meta, log, fit_methods)
        if all(np.all(v == 0) for v in fp):
            # The parameter could not be found - skip it
            log.writelog('  Planet flux (fp or fpfs) was not in the list of '
                         'fitted parameters')
            log.writelog(f'  Skipping {y_param}')
            return meta

    # Load sine amplitude
    meta.y_param = 'AmpSin'+orderSuffix+suffix
    ampsin = load_s5_saves(meta, log, fit_methods)
    if all(np.all(v == 0) for v in ampsin):
        meta.y_param = f'Y{orderSuffix}1{suffix}'
        ampsin = [-1*i for i in load_s5_saves(meta, log, fit_methods)]
        if all(np.all(v == 0) for v in ampsin):
            # The parameter could not be found - skip it
            log.writelog(f'  Parameter {meta.y_param} was not in the list of '
                         'fitted parameters')
            log.writelog(f'  Skipping {y_param}')
            return meta

    # Load cosine amplitude
    meta.y_param = 'AmpCos'+orderSuffix+suffix
    ampcos = load_s5_saves(meta, log, fit_methods)
    if all(np.all(v == 0) for v in ampcos):
        meta.y_param = f'Y{orderSuffix}0{suffix}'
        ampcos = load_s5_saves(meta, log, fit_methods)
        if all(np.all(v == 0) for v in ampcos):
            # The parameter could not be found - skip it
            log.writelog(f'  Parameter {meta.y_param} was not in the list of '
                         'fitted parameters')
            log.writelog(f'  Skipping {y_param}')
            return meta

    # Reset meta.y_param
    meta.y_param = y_param

    meta.spectrum_median = []
    meta.spectrum_err = []

    for i in range(meta.nspecchan):
        amps = fp[i]*np.sqrt(ampcos[i]**2+ampsin[i]**2)*2
        amp = np.percentile(np.array(amps), [16, 50, 84])[[1, 2, 0]]
        amp[1] -= amp[0]
        amp[2] = amp[0]-amp[2]
        meta.spectrum_median.append(amp[0])
        meta.spectrum_err.append(amp[1:])

    # Convert the lists to an array
    meta.spectrum_median = np.array(meta.spectrum_median)
    if meta.fitter == 'lsq':
        meta.spectrum_err = np.ones((2, meta.nspecchan))*np.nan
    else:
        meta.spectrum_err = np.array(meta.spectrum_err).T

    return meta


def compute_pc_offset_poet(meta, log, fit_methods):
    # Save meta.y_param
    y_param = meta.y_param

    suffix = ''
    if meta.planetNumber > 0:
        suffix += f'_pl{meta.planetNumber}'
    if meta.channelNumber > 0:
        suffix += f'_ch{meta.channelNumber}'

    # Load cosine offset terms
    meta.y_param = 'cos2_off'+suffix
    cos2_off = load_s5_saves(meta, log, fit_methods)
    meta.y_param = 'cos1_off'+suffix
    cos1_off = load_s5_saves(meta, log, fit_methods)
    if all(np.all(v == 0) for v in cos1_off):
        # The parameter could not be found - skip it
        log.writelog(f'  Parameter {meta.y_param} was not in the list of '
                     'fitted parameters.')
        log.writelog(f'  Skipping {y_param}')
        return meta

    # Load cosine amplitude terms
    meta.y_param = 'cos2_amp'+suffix
    cos2_amp = load_s5_saves(meta, log, fit_methods)
    meta.y_param = 'cos1_amp'+suffix
    cos1_amp = load_s5_saves(meta, log, fit_methods)
    if all(np.all(v == 0) for v in cos1_amp):
        # The parameter could not be found - skip it
        log.writelog(f'  Parameter {meta.y_param} was not in the list of '
                     'fitted parameters.')
        log.writelog(f'  Skipping {y_param}')
        return meta

    # Reset meta.y_param
    meta.y_param = y_param

    meta.spectrum_median = []
    meta.spectrum_err = []
    deg = np.linspace(180, -180, meta.pc_nstep)
    ss = meta.pc_stepsize
    for i in tqdm(range(meta.nspecchan)):
        # Compute phase curve
        phaseVars = (cos1_amp[i][::ss, np.newaxis]/2 *
                     np.cos(2*np.pi/360*(deg-cos1_off[i][::ss, np.newaxis])) +
                     cos2_amp[i][::ss, np.newaxis]/2 *
                     np.cos(4*np.pi/360*(deg-cos2_off[i][::ss, np.newaxis])))
        # Compute offsets in degrees
        offset_deg = deg[np.argmax(phaseVars, axis=1)]
        offset = np.percentile(np.array(offset_deg), [16, 50, 84])[[1, 2, 0]]
        offset[1] -= offset[0]
        offset[2] = offset[0]-offset[2]
        meta.spectrum_median.append(offset[0])
        meta.spectrum_err.append(offset[1:])

    # Convert the lists to an array
    meta.spectrum_median = np.array(meta.spectrum_median)
    if meta.fitter == 'lsq':
        meta.spectrum_err = np.ones((2, meta.nspecchan))*np.nan
    else:
        meta.spectrum_err = np.array(meta.spectrum_err).T

    return meta


def compute_pc_offset(meta, log, fit_methods):
    if ('poet_pc' in meta.run_myfuncs and
            'sinusoid_pc' not in meta.run_myfuncs):
        return compute_pc_offset_poet(meta, log, fit_methods)

    # Save meta.y_param
    y_param = meta.y_param

    suffix = ''
    if meta.planetNumber > 0:
        suffix += f'_pl{meta.planetNumber}'
    if meta.channelNumber > 0:
        suffix += f'_ch{meta.channelNumber}'

    # Load sine amplitude
    meta.y_param = 'AmpSin2'+suffix
    ampsin2 = load_s5_saves(meta, log, fit_methods)
    meta.y_param = 'AmpSin1'+suffix
    ampsin1 = load_s5_saves(meta, log, fit_methods)
    if all(np.all(v == 0) for v in ampsin1):
        # The parameter could not be found - try a different one
        log.writelog(f'  Parameter {meta.y_param} was not in the list of '
                     'fitted parameters.  Attempting to load Y11.')
        meta.y_param = f'Y21{suffix}'
        ampsin2 = [-1*i for i in load_s5_saves(meta, log, fit_methods)]
        meta.y_param = f'Y11{suffix}'
        ampsin1 = [-1*i for i in load_s5_saves(meta, log, fit_methods)]
        if all(np.all(v == 0) for v in ampsin1):
            # The parameter could not be found - skip it
            log.writelog(f'  Parameter {meta.y_param} was not in the list of '
                         'fitted parameters.')
            log.writelog(f'  Skipping {y_param}')
            return meta

    # Load cosine amplitude
    meta.y_param = 'AmpCos2'+suffix
    ampcos2 = load_s5_saves(meta, log, fit_methods)
    meta.y_param = 'AmpCos1'+suffix
    ampcos1 = load_s5_saves(meta, log, fit_methods)
    if all(np.all(v == 0) for v in ampcos1):
        # The parameter could not be found - try a different one
        log.writelog(f'  Parameter {meta.y_param} was not in the list of '
                     'fitted parameters.  Attempting to load Y10.')
        meta.y_param = f'Y20{suffix}'
        ampcos2 = load_s5_saves(meta, log, fit_methods)
        meta.y_param = f'Y10{suffix}'
        ampcos1 = load_s5_saves(meta, log, fit_methods)
        if all(np.all(v == 0) for v in ampcos1):
            # The parameter could not be found - skip it
            log.writelog(f'  Parameter {meta.y_param} was not in the list of '
                         'fitted parameters.')
            log.writelog(f'  Skipping {y_param}')
            return meta

    # Reset meta.y_param
    meta.y_param = y_param

    meta.spectrum_median = []
    meta.spectrum_err = []
    phi = np.linspace(-np.pi, np.pi, meta.pc_nstep)[np.newaxis]
    deg = np.linspace(180, -180, meta.pc_nstep)
    ss = meta.pc_stepsize
    for i in tqdm(range(meta.nspecchan)):
        # Compute phase curve
        phaseVars = (1. + ampcos1[i][::ss, np.newaxis]*(np.cos(phi)-1.) +
                     ampsin1[i][::ss, np.newaxis]*np.sin(phi) +
                     ampcos2[i][::ss, np.newaxis]*(np.ma.cos(2.*phi)-1.) +
                     ampsin2[i][::ss, np.newaxis]*np.ma.sin(2.*phi))
        # Compute offsets in degrees
        offset_deg = deg[np.argmax(phaseVars, axis=1)]
        offset = np.percentile(np.array(offset_deg), [16, 50, 84])[[1, 2, 0]]
        offset[1] -= offset[0]
        offset[2] = offset[0]-offset[2]
        meta.spectrum_median.append(offset[0])
        meta.spectrum_err.append(offset[1:])

    # Convert the lists to an array
    meta.spectrum_median = np.array(meta.spectrum_median)
    if meta.fitter == 'lsq':
        meta.spectrum_err = np.ones((2, meta.nspecchan))*np.nan
    else:
        meta.spectrum_err = np.array(meta.spectrum_err).T

    return meta


def compute_pc_amp_poet(meta, log, fit_methods):
    # Save meta.y_param
    y_param = meta.y_param

    suffix = ''
    if meta.planetNumber > 0:
        suffix += f'_pl{meta.planetNumber}'
    if meta.channelNumber > 0:
        suffix += f'_ch{meta.channelNumber}'

    # Load eclipse depth
    meta.y_param = 'fp'+suffix
    fp = load_s5_saves(meta, log, fit_methods)
    if all(np.all(v == 0) for v in fp):
        meta.y_param = 'fpfs'+suffix
        fp = load_s5_saves(meta, log, fit_methods)
        if all(np.all(v == 0) for v in fp):
            # The parameter could not be found - skip it
            log.writelog('  Planet flux (fp or fpfs) was not in the list of '
                         'fitted parameters')
            log.writelog(f'  Skipping {y_param}')
            return meta

    # Load cosine offset terms
    meta.y_param = 'cos2_off'+suffix
    cos2_off = load_s5_saves(meta, log, fit_methods)
    meta.y_param = 'cos1_off'+suffix
    cos1_off = load_s5_saves(meta, log, fit_methods)
    if all(np.all(v == 0) for v in cos1_off):
        # The parameter could not be found - skip it
        log.writelog(f'  Parameter {meta.y_param} was not in the list of '
                     'fitted parameters.')
        log.writelog(f'  Skipping {y_param}')
        return meta

    # Load cosine amplitude terms
    meta.y_param = 'cos2_amp'+suffix
    cos2_amp = load_s5_saves(meta, log, fit_methods)
    meta.y_param = 'cos1_amp'+suffix
    cos1_amp = load_s5_saves(meta, log, fit_methods)
    if all(np.all(v == 0) for v in cos1_amp):
        # The parameter could not be found - skip it
        log.writelog(f'  Parameter {meta.y_param} was not in the list of '
                     'fitted parameters.')
        log.writelog(f'  Skipping {y_param}')
        return meta

    # Reset meta.y_param
    meta.y_param = y_param

    meta.spectrum_median = []
    meta.spectrum_err = []
    deg = np.linspace(180, -180, meta.pc_nstep)
    ss = meta.pc_stepsize
    for i in tqdm(range(meta.nspecchan)):
        # Compute phase curve
        phaseVars = (cos1_amp[i][::ss, np.newaxis]/2 *
                     np.cos(2*np.pi/360*(deg-cos1_off[i][::ss, np.newaxis])) +
                     cos2_amp[i][::ss, np.newaxis]/2 *
                     np.cos(4*np.pi/360*(deg-cos2_off[i][::ss, np.newaxis])))
        # Compute PC amplitude
        amps = fp[i][::ss]*(np.max(phaseVars, axis=1) -
                            np.min(phaseVars, axis=1))
        amp = np.percentile(np.array(amps), [16, 50, 84])[[1, 2, 0]]
        amp[1] -= amp[0]
        amp[2] = amp[0]-amp[2]
        meta.spectrum_median.append(amp[0])
        meta.spectrum_err.append(amp[1:])

    # Convert the lists to an array
    meta.spectrum_median = np.array(meta.spectrum_median)
    if meta.fitter == 'lsq':
        meta.spectrum_err = np.ones((2, meta.nspecchan))*np.nan
    else:
        meta.spectrum_err = np.array(meta.spectrum_err).T

    return meta


def compute_pc_amp(meta, log, fit_methods):
    if ('poet_pc' in meta.run_myfuncs and
            'sinusoid_pc' not in meta.run_myfuncs):
        return compute_pc_amp_poet(meta, log, fit_methods)

    # Save meta.y_param
    y_param = meta.y_param

    suffix = ''
    if meta.planetNumber > 0:
        suffix += f'_pl{meta.planetNumber}'
    if meta.channelNumber > 0:
        suffix += f'_ch{meta.channelNumber}'

    # Load eclipse depth
    meta.y_param = 'fp'+suffix
    fp = load_s5_saves(meta, log, fit_methods)
    if all(np.all(v == 0) for v in fp):
        meta.y_param = 'fpfs'+suffix
        fp = load_s5_saves(meta, log, fit_methods)
        if all(np.all(v == 0) for v in fp):
            # The parameter could not be found - skip it
            log.writelog('  Planet flux (fp or fpfs) was not in the list of '
                         'fitted parameters')
            log.writelog(f'  Skipping {y_param}')
            return meta

    # Load sine amplitude
    meta.y_param = 'AmpSin2'+suffix
    ampsin2 = load_s5_saves(meta, log, fit_methods)
    meta.y_param = 'AmpSin1'+suffix
    ampsin1 = load_s5_saves(meta, log, fit_methods)
    if all(np.all(v == 0) for v in ampsin1):
        # The parameter could not be found - try a different one
        log.writelog(f'  Parameter {meta.y_param} was not in the list of '
                     'fitted parameters.  Attempting to load Y11.')
        meta.y_param = f'Y21{suffix}'
        ampsin2 = [-1*i for i in load_s5_saves(meta, log, fit_methods)]
        meta.y_param = f'Y11{suffix}'
        ampsin1 = [-1*i for i in load_s5_saves(meta, log, fit_methods)]
        if all(np.all(v == 0) for v in ampsin1):
            # The parameter could not be found - skip it
            log.writelog(f'  Parameter {meta.y_param} was not in the list of '
                         'fitted parameters.')
            log.writelog(f'  Skipping {y_param}')
            return meta

    # Load cosine amplitude
    meta.y_param = 'AmpCos2'+suffix
    ampcos2 = load_s5_saves(meta, log, fit_methods)
    meta.y_param = 'AmpCos1'+suffix
    ampcos1 = load_s5_saves(meta, log, fit_methods)
    if all(np.all(v == 0) for v in ampcos1):
        # The parameter could not be found - try a different one
        log.writelog(f'  Parameter {meta.y_param} was not in the list of '
                     'fitted parameters.  Attempting to load Y10.')
        meta.y_param = f'Y20{suffix}'
        ampcos2 = load_s5_saves(meta, log, fit_methods)
        meta.y_param = f'Y10{suffix}'
        ampcos1 = load_s5_saves(meta, log, fit_methods)
        if all(np.all(v == 0) for v in ampcos1):
            # The parameter could not be found - skip it
            log.writelog(f'  Parameter {meta.y_param} was not in the list of '
                         'fitted parameters.')
            log.writelog(f'  Skipping {y_param}')
            return meta

    # Reset meta.y_param
    meta.y_param = y_param

    meta.spectrum_median = []
    meta.spectrum_err = []
    phi = np.linspace(-np.pi, np.pi, meta.pc_nstep)[np.newaxis]
    ss = meta.pc_stepsize
    for i in tqdm(range(meta.nspecchan)):
        # Compute phase curve
        phaseVars = (1. + ampcos1[i][::ss, np.newaxis]*(np.cos(phi)-1.) +
                     ampsin1[i][::ss, np.newaxis]*np.sin(phi) +
                     ampcos2[i][::ss, np.newaxis]*(np.ma.cos(2.*phi)-1.) +
                     ampsin2[i][::ss, np.newaxis]*np.ma.sin(2.*phi))
        # Compute PC amplitude
        amps = fp[i][::ss]*(np.max(phaseVars, axis=1) -
                            np.min(phaseVars, axis=1))
        amp = np.percentile(np.array(amps), [16, 50, 84])[[1, 2, 0]]
        amp[1] -= amp[0]
        amp[2] = amp[0]-amp[2]
        meta.spectrum_median.append(amp[0])
        meta.spectrum_err.append(amp[1:])

    # Convert the lists to an array
    meta.spectrum_median = np.array(meta.spectrum_median)
    if meta.fitter == 'lsq':
        meta.spectrum_err = np.ones((2, meta.nspecchan))*np.nan
    else:
        meta.spectrum_err = np.array(meta.spectrum_err).T

    return meta


def compute_fp(meta, log, fit_methods):
    # Save meta.y_param
    y_param = meta.y_param

    suffix = ''
    if meta.planetNumber > 0:
        suffix += f'_pl{meta.planetNumber}'
    if meta.channelNumber > 0:
        suffix += f'_ch{meta.channelNumber}'

    # Load eclipse depth
    meta.y_param = 'fp'+suffix
    fp = load_s5_saves(meta, log, fit_methods)
    if all(np.all(v == 0) for v in fp):
        # The parameter could not be found - try fpfs
        meta.y_param = 'fpfs'+suffix
        fp = load_s5_saves(meta, log, fit_methods)
        if all(np.all(v == 0) for v in fp):
            log.writelog('  Planet flux (fp or fpfs) was not in the list of '
                         'fitted parameters')
            log.writelog(f'  Skipping {y_param}')
            return meta

    # Reset meta.y_param
    meta.y_param = y_param

    meta.spectrum_median = []
    meta.spectrum_err = []
    meta.upper_limits_3sig = np.zeros(meta.nspecchan)
    meta.upper_limits_bool = np.zeros(meta.nspecchan, dtype=bool)
    meta.upper_limits_ind = []
    for i in range(meta.nspecchan):
        # Compute distribution of fp values
        flux = np.percentile(np.array(fp[i]), [16, 50, 84])[[1, 2, 0]]
        # Convert percentiles to upper and lower uncertainties
        flux[1] -= flux[0]
        flux[2] = flux[0]-flux[2]
        meta.spectrum_median.append(flux[0])
        meta.spectrum_err.append(flux[1:])
        # Look for fp values that have < 3-sigma detection significance
        if (flux[0] - 3*flux[2]) < 0:
            meta.upper_limits_ind.append(i)
        # Record 99.7th percentile (not 99.85) as 3-sigma upper limit
        # since this is NOT a two-sided distribution (like above)
        meta.upper_limits_3sig[i] = np.percentile(np.array(fp[i]), 99.7)
    if len(meta.upper_limits_ind) > 0:
        meta.upper_limits = True
        meta.upper_limits_bool[meta.upper_limits_ind] = True
        log.writelog("  The following channels have < 3-sigma detection" +
                     " significances and should have their dayside" +
                     " fluxes (fp) reported as upper limits:\n" +
                     f"  {meta.upper_limits_ind}")

    # Convert the lists to an array
    meta.spectrum_median = np.array(meta.spectrum_median)
    if meta.fitter == 'lsq':
        meta.spectrum_err = np.ones((2, meta.nspecchan))*np.nan
    else:
        meta.spectrum_err = np.array(meta.spectrum_err).T

    return meta


def compute_fn(meta, log, fit_methods):
    if ('poet_pc' in meta.run_myfuncs and
            'sinusoid_pc' not in meta.run_myfuncs):
        return compute_fn_poet(meta, log, fit_methods)
    elif ('quasilambert_pc' in meta.run_myfuncs):
        meta.spectrum_median = np.zeros(meta.nspecchan)
        meta.spectrum_err = np.ones((2, meta.nspecchan))*np.nan
        return meta

    # Save meta.y_param
    y_param = meta.y_param

    suffix = ''
    if meta.planetNumber > 0:
        suffix += f'_pl{meta.planetNumber}'
    if meta.channelNumber > 0:
        suffix += f'_ch{meta.channelNumber}'

    # Load eclipse depth
    meta.y_param = 'fp'+suffix
    fp = load_s5_saves(meta, log, fit_methods)
    if all(np.all(v == 0) for v in fp):
        # The parameter could not be found - try fpfs
        meta.y_param = 'fpfs'+suffix
        fp = load_s5_saves(meta, log, fit_methods)
        if all(np.all(v == 0) for v in fp):
            log.writelog('  Planet flux (fp or fpfs) was not in the list of '
                         'fitted parameters')
            log.writelog(f'  Skipping {y_param}')
            return meta

    # Load cosine amplitude
    meta.y_param = 'AmpCos1'+suffix
    ampcos = load_s5_saves(meta, log, fit_methods)
    if all(np.all(v == 0) for v in ampcos):
        # FINDME: The following only works if the model does not include any
        # terms other than Y10, Y11, Y20, Y22 (or other higher order terms
        # which evaluate to zero at the anti-stellar point). In general, should
        # use the compute_fp function.
        # FINDME: This is also not the nightside flux for starry models - just
        # the anti-stellar point flux. Really do need to use compute_fp instead
        meta.y_param = 'Y10'+suffix
        ampcos = load_s5_saves(meta, log, fit_methods)
        if all(np.all(v == 0) for v in ampcos):
            # The parameter could not be found - skip it
            log.writelog(f'  Parameter {meta.y_param} was not in the list of '
                         'fitted parameters')
            log.writelog(f'  Skipping {y_param}')
            return meta

    # Reset meta.y_param
    meta.y_param = y_param

    meta.spectrum_median = []
    meta.spectrum_err = []
    meta.upper_limits_3sig = np.zeros(meta.nspecchan)
    meta.upper_limits_bool = np.zeros(meta.nspecchan, dtype=bool)
    meta.upper_limits_ind = []
    for i in range(meta.nspecchan):
        # Compute distribution of fn values
        fluxes = fp[i]*(1-2*ampcos[i])
        flux = np.percentile(np.array(fluxes), [16, 50, 84])[[1, 2, 0]]
        # Convert percentiles to upper and lower uncertainties
        flux[1] -= flux[0]
        flux[2] = flux[0]-flux[2]
        meta.spectrum_median.append(flux[0])
        meta.spectrum_err.append(flux[1:])
        # Look for fn values that have < 3-sigma detection significance
        if meta.force_positivity and (flux[0] - 3*flux[2]) < 0:
            meta.upper_limits_ind.append(i)
        # Record 99.7th percentile (not 99.85) as 3-sigma upper limit
        # since this is NOT a two-sided distribution (like above)
        meta.upper_limits_3sig[i] = np.percentile(np.array(fluxes), 99.7)
    if len(meta.upper_limits_ind) > 0:
        meta.upper_limits = True
        meta.upper_limits_bool[meta.upper_limits_ind] = True
        log.writelog("  The following channels have < 3-sigma detection" +
                     " significances and should have their nightside" +
                     " fluxes (fn) reported as upper limits:\n" +
                     f"  {meta.upper_limits_ind}")

    # Convert the lists to an array
    meta.spectrum_median = np.array(meta.spectrum_median)
    if meta.fitter == 'lsq':
        meta.spectrum_err = np.ones((2, meta.nspecchan))*np.nan
    else:
        meta.spectrum_err = np.array(meta.spectrum_err).T

    return meta


def compute_fn_poet(meta, log, fit_methods):

    # Save meta.y_param
    y_param = meta.y_param

    suffix = ''
    if meta.planetNumber > 0:
        suffix += f'_pl{meta.planetNumber}'
    if meta.channelNumber > 0:
        suffix += f'_ch{meta.channelNumber}'

    # Load eclipse depth
    meta.y_param = 'fp'+suffix
    fp = load_s5_saves(meta, log, fit_methods)
    if all(np.all(v == 0) for v in fp):
        # The parameter could not be found - try fpfs
        meta.y_param = 'fpfs'+suffix
        fp = load_s5_saves(meta, log, fit_methods)
        if all(np.all(v == 0) for v in fp):
            log.writelog('  Planet flux (fp or fpfs) was not in the list of '
                         'fitted parameters')
            log.writelog(f'  Skipping {y_param}')
            return meta

    # Load cosine offset terms
    meta.y_param = 'cos2_off'+suffix
    cos2_off = load_s5_saves(meta, log, fit_methods)
    meta.y_param = 'cos1_off'+suffix
    cos1_off = load_s5_saves(meta, log, fit_methods)
    if all(np.all(v == 0) for v in cos1_off):
        # The parameter could not be found - skip it
        log.writelog(f'  Parameter {meta.y_param} was not in the list of '
                     'fitted parameters.')
        log.writelog(f'  Skipping {y_param}')
        return meta

    # Load cosine amplitude terms
    meta.y_param = 'cos2_amp'+suffix
    cos2_amp = load_s5_saves(meta, log, fit_methods)
    meta.y_param = 'cos1_amp'+suffix
    cos1_amp = load_s5_saves(meta, log, fit_methods)
    if all(np.all(v == 0) for v in cos1_amp):
        # The parameter could not be found - skip it
        log.writelog(f'  Parameter {meta.y_param} was not in the list of '
                     'fitted parameters.')
        log.writelog(f'  Skipping {y_param}')
        return meta

    # Reset meta.y_param
    meta.y_param = y_param

    meta.spectrum_median = []
    meta.spectrum_err = []
    meta.upper_limits_3sig = np.zeros(meta.nspecchan)
    meta.upper_limits_bool = np.zeros(meta.nspecchan, dtype=bool)
    meta.upper_limits_ind = []
    # Only need to calculate the flux at two points,
    # anti-stellar (180 deg) and sub-stellar (0 deg)
    deg = np.array([180, 0])
    ieclipse = 1
    for i in range(meta.nspecchan):
        # Compute phase curve
        phaseVars = (cos1_amp[i][:, np.newaxis]/2 *
                     np.cos(2*np.pi/360*(deg-cos1_off[i][:, np.newaxis])) +
                     cos2_amp[i][:, np.newaxis]/2 *
                     np.cos(4*np.pi/360*(deg-cos2_off[i][:, np.newaxis])))
        # Apply normalizing offset
        phaseVars += 1 - (phaseVars[:, ieclipse])[:, np.newaxis]
        # Compute nightside flux (at deg = 180)
        fluxes = fp[i]*phaseVars[:, 0]
        flux = np.percentile(fluxes, [16, 50, 84])[[1, 2, 0]]
        flux[1] -= flux[0]
        flux[2] = flux[0]-flux[2]
        meta.spectrum_median.append(flux[0])
        meta.spectrum_err.append(flux[1:])
        # Look for fn values that have < 3-sigma detection significance
        if meta.force_positivity and (flux[0] - 3*flux[2]) < 0:
            meta.upper_limits_ind.append(i)
        # Record 99.7th percentile (not 99.85) as 3-sigma upper limit
        # since this is NOT a two-sided distribution (like above)
        meta.upper_limits_3sig[i] = np.percentile(np.array(fluxes), 99.7)
    if len(meta.upper_limits_ind) > 0:
        meta.upper_limits = True
        meta.upper_limits_bool[meta.upper_limits_ind] = True
        log.writelog("  The following channels have < 3-sigma detection" +
                     " significances and should have their nightside" +
                     " fluxes (fn) reported as upper limits:\n" +
                     f"  {meta.upper_limits_ind}")

    # Convert the lists to an array
    meta.spectrum_median = np.array(meta.spectrum_median)
    if meta.fitter == 'lsq':
        meta.spectrum_err = np.ones((2, meta.nspecchan))*np.nan
    else:
        meta.spectrum_err = np.array(meta.spectrum_err).T

    return meta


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
    scale_height : float
        The scale height in units of the stellar radius.
    planet_R0 : float
        The reference radius in units of the stellar radius, or None.
    """
    if meta.planet_Rad is None:
        meta.planet_Rad = meta.spectrum_median
        if (meta.y_param_basic[:2] == 'rp' and
                meta.y_param_basic[-2:] == '^2'):
            meta.planet_Rad = np.sqrt(meta.planet_Rad)
        meta.planet_Rad = np.nanmean(meta.planet_Rad)
        meta.planet_Rad *= (meta.star_Rad*constants.R_sun /
                            constants.R_jup).si.value
    planet_R0 = meta.planet_R0
    if planet_R0 is not None:
        # Do not edit meta, as this function is called for each y_param
        planet_R0 = planet_R0*(constants.R_jup/(meta.star_Rad *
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

    return scale_height, planet_R0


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
    model_x = (model_x*getattr(units, meta.model_x_unit)).to_value(
        x_unit, equivalencies=units.spectral())
    # Undo any scaling (e.g. ppm) that was already applied to the model
    model_y = model_y/meta.model_y_scalar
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
            xunit = str(meta.x_unit)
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
            upper = line[meta.y_param+'_errorpos']*meta.y_scalar
            lower = line[meta.y_param+'_errorneg']*meta.y_scalar
            if not (np.isfinite(upper) or np.isfinite(lower)):
                nDec = 10
            else:
                nDec1, _ = roundToSigFigs(upper)
                nDec2, _ = roundToSigFigs(lower)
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
            # The "C" columns are already in math mode
            out += f"{val}^{{+{upper}}}_{{-{lower}}}"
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
