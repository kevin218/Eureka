
# WFC3 specific rountines go here
import multiprocessing as mp
import os

import astraeus.xarrayIO as xrio
import numpy as np
import scipy.interpolate as spi
import scipy.ndimage as spni
from astropy.io import fits
from tqdm import tqdm

from ..lib import suntimecorr, utc_tt, util
from . import background, nircam, optspex, plots_s3, sigrej, source_pos
from . import bright2flux as b2f
from . import hst_scan as hst


def preparation_step(meta, log):
    """Prepare the files and reference frames for WFC3 extraction.

    Separate images from spectra, identify scan directions, and determine
    the expected number of reads. When ``horizonsfile`` is ``'auto'``, use
    the spectroscopic FITS exposure headers to select a date range. Reuse or
    download the Horizons table before reading the reference frames.

    Parameters
    ----------
    meta : eureka.lib.readECF.MetaClass
        Stage 3 metadata with the WFC3 settings and input FITS file list.
    log : eureka.lib.logedit.Logedit
        Open reduction log.

    Returns
    -------
    meta : eureka.lib.readECF.MetaClass
        Updated metadata with the scan groups, direct-image centroids, and
        reference frames. Automatic Horizons mode also sets ``horizons_path``.
    log : eureka.lib.logedit.Logedit
        The same log with the preparation messages appended.

    Raises
    ------
    RuntimeError
        Automatic Horizons mode could not obtain a valid table from JPL.
    """
    meta.gain = 1

    meta, log = separate_direct(meta, log)
    meta, log = separate_scan_direction(meta, log)

    if getattr(meta, 'horizonsfile', None) == 'auto':
        headers = [fits.getheader(fname) for fname in meta.segment_list]
        start_jd = 2400000.5 + min(header['EXPSTART'] for header in headers)
        stop_jd = 2400000.5 + max(header['EXPEND'] for header in headers)
        cache_dir = os.path.join(meta.hst_cal, 'horizons')
        meta.horizons_path = str(suntimecorr.download_hst_vectors(
            start_jd, stop_jd, cache_dir))
        log.writelog(f'  Using HST Horizons table {meta.horizons_path}')

    if meta.segment_list[0].endswith('flt.fits'):
        # FLT files subtract first from last, 2 reads
        meta.nreads_full = 1
        meta.nreads = 1
    else:
        meta.nreads_full = 0
        nreads_list = []
        for fname in meta.segment_list:
            with fits.open(fname) as file:
                nreads_temp = file[1].header['SAMPNUM']
                if meta.nreads_full < nreads_temp:
                    meta.nreads_full = nreads_temp
                if nreads_temp not in nreads_list:
                    nreads_list.append(nreads_temp)
        meta.nreads = meta.nreads_full-1

        # Input observations have inconsistent number of reads.
        # Going to need to pad with NaNs.
        if len(nreads_list) > 1:
            log.writelog("WARNING: Input spectra have inconsistent numbers "
                         "of reads. Padding arrays with NaN values to make "
                         "all arrays the same size.")

    # Calculate centroid of direct image(s)
    # meta.centroid order is (y,x)
    meta.centroid = hst.imageCentroid(meta.direct_list, meta.centroidguess,
                                      meta.centroidtrim, meta.ny, meta.CRPIX1,
                                      meta.CRPIX2, meta.postarg1,
                                      meta.postarg2, meta, log)

    # Initialize list to hold centroid positions from later steps in this stage
    meta.centroids = []
    meta.guess = []
    meta.subdata_ref = []
    meta.subdiffmask_ref = []

    meta, log = get_reference_frames(meta, log)

    # Set to False so that Eureka! knows not to do photometry
    meta.photometry = False

    return meta, log


def get_reference_frames(meta, log):
    """Process the reference frames for each scan direction and save them
    in the meta object.

    Parameters
    ----------
    meta : eureka.lib.readECF.MetaClass
        The current metadata object.

    Returns
    -------
    meta : eureka.lib.readECF.MetaClass
        The updated metadata object.
    """
    # Temporarily override some values
    verbose = meta.verbose
    meta.verbose = False
    ncpu = meta.ncpu
    meta.ncpu = 1
    isplots_S3 = meta.isplots_S3
    meta.isplots_S3 = 0

    # Set some default values
    meta.firstFile = False
    meta.firstInBatch = False
    meta.int_start = 0
    meta.int_end = 0
    meta.files_per_batch = 1

    # Only have one reference frame for forward-only scans
    if (len(meta.iref) > 1 and
            (meta.n_scan0 == 0 or meta.n_scan1 == 0)):
        meta.iref = [meta.iref[0],]

    # Make sure reference frames exist
    for i in range(len(meta.iref)):
        while meta.iref[i] >= len(meta.segment_list):
            if len(meta.iref) > 1:
                meta.iref[i] -= 2
            else:
                meta.iref[i] -= 1

    # Make sure that the scan directions are in the right order
    if len(meta.iref) > 1 and meta.iref[0] % 2 != 0 and meta.scandir[0] == 0:
        meta.iref = meta.iref[::-1]
    elif len(meta.iref) > 1 and meta.iref[0] % 2 == 0 and meta.scandir[0] != 0:
        meta.iref = meta.iref[::-1]

    # Save the reference frame for each scan direction
    for i in meta.iref:
        log.writelog(f"Capturing info from reference frame {i}...")
        data = xrio.makeDataset()
        data, meta, log = read(meta.segment_list[i], data, meta, log)
        meta.n_int, meta.ny, meta.nx = data.flux.shape
        data, meta = _prepare_reference_frame(data, meta, log)
        # Need to add guess after trimming and before cut_aperture
        meta.guess.append(data.guess)
        data, meta, log = source_pos.source_pos_wrapper(data, meta, log, i)
        data, meta = b2f.convert_to_e(data, meta, log)
        data = flag_bg(data, meta, log)
        data = background.BGsubtraction(data, meta, log, i)
        cut_aperture(data, meta, log)

        # Save the reference values
        meta.subdata_ref.append(data.flux)
        meta.subdiffmask_ref.append(data.flatmask)

    # Restore input values
    meta.verbose = verbose
    meta.ncpu = ncpu
    meta.isplots_S3 = isplots_S3

    return meta, log


def _prepare_reference_frame(data, meta, log):
    """Apply detector-coordinate masks before trimming a reference frame.

    Parameters
    ----------
    data : Xarray Dataset
        The Dataset object containing the reference frame.
    meta : eureka.lib.readECF.MetaClass
        The current metadata object.
    log : logedit.Logedit
        The current log.

    Returns
    -------
    data : Xarray Dataset
        The updated Dataset object with applied masks.
    meta : eureka.lib.readECF.MetaClass
        The updated metadata object.
    log : logedit.Logedit
        The updated log.
    """
    data['mask'] = (['time', 'y', 'x'],
                    np.zeros(data.flux.shape, dtype=bool))
    if meta.manmask is not None:
        data = util.manmask(data, meta, log)

    data, meta = util.trim(data, meta)
    data['mask'] = util.check_nans(data['flux'], data['mask'],
                                   log, name='FLUX')
    data['mask'] = util.check_nans(data['err'], data['mask'],
                                   log, name='ERR')
    data['mask'] = util.check_nans(data['v0'], data['mask'],
                                   log, name='V0')
    return data, meta


def conclusion_step(data, meta, log):
    """Convert lists into arrays for saving and applies meta.sum_reads
    if requested.

    Parameters
    ----------
    data : Xarray Dataset
        The Dataset object.
    meta : eureka.lib.readECF.MetaClass
        The current metadata object.
    log : logedit.Logedit
        The current log.

    Returns
    -------
    data : Xarray Dataset
        The updated Dataset object.
    meta : eureka.lib.readECF.MetaClass
        The updated metadata object.
    log : logedit.Logedit
        The updated log.
    """

    meta.centroids = np.array(meta.centroids)
    meta.guess = np.array(meta.guess)
    meta.subdata_ref = np.array(meta.subdata_ref)
    meta.subdiffmask_ref = np.array(meta.subdiffmask_ref)

    # Delete the no-longer needed scandir attribute
    delattr(meta, 'scandir')

    return data, meta, log


def separate_direct(meta, log):
    """Separate out the direct observations from the science observations.

    Parameters
    ----------
    meta : eureka.lib.readECF.MetaClass
        The current metadata object.
    log : logedit.Logedit
        The current log.

    Returns
    -------
    obstimes : ndarray
        The times of each integration.
    CRPIX1 : float
        The CRPIX1 FITS header value.
    CRPIX2 : float
        The CRPIX2 FITS header value.
    postarg1 : float
        The POSTARG1 FITS header value.
    postarg2 : float
        The POSTARG2 FITS header value.
    ny : int
        The NAXIS2 FITS header value.
    meta : eureka.lib.readECF.MetaClass
        The updated metadata object.
    log : logedit.Logedit
        The updated log.

    Raises
    ------
    AssertionError
        All observations cannot be in imaging mode.
    AssertionError
        All observations cannot be spectroscopic.
    AssertionError
        Unknown OBSTYPE(s) encountered.
    """
    # Figure out which files are IMAGING or SPECTROSCOPIC
    obstypes = []
    obstimes = []
    postarg1 = []
    postarg2 = []
    CRPIX1 = []
    CRPIX2 = []
    for fname in meta.segment_list:
        with fits.open(fname) as file:
            obstypes.append(file[0].header['OBSTYPE'])
            obstimes.append(file[0].header['EXPSTART'])
            # Get the POSTARG2 parameter so we can
            # later separate scan directions
            postarg1.append(file[0].header['POSTARG1'])
            postarg2.append(file[0].header['POSTARG2'])
            CRPIX1.append(file[1].header['CRPIX1'])
            CRPIX2.append(file[1].header['CRPIX2'])
            ny = file[1].header['NAXIS2']
    obstypes = np.array(obstypes)
    obstimes = np.array(obstimes)
    postarg1 = np.array(postarg1)
    postarg2 = np.array(postarg2)
    CRPIX1 = np.array(CRPIX1)
    CRPIX2 = np.array(CRPIX2)

    # Make sure all the files are in order of observation time
    order = np.argsort(obstimes)
    meta.segment_list = meta.segment_list[order]
    obstypes = obstypes[order]
    obstimes = obstimes[order]
    postarg1 = postarg1[order]
    postarg2 = postarg2[order]
    CRPIX1 = CRPIX1[order]
    CRPIX2 = CRPIX2[order]

    if np.all(obstypes == 'IMAGING'):
        # All observations are in imaging mode
        raise AssertionError('All observations cannot be in imaging mode!\n'
                             'Eureka is currently not capable of handling '
                             'imaging datasets from Hubble/WFC3.')
    elif np.all(obstypes == 'SPECTROSCOPIC'):
        # All observations are in spectroscopy mode
        # This is an issue as an imaging mode observation is needed
        # for wavelength calibration
        raise AssertionError('All observations cannot be spectroscopic!\n'
                             'At least one direct image is needed for '
                             'wavelength calibration.')
    elif np.any(np.logical_and(obstypes != 'SPECTROSCOPIC',
                               obstypes != 'IMAGING')):
        # There is one or more unexpected OBSTYPEs - throw a useful error
        unknowns = obstypes[np.logical_and(obstypes != 'SPECTROSCOPIC',
                                           obstypes != 'IMAGING')]
        unknowns = np.unique(unknowns)
        raise AssertionError(f'Unknown OBSTYPE(s) encountered: {unknowns}.\n'
                             'Expected only SPECTROSCOPIC and IMAGING '
                             'OBSTYPEs.')
    else:
        # There is a mix of some direct images for wavelength calibration
        # and science spectra as expected

        # Make separate lists of direct images and science images
        meta.direct_list = meta.segment_list[obstypes == 'IMAGING']
        meta.n_img = len(meta.direct_list)
        meta.segment_list = meta.segment_list[obstypes == 'SPECTROSCOPIC']
        meta.num_data_files = len(meta.segment_list)
        postarg1 = postarg1[obstypes == 'SPECTROSCOPIC']
        postarg2 = postarg2[obstypes == 'SPECTROSCOPIC']
        CRPIX1 = CRPIX1[obstypes == 'SPECTROSCOPIC'][0]
        CRPIX2 = CRPIX2[obstypes == 'SPECTROSCOPIC'][0]

        # Figure out which direct image should be used by each science image
        # If there are multiple, this will use the most recent one
        # If there haven't been any yet, will use the next one
        direct_times = obstimes[obstypes == 'IMAGING']
        science_times = obstimes[obstypes == 'SPECTROSCOPIC']
        meta.direct_index = np.zeros(meta.segment_list.shape, dtype=int)
        for i, t in enumerate(science_times):
            mask = t > direct_times
            if np.any(mask):
                index = np.flatnonzero(mask)[-1]
            else:
                index = 0
            meta.direct_index[i] = index

    meta.obstimes = science_times
    meta.CRPIX1 = CRPIX1
    meta.CRPIX2 = CRPIX2
    meta.postarg1 = postarg1
    meta.postarg2 = postarg2
    meta.ny = ny

    return meta, log


def separate_scan_direction(meta, log):
    """Separate alternating scan directions.

    Parameters
    ----------
    obstimes : ndarray
        The times for each integration.
    postarg2 : float
        The POSTARG2 FITS header value.
    meta : eureka.lib.readECF.MetaClass
        The current metadata object.
    log : logedit.Logedit
        The current log.

    Returns
    -------
    meta : eureka.lib.readECF.MetaClass
        The updated metadata object.
    log : logedit.Logedit
        The updated log.
    """
    # Assign scan direction
    meta.scandir = np.zeros(meta.num_data_files, dtype=int)
    meta.n_scan0 = 0
    meta.n_scan1 = 0
    scan0 = meta.postarg2[0]
    scan1 = meta.postarg2[1]
    for m in range(meta.num_data_files):
        if meta.postarg2[m] == scan0:
            meta.n_scan0 += 1
        elif meta.postarg2[m] == scan1:
            meta.scandir[m] = 1
            meta.n_scan1 += 1
        else:
            log.writelog(f'WARNING: Unknown scan direction for file {m},'
                         f' {meta.segment_list[m]}.')
            # Guess based on closest postarg2 value
            if np.abs(meta.postarg2[m]-scan0) < np.abs(meta.postarg2[m]-scan1):
                meta.n_scan0 += 1
            else:
                meta.scandir[m] = 1
                meta.n_scan1 += 1

    log.writelog(f"# of files in scan direction 0: {meta.n_scan0}",
                 mute=(not meta.verbose))
    log.writelog(f"# of files in scan direction 1: {meta.n_scan1}",
                 mute=(not meta.verbose))

    # Group frames into frame, batch, and orbit number
    meta.framenum, meta.batchnum, meta.orbitnum = \
        hst.groupFrames(meta.obstimes)

    return meta, log


def _fill_missing_read_times(jd, exptime):
    """Fill missing read times without changing the finite timestamps.

    Interpolate internal gaps. For padded reads at either end, use distinct
    times separated by one tenth of the nominal read cadence. ``jd`` is in
    days and ``exptime`` is in seconds; the latter supplies the cadence when
    only one finite timestamp is available.
    """
    time = np.array(jd, dtype=float, copy=True)
    finite_inds = np.flatnonzero(np.isfinite(time))
    missing_inds = np.flatnonzero(~np.isfinite(time))
    if missing_inds.size == 0:
        return time
    if finite_inds.size == 0:
        raise ValueError('Cannot fill WFC3 read times without a finite '
                         'timestamp.')

    if finite_inds.size > 1:
        cadence = np.median(np.diff(time[finite_inds]) / np.diff(finite_inds))
    else:
        cadence = exptime / 86400.
    if not np.isfinite(cadence) or cadence <= 0:
        raise ValueError('Missing WFC3 read times require a positive cadence.')

    time[missing_inds] = np.interp(missing_inds, finite_inds,
                                   time[finite_inds])
    first, last = finite_inds[[0, -1]]
    step = cadence / 10
    time[:first] = time[first] - step*np.arange(first, 0, -1)
    time[last+1:] = time[last] + step*np.arange(1, len(time)-last)
    return time


def read(filename, data, meta, log):
    '''Read and prepare one WFC3 spectroscopic FITS exposure.

    When a Horizons table is available, apply its light-travel-time correction
    to the read midpoints and convert them to BJD_TDB. Otherwise, use the
    uncorrected read times with the existing ``HJD_UTC`` label.

    Parameters
    ----------
    filename : str
        Path to an IMA or FLT exposure file.
    data : xarray.Dataset
        Dataset to populate with the prepared exposure and FITS headers.
    meta : eureka.lib.readECF.MetaClass
        WFC3 metadata from ``preparation_step``, including scan information,
        calibration settings, and the resolved Horizons path in automatic
        mode.
    log : eureka.lib.logedit.Logedit
        Open reduction log.

    Returns
    -------
    data : xarray.Dataset
        Prepared science, uncertainty, and DQ arrays, with exposure metadata
        and the time coordinates used by extraction.
    meta : eureka.lib.readECF.MetaClass
        Updated metadata for this file.
    log : eureka.lib.logedit.Logedit
        The same log with exposure processing messages appended.

    Raises
    ------
    ValueError
        The selected Horizons table is invalid or does not span the read
        timestamps.
    '''
    # Determine image size and filter/grism
    # Returned arrays must remain usable without locking the source FITS file.
    with fits.open(filename, memmap=False) as hdulist:
        data.attrs['filename'] = filename
        data.attrs['mhdr'] = hdulist[0].header
        data.attrs['shdr'] = hdulist[1].header
        meta.nx = data.attrs['shdr']['NAXIS1']
        meta.ny = data.attrs['shdr']['NAXIS2']
        meta.filter = data.attrs['mhdr']['FILTER']
        meta.detector = data.attrs['mhdr']['DETECTOR']
        meta.flatoffset = [[-1*data.attrs['shdr']['LTV2'],
                            -1*data.attrs['shdr']['LTV1']]]
        data.attrs['exptime'] = data.attrs['mhdr']['EXPTIME']
        flux_units = data.attrs['shdr']['BUNIT']
        temp_scandir = meta.scandir[filename == meta.segment_list]

        # Determine if we are using IMA or FLT files
        if not filename.endswith('flt.fits'):
            meta.nreads_local = data.attrs['shdr']['SAMPNUM']
        else:
            meta.nreads_local = 1

        start = 0
        end = meta.nreads_local
        if meta.nreads_local != meta.nreads_full:
            # File had one fewer read, figure out which side to pad with NaN
            if temp_scandir == 0:
                start = 0
                end = meta.nreads_local
            else:
                start = 1
                end = meta.nreads_local+1

        shape = (meta.nreads_full, meta.ny, meta.nx)
        sci = np.full(shape, np.nan)  # Flux
        err = np.full(shape, np.nan)  # Error
        dq = np.full(shape, np.nan)  # Flags
        jd = np.full(meta.nreads_full, np.nan)  # Time
        # Important to use nreads_local instead of nreads below
        for j, rd in zip(range(start, end), range(meta.nreads_local, 0, -1)):
            sci[j] = hdulist['SCI', rd].data
            err[j] = hdulist['ERR', rd].data
            dq[j] = hdulist['DQ', rd].data
            jd[j] = (2400000.5+hdulist['SCI', rd].header['ROUTTIME']
                     - 0.5*hdulist['SCI', rd].header['DELTATIM']/3600/24)

    # Find the indices where there were actually reads (to use lower down)
    goodInds = ~np.all(np.isnan(sci), axis=(1, 2))

    ra = data.attrs['mhdr']['RA_TARG']*np.pi/180
    dec = data.attrs['mhdr']['DEC_TARG']*np.pi/180
    frametime = (2400000.5+0.5*(data.attrs['mhdr']['EXPSTART']
                                + data.attrs['mhdr']['EXPEND']))

    # Padded reads need distinct finite coordinates for xarray alignment.
    jd = _fill_missing_read_times(jd, data.attrs['exptime'])

    if meta.horizonsfile == 'auto':
        horizon_path = meta.horizons_path
    elif meta.horizonsfile is not None:
        horizon_path = os.path.join(meta.hst_cal, meta.horizonsfile)
    if meta.horizonsfile is not None and os.path.isfile(horizon_path):
        # Apply light-time correction, convert to BJD_TDB
        # Horizons file created for HST around time of observations
        bjd_corr = suntimecorr.suntimecorr(ra, dec, jd, horizon_path)
        bjdutc = jd + bjd_corr/86400.
        # FINDME: this was utc_tt, but I believe it should have
        # been utc_tdb instead
        leapdir_path = os.path.join(meta.hst_cal,
                                    *meta.leapdir.split(os.sep))
        time = utc_tt.utc_tdb(bjdutc, leapdir_path, log)
        frametime = utc_tt.utc_tdb(frametime+bjd_corr/86400., leapdir_path,
                                   log)
        time_units = 'BJD_TDB'
    else:
        if meta.firstFile:
            log.writelog("WARNING: No Horizons file found. Using HJD_UTC "
                         "rather than BJD_TDB.")
        time = jd
        time_units = 'HJD_UTC'
    data.attrs['frametime'] = frametime

    # Create flux-like DataArrays
    data['flux'] = xrio.makeFluxLikeDA(sci, time, flux_units, time_units,
                                       name='flux')
    data['err'] = xrio.makeFluxLikeDA(err, time, flux_units, time_units,
                                      name='err')
    data['dq'] = xrio.makeFluxLikeDA(dq, time, "None", time_units,
                                     name='dq')

    # Calculate centroids for each frame
    centroids = np.full((meta.nreads_full, 2), np.nan)
    # Figure out which direct image is the relevant one for this observation
    image_number = np.flatnonzero(meta.segment_list == filename)[0]
    centroid_index = meta.direct_index[image_number]
    # Use the same centroid for each read
    # Only set the centroids of non-NaN reads
    centroids[goodInds, 0] = meta.centroid[centroid_index][0]
    centroids[goodInds, 1] = meta.centroid[centroid_index][1]
    meta.centroids.append(centroids)

    # Calculate trace
    if meta.firstInBatch:
        log.writelog(f"\n  Calculating wavelength assuming {meta.filter} "
                     f"filter/grism...", mute=(not meta.verbose))
    xrange = np.arange(0, meta.nx)
    # wavelength in microns
    wave = hst.calibrateLambda(xrange, centroids[goodInds][0].tolist(),
                               meta.filter)/1e4
    # Assume no skew over the detector
    wave_2d = wave*np.ones((meta.ny, 1))
    wave_units = 'microns'
    data['wave_2d'] = (['y', 'x'], wave_2d)
    data['wave_2d'].attrs['wave_units'] = wave_units

    # Divide data by flat field
    if meta.flatfile is None and meta.firstFile:
        log.writelog('No flat frames found.')
    else:
        data, meta, log = flatfield(data, meta, log)

    # Compute differences between non-destructive reads
    diffdata, meta, log = difference_frames(data, meta, log)

    # Determine read noise and gain
    readNoise = np.mean((data.attrs['mhdr']['READNSEA'],
                         data.attrs['mhdr']['READNSEB'],
                         data.attrs['mhdr']['READNSEC'],
                         data.attrs['mhdr']['READNSED']))
    v0 = readNoise**2*np.ones_like(diffdata.flux.values)  # Units of electrons
    diffdata['v0'] = (['time', 'y', 'x'], v0)

    # Assign dq to diffdata
    # This is a bit of a hack, but dq is not currently being used
    if meta.nreads_full > 1:
        diffdata['dq'] = data.dq[:-1]
    else:
        diffdata['dq'] = data.dq

    # Assign wavelength to diffdata
    diffdata['wave'] = (['x'], wave)
    diffdata['wave'].attrs['wave_units'] = wave_units
    diffdata['wave_2d'] = (['y', 'x'], wave_2d)
    diffdata['wave_2d'].attrs['wave_units'] = wave_units

    # Figure out which read this file starts and ends with
    diffdata.attrs['intstart'] = image_number*meta.nreads
    diffdata.attrs['intend'] = (image_number+1)*meta.nreads

    # Copy science and master headers
    diffdata.attrs['shdr'] = data.attrs['shdr']
    diffdata.attrs['mhdr'] = data.attrs['mhdr']
    diffdata.attrs['filename'] = data.attrs['filename']

    diffdata['scandir'] = (['time'], np.repeat(temp_scandir, meta.nreads))
    # Initialize bad pixel mask (False = good, True = bad)
    diffdata['mask'] = (['time', 'y', 'x'],
                        np.zeros_like(diffdata.flux, dtype=bool))

    return diffdata, meta, log


def flatfield(data, meta, log):
    '''Perform flatfielding.

    Parameters
    ----------
    data : Xarray Dataset
        The Dataset object.
    meta : eureka.lib.readECF.MetaClass
        The metadata object.
    log : logedit.Logedit
        The current log.

    Returns
    -------
    data : Xarray Dataset
        The updated Dataset object with flatfielding applied.
    meta : eureka.lib.readECF.MetaClass
        The metadata object.
    log : logedit.Logedit
        The current log.
    '''
    if meta.firstInBatch:
        log.writelog(f'  Performing flat fielding using:\n'
                     f'    {meta.flatfile}',
                     mute=(not meta.verbose))
    flatfile_path = os.path.join(meta.hst_cal,
                                 *meta.flatfile.split(os.sep))
    # Make list of master flat field frames
    tempflat, tempmask = hst.makeflats(flatfile_path,
                                       [np.mean(data.wave_2d.values,
                                                axis=0), ],
                                       [[0, meta.nx], ], [[0, meta.ny], ],
                                       meta.flatoffset, 1, meta.ny, meta.nx,
                                       sigma=meta.flatsigma,
                                       isplots=meta.isplots_S3)
    subflat = tempflat[0]
    flatmask = tempmask[0]

    time_units = data.flux.attrs['time_units']
    data['flatmask'] = xrio.makeFluxLikeDA(flatmask[np.newaxis],
                                           data.time.values[:1], "None",
                                           time_units, name='flatmask')

    # Calculate reduced image
    subflat[flatmask] = 1
    subflat[subflat == 0] = 1
    data['flux'] /= subflat

    return data, meta, log


def difference_frames(data, meta, log):
    '''Compute differenced frames.

    Parameters
    ----------
    data : Xarray Dataset
        The Dataset object.
    meta : eureka.lib.readECF.MetaClass
        The metadata object.
    log : logedit.Logedit
        The current log.

    Returns
    -------
    data : Xarray Dataset
        The updated Dataset object differenced frames.
    meta : eureka.lib.readECF.MetaClass
        The metadata object.
    log : logedit.Logedit
        The current log.
    '''
    if meta.nreads_full > 1:
        # Subtract pairs of subframes
        if meta.firstInBatch:
            log.writelog('  Differencing non-destructive reads...',
                         mute=(not meta.verbose))

        difftime = data.time[:-1] + 0.5*np.ediff1d(data.time)
        diffflux = np.zeros((meta.nreads, meta.ny, meta.nx))
        differr = np.zeros((meta.nreads, meta.ny, meta.nx))
        for n in range(meta.nreads):
            diffflux[n] = data.flux[n+1]-data.flux[n]
            differr[n] = np.sqrt(data.err[n+1]**2+data.err[n]**2)
    else:
        # FLT data has already been differenced
        difftime = data.time
        diffflux = data.flux
        differr = data.err

    # Temporarily set this value for now
    meta.n_int = meta.nreads

    diffmask = np.ones((meta.nreads, meta.ny, meta.nx), dtype=bool)
    guess = np.zeros((meta.nreads), dtype=int)
    for n in range(meta.nreads):
        if np.all(np.isnan(diffflux[n])):
            # This file had one fewer read, so skip this "filler" read
            continue
        diffmask[n] = data['flatmask'][0][0]
        if meta.nreads > 1:
            threshold = meta.diffthresh * np.median(
                differr[n], axis=1)[:, np.newaxis]
            mask = differr[n] > threshold
            diffmask[n][mask] = True
        else:
            # Don't use diffthresh for FLT files
            pass

        # Guess spectrum position only using subarray region
        masked_data = np.ma.masked_where(
            diffmask[n, meta.ywindow[0]:meta.ywindow[1],
                     meta.xwindow[0]:meta.xwindow[1]],
            diffflux[n, meta.ywindow[0]:meta.ywindow[1],
                     meta.xwindow[0]:meta.xwindow[1]])
        guess[n] = (np.median(np.ma.where(masked_data >
                                          np.ma.mean(masked_data))[0])
                    + meta.ywindow[0]).astype(int)
    # Guess may be skewed if first read is zeros
    if guess[0] < 0 or guess[0] > meta.ny:
        guess[0] = guess[1]

    # Compute full scan length
    if meta.firstInBatch:
        log.writelog('  Computing scan height...',
                     mute=(not meta.verbose))
    scanHeight = np.zeros(meta.nreads)
    for i in range(meta.nreads):
        if np.all(np.isnan(diffflux[i])):
            # This file had one fewer read, so skip this "filler" read
            continue
        scannedData = np.sum(diffflux[i], axis=1)
        xmin = np.min(guess)
        xmax = np.max(guess)
        scannedData /= np.median(scannedData[xmin:xmax+1])
        scannedData -= 0.5
        yrng = range(meta.ny)
        spline = spi.UnivariateSpline(yrng, scannedData[yrng], k=3, s=0)
        roots = spline.roots()
        scanHeight[i] = roots[1]-roots[0]

    # Create Xarray Dataset with updated time axis for differenced frames
    flux_units = data.flux.attrs['flux_units']
    time_units = data.flux.attrs['time_units']
    diffdata = xrio.makeDataset()
    diffdata['flux'] = xrio.makeFluxLikeDA(diffflux, difftime, flux_units,
                                           time_units, name='flux')
    diffdata['err'] = xrio.makeFluxLikeDA(differr, difftime, flux_units,
                                          time_units, name='err')
    diffdata['flatmask'] = xrio.makeFluxLikeDA(diffmask, difftime, "None",
                                               time_units, name='mask')
    variance = np.zeros_like(diffdata.flux.values)
    diffdata['variance'] = xrio.makeFluxLikeDA(variance, difftime, flux_units,
                                               time_units, name='variance')
    diffdata['guess'] = xrio.makeTimeLikeDA(guess, difftime, 'pixels',
                                            time_units, 'guess')
    diffdata['scanHeight'] = xrio.makeTimeLikeDA(scanHeight, difftime,
                                                 'pixels', time_units,
                                                 'scanHeight')

    return diffdata, meta, log


def flag_bg(data, meta, log):
    '''Outlier rejection of sky background along time axis.

    Parameters
    ----------
    data : Xarray Dataset
        The Dataset object.
    meta : eureka.lib.readECF.MetaClass
        The metadata object.
    log : logedit.Logedit
        The current log.

    Returns
    -------
    data : Xarray Dataset
        The updated Dataset object with outlier background pixels flagged.
    '''
    log.writelog('  Performing background outlier rejection...',
                 mute=(not meta.verbose))

    for p in range(2):
        iscans = np.nonzero(data.scandir.values == p)[0]
        if len(iscans) > 0:
            for n in range(meta.nreads):
                iscan = iscans[n::meta.nreads]
                # Set limits on the sky background
                x1 = (data.guess.values[iscan].min()-meta.bg_hw).astype(int)
                x2 = (data.guess.values[iscan].max()+meta.bg_hw).astype(int)
                bgdata1 = data.flux[iscan, :x1]
                bgmask1 = data.mask[iscan, :x1]
                bgdata2 = data.flux[iscan, x2:]
                bgmask2 = data.mask[iscan, x2:]
                if meta.use_estsig:
                    bgerr1 = np.median(data.err[iscan, :x1])
                    bgerr2 = np.median(data.err[iscan, x2:])
                    estsig1 = [bgerr1 for j in range(len(meta.bg_thresh))]
                    estsig2 = [bgerr2 for j in range(len(meta.bg_thresh))]
                else:
                    estsig1 = None
                    estsig2 = None
                data['mask'][iscan, :x1] = sigrej.sigrej(bgdata1,
                                                         meta.bg_thresh,
                                                         bgmask1, estsig1)
                data['mask'][iscan, x2:] = sigrej.sigrej(bgdata2,
                                                         meta.bg_thresh,
                                                         bgmask2, estsig2)

    return data


def fit_bg(dataim, datamask, datav0, datavariance, guess, n, meta, isplots=0):
    """Fit for a non-uniform background.

    Uses the code written for NIRCam, but adds on some extra steps

    Parameters
    ----------
    dataim : ndarray (2D)
        The 2D image array.
    datamask : ndarray (2D)
        A boolean array of which data (set to True) should be masked.
    datav0 : ndarray (2D)
        readNoise**2.
    datavariance : ndarray (2D)
        Initially an all zeros array.
    n : int
        The current integration.
    meta : eureka.lib.readECF.MetaClass
        The metadata object.
    isplots : int; optional
        The plotting verbosity, by default False.

    Returns
    -------
    bg : ndarray (2D)
        The fitted background level.
    mask : ndarray (2D)
        The updated boolean mask after background subtraction, where True
        values should be masked.
    datav0 : ndarray (2D)
        readNoise**2+np.mean(bgerr**2)
    datavariance : ndarray (2D)
        abs(dataim) / meta.gain + datav0
    n : int
        The current integration number.
    """
    y2 = guess + meta.bg_hw + 1
    y1 = guess - meta.bg_hw

    bg, mask = background.fitbg(dataim, meta, datamask, y1, y2,
                                deg=meta.bg_deg, threshold=meta.p3thresh,
                                isrotate=2, isplots=isplots)

    # Calculate variance assuming background dominated rather than
    # read noise dominated
    n_unmasked = np.sum(~mask, axis=0)
    with np.errstate(divide='ignore', invalid='ignore'):
        bgerr = np.std(bg, axis=0) / np.sqrt(n_unmasked)
    bgerr[~np.isfinite(bgerr)] = 0.
    datav0 += np.mean(bgerr**2)
    datavariance = abs(dataim) / meta.gain + datav0

    return bg, mask, datav0, datavariance, n


def correct_drift2D(data, meta, log, m):
    """Correct for calculated 2D drift.

    Parameters
    ----------
    data : Xarray Dataset
        The Dataset object.
    meta : eureka.lib.readECF.MetaClass
        The metadata object.
    log : logedit.Logedit
        The current log.
    m : int
        The current file number.

    Returns
    -------
    data : Xarray Dataset
        The updated Dataset object after 2D drift correction.
    meta : eureka.lib.readECF.MetaClass
        The updated metadata object.
    log : logedit.Logedit
        The current log.
    """
    def writeDrift2D(arg):
        value, n = arg
        # Assign to array of spectra and uncertainties
        drift2D[n] = value
        return

    log.writelog("  Calculating 2D drift...", mute=(not meta.verbose))
    drift2D = np.full((meta.n_int, 2), np.nan)
    if meta.ncpu == 1:
        # Only 1 CPU
        for n in range(meta.n_int):
            if np.all(np.isnan(data.flux[n])):
                # This file had one fewer read, so skip this "filler" read
                continue
            # Get read number
            r = n % meta.nreads
            # Get index of reference frame
            # (0 = forward scan, 1 = reverse scan)
            p = data.scandir.values[n]
            writeDrift2D(hst.calcDrift2D((meta.subdata_ref[p][r] *
                                          ~meta.subdiffmask_ref[p][r]),
                                         (data.flux[n]*~data.flatmask[n]),
                                         n))
    else:
        # Multiple CPUs
        pool = mp.Pool(meta.ncpu)
        jobs = []
        for n in range(meta.n_int):
            if np.all(np.isnan(data.flux[n])):
                # This file had one fewer read, so skip this "filler" read
                continue
            # Get read number
            r = n % meta.nreads
            # Get index of reference frame
            # (0 = forward scan, 1 = reverse scan)
            p = data.scandir.values[n]
            res = pool.apply_async(hst.calcDrift2D,
                                   args=((meta.subdata_ref[p][r] *
                                          ~meta.subdiffmask_ref[p][r]),
                                         (data.flux[n]*~data.flatmask[n]),
                                         n),
                                   callback=writeDrift2D)
            jobs.append(res)
        pool.close()
        iterfn = jobs
        if meta.verbose:
            iterfn = tqdm(iterfn)
        for job in iterfn:
            job.get()

    # Save the fitted drifts in the data object
    data['centroid_x'] = (['time'], drift2D[:, 0])
    data.centroid_x.attrs['units'] = 'pixels'
    data['centroid_y'] = (['time'], drift2D[:, 1])
    data.centroid_y.attrs['units'] = 'pixels'

    log.writelog("  Performing rough, pixel-scale drift correction...",
                 mute=(not meta.verbose))
    drift2D_int = np.round(drift2D, 0)
    # Correct for drift by integer pixel numbers, no interpolation
    for n in range(meta.n_int):
        data.flux[n] = spni.shift(data.flux[n],
                                  -1*drift2D_int[n, ::-1], order=0,
                                  mode='constant', cval=0)
        data.mask[n] = spni.shift(data.mask[n],
                                  -1*drift2D_int[n, ::-1], order=0,
                                  mode='constant', cval=0)
        data.variance[n] = spni.shift(data.variance[n],
                                      -1*drift2D_int[n, ::-1],
                                      order=0, mode='constant', cval=0)
        data.bg[n] = spni.shift(data.bg[n],
                                -1*drift2D_int[n, ::-1], order=0,
                                mode='constant', cval=0)

    # Outlier rejection of full frame along time axis
    if meta.files_per_batch == 1 and meta.firstFile:
        log.writelog("  WARNING: It is recommended to run Eureka! in batch\n"
                     "  mode (nfiles >> 1) for WFC3 data to allow full-frame\n"
                     "  outlier rejection.")
    elif meta.files_per_batch > 1:
        log.writelog("  Performing full-frame outlier rejection...",
                     mute=(not meta.verbose))
        for p in range(2):
            iscans = np.nonzero(data.scandir.values == p)[0]
            if len(iscans) > 0:
                for n in range(meta.nreads):
                    iscan = iscans[n::meta.nreads]
                    data.mask[iscan] = sigrej.sigrej(data.flux[iscan],
                                                     meta.bg_thresh,
                                                     data.mask[iscan])

    log.writelog("  Performing sub-pixel drift correction...",
                 mute=(not meta.verbose))
    # Get indices for each pixel
    ix = range(meta.subnx)
    iy = range(meta.subny)
    # Define the degrees of the bivariate spline
    kx, ky = (1, 1)  # FINDME: should be using (3,3)
    # Correct for drift
    for n in range(meta.n_int):
        if np.all(np.isnan(drift2D[n])):
            # This file had one fewer read, so skip this "filler" read
            continue
        # Need to swap ix and iy because of numpy
        spline = spi.RectBivariateSpline(iy, ix, data.flux[n], kx=kx,
                                         ky=ky, s=0)
        # Need to subtract drift2D since documentation says (where im1 is
        # the reference image)
        # "Measures the amount im2 is offset from im1 (i.e., shift im2 by
        # -1 * these #'s to match im1)"
        data.flux[n] = spline((iy-drift2D[n, 1] +
                               drift2D_int[n, 1]).flatten(),
                              (ix-drift2D[n, 0] +
                               drift2D_int[n, 0]).flatten())
        # Need to be careful with shifting the mask. Do the shifting, and
        # mask whichever pixel was closest to the one that had been masked
        spline = spi.RectBivariateSpline(iy, ix, data.mask[n].data.astype(int),
                                         kx=kx, ky=ky, s=0)
        mask_temp = spline((iy-drift2D[n, 1] +
                            drift2D_int[n, 1]).flatten(),
                           (ix-drift2D[n, 0] +
                            drift2D_int[n, 0]).flatten())
        # Fractional masking won't work - make sure it is all boolean
        data.mask[n] = np.round(mask_temp).astype(bool)
        spline = spi.RectBivariateSpline(iy, ix, data.variance[n], kx=kx,
                                         ky=ky, s=0)
        data.variance[n] = spline((iy-drift2D[n, 1] +
                                   drift2D_int[n, 1]).flatten(),
                                  (ix-drift2D[n, 0] +
                                   drift2D_int[n, 0]).flatten())
        spline = spi.RectBivariateSpline(iy, ix, data.bg[n], kx=kx,
                                         ky=ky, s=0)
        data.bg[n] = spline((iy-drift2D[n, 1] +
                             drift2D_int[n, 1]).flatten(),
                            (ix-drift2D[n, 0] +
                             drift2D_int[n, 0]).flatten())

    return data, meta, log


def _aperture_bounds(guess, spec_hw, ny):
    """Return the extraction rows, keeping the aperture inside the image."""
    ap_y1 = int(guess-spec_hw)
    ap_y2 = int(guess+spec_hw+1)
    if ap_y1 < 0:
        ap_y1 = 0
        ap_y2 = 2*spec_hw + 1
    if ap_y2 > ny:
        ap_y2 = ny
        ap_y1 = ny - (2*spec_hw + 1)
    return ap_y1, ap_y2


def _interpolate_profile_gaps(medflux):
    """Fill masked template pixels along dispersion without smoothing."""
    clean = medflux.filled(np.nan)
    xx = np.arange(clean.shape[1])
    for row, missing in enumerate(np.ma.getmaskarray(medflux)):
        if not np.any(missing):
            continue
        good = ~missing
        if np.count_nonzero(good) == 1:
            clean[row, missing] = clean[row, good][0]
        elif np.count_nonzero(good) > 1:
            interp = spi.interp1d(xx[good], clean[row, good], 'linear',
                                  fill_value='extrapolate')
            clean[row, missing] = interp(xx[missing])
    return clean


def _read_median_profiles(data, meta, log, profile_cache=None):
    """Clean a median profile for each read position and scan direction.

    Called on the current batch after background subtraction and 2D drift
    correction, so the templates share the extraction frames' coordinates.
    When batches are linked, cache the first usable template for each read
    position and scan direction.
    """
    log.writelog('  Preparing median profiles per read and scan direction...',
                 mute=(not meta.verbose))
    if getattr(meta, 'indep_batches', False):
        profile_cache = None
    flux = data.flux.values
    err = data.err.values
    mask = (data.mask.values | ~np.isfinite(flux) | ~np.isfinite(err))
    if 'flatmask' in data:
        # Missing IMA reads retain an entirely masked flatmask even if drift
        # correction has filled their science arrays with finite zeros.
        missing_reads = np.all(data.flatmask.values, axis=(1, 2))
        mask[missing_reads] = True

    read_position = np.arange(meta.n_int) % meta.nreads
    profiles = dict(profile_cache) if profile_cache is not None else {}
    for scandir in np.unique(data.scandir.values):
        for read in range(meta.nreads):
            key = (scandir, read)
            if key in profiles:
                continue
            indices = ((data.scandir.values == scandir) &
                       (read_position == read))
            if not np.any(indices):
                continue
            medflux = np.ma.median(np.ma.masked_array(
                flux[indices], mask=mask[indices]), axis=0)
            mederr = np.ma.median(np.ma.masked_array(
                err[indices], mask=mask[indices]), axis=0)
            ap_y1, ap_y2 = _aperture_bounds(
                meta.guess[int(scandir)].values[read], meta.spec_hw,
                flux.shape[1])
            usable_rows = np.any(
                ~np.ma.getmaskarray(medflux)[ap_y1:ap_y2], axis=1)
            if not np.any(usable_rows):
                # Do not cache an empty template: a later batch may provide the
                # first usable source aperture at this position/direction.
                profiles[key] = np.zeros(flux.shape[1:])
                continue

            medflux = np.ma.array(medflux.filled(np.nan),
                                  mask=np.ma.getmaskarray(medflux))
            if meta.window_len > 1:
                clean = optspex.get_clean(data, meta, log, medflux, mederr)
            else:
                # Missing pixels must be repaired even without smoothing:
                # later batches can have valid data at these same pixels.
                clean = _interpolate_profile_gaps(medflux)
            profiles[key] = np.ma.masked_invalid(clean).filled(0.)
            # Entirely unobserved rows cannot be interpolated along dispersion.
            # Retry these or nonpositive source apertures in a later batch.
            if (profile_cache is not None and np.all(usable_rows) and
                    np.all(np.isfinite(clean[ap_y1:ap_y2])) and
                    np.any(profiles[key][ap_y1:ap_y2] > 0)):
                profile_cache[key] = profiles[key]
    return profiles


def cut_aperture(data, meta, log, profile_cache=None):
    """Select the aperture region out of each trimmed image.

    Parameters
    ----------
    data : Xarray Dataset
        The Dataset object.
    meta : eureka.lib.readECF.MetaClass
        The metadata object.
    log : logedit.Logedit
        The current log.
    profile_cache : dict; optional
        WFC3 median profiles keyed by scan direction and read position.
        Reused and extended unless ``meta.indep_batches`` is True. The caller
        resets this cache for each aperture/background combination.

    Returns
    -------
    apdata : ndarray
        The flux values over the aperture region.
    aperr : ndarray
        The noise values over the aperture region.
    apmask : ndarray
        The mask values over the aperture region. True values should be masked.
    apbg : ndarray
        The background flux values over the aperture region.
    apv0 : ndarray
        The v0 values over the aperture region.
    apmedflux : ndarray
        The median flux over the aperture region.
    """
    log.writelog('  Extracting aperture region...',
                 mute=(not meta.verbose))

    apdata = np.zeros((meta.n_int, meta.spec_hw*2+1, meta.subnx))
    aperr = np.zeros((meta.n_int, meta.spec_hw*2+1, meta.subnx))
    apmask = np.ones((meta.n_int, meta.spec_hw*2+1, meta.subnx), dtype=bool)
    apbg = np.zeros((meta.n_int, meta.spec_hw*2+1, meta.subnx))
    apv0 = np.zeros((meta.n_int, meta.spec_hw*2+1, meta.subnx))
    apmedflux = None
    read_profiles = None
    if hasattr(data, 'medflux'):
        apmedflux = np.zeros_like(apdata)
        if getattr(meta, 'fittype', None) == 'meddata':
            read_profiles = _read_median_profiles(
                data, meta, log, profile_cache=profile_cache)

    for f in range(int(meta.n_int/meta.nreads)):
        # Get index of reference frame
        # (0 = forward scan, 1 = reverse scan)
        p = int(data.scandir.values[f*meta.nreads])
        for r in range(meta.nreads):
            # Figure out the index currently being cut out
            n = f*meta.nreads + r

            # Use the centroid from the relevant reference frame
            guess = meta.guess[p].values[r]

            ap_y1, ap_y2 = _aperture_bounds(
                guess, meta.spec_hw, data.sizes['y'])

            # Cut out this particular read
            apdata[n] = data.flux.values[n, ap_y1:ap_y2]
            aperr[n] = data.err.values[n, ap_y1:ap_y2]
            apmask[n] = data.mask.values[n, ap_y1:ap_y2]
            apbg[n] = data.bg.values[n, ap_y1:ap_y2]
            apv0[n] = data.v0.values[n, ap_y1:ap_y2]
            if apmedflux is not None:
                if read_profiles is None:
                    apmedflux[n] = data.medflux.values[ap_y1:ap_y2]
                else:
                    apmedflux[n] = read_profiles[p, r][ap_y1:ap_y2]

    return apdata, aperr, apmask, apbg, apv0, apmedflux


def standard_spectrum(data, meta, apdata, apmask, aperr):
    """Instrument wrapper for computing the standard box spectrum.

    Parameters
    ----------
    data : Xarray Dataset
        The Dataset object.
    meta : eureka.lib.readECF.MetaClass
        The metadata object.
    apdata : ndarray
        The pixel values in the aperture region.
    apmask : ndarray
        The outlier mask in the aperture region. True where pixels should be
        masked.
    aperr : ndarray
        The noise values in the aperture region.

    Returns
    -------
    data : Xarray Dataset
        The updated Dataset object in which the spectrum data will stored.
    """
    return nircam.standard_spectrum(data, meta, apdata, apmask, aperr)


def clean_median_flux(data, meta, log, m):
    """Instrument wrapper for computing a median flux frame that is
    free of bad pixels.

    Parameters
    ----------
    data : Xarray Dataset
        The Dataset object.
    meta : eureka.lib.readECF.MetaClass
        The metadata object.
    log : logedit.Logedit
        The current log.
    m : int
        The file number.

    Returns
    -------
    data : Xarray Dataset
        The updated Dataset object.
    """

    return nircam.clean_median_flux(data, meta, log, m)


def residualBackground(data, meta, m, vmin=None, vmax=None):
    """Plot the median, BG-subtracted frame to study the residual BG region and
    aperture/BG sizes. (Fig 3304)

    Parameters
    ----------
    data : Xarray Dataset
        The Dataset object.
    meta : eureka.lib.readECF.MetaClass
        The metadata object.
    m : int
        The file number.
    vmin : int; optional
        Minimum value of colormap. Default is None.
    vmax : int; optional
        Maximum value of colormap. Default is None.
    """
    plots_s3.residualBackground(data, meta, m, vmin=vmin, vmax=vmax)


def lc_nodriftcorr(spec, meta):
    '''Plot a 2D light curve without drift correction. (Fig 3101+3102)

    Fig 3101 uses a linear wavelength x-axis, while Fig 3102 uses a linear
    detector pixel x-axis.

    Parameters
    ----------
    spec : Xarray Dataset
        The Dataset object.
    meta : eureka.lib.readECF.MetaClass
        The metadata object.
    '''
    scandir = getattr(spec, 'scandir', None)
    maed = meta.maed_s3[0]
    plots_s3.lc_nodriftcorr(meta, spec.wave_1d, spec.optspec,
                            optmask=spec.optmask, scandir=scandir, maed=maed)
