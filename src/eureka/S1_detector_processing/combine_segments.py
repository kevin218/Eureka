import os
import re
import warnings
from collections import defaultdict

import numpy as np
from astropy.time import Time
from stdatamodels.jwst import datamodels
from stdatamodels.jwst.datamodels import read_metadata

from ..version import version

__all__ = ['group_segments', 'ramp_model_type', 'combine_segments',
           'save_combined_segments']

# Metadata that legitimately differs between the segments of one exposure
_SEGMENT_SPECIFIC_KEYS = {
    'meta.date',
    'meta.filename',
    'meta.exposure.segment_number',
    'meta.exposure.integration_start',
    'meta.exposure.integration_end',
}
# Differences in these metadata sections mean the files are not segments of
# the same exposure (or cannot be safely concatenated)
_MUST_MATCH_PREFIXES = (
    'meta.instrument.',
    'meta.subarray.',
    'meta.observation.',
    'meta.exposure.',
)
# Identify segments that belong to the same exposure and detector
_EXPOSURE_ID_KEYS = (
    'meta.observation.program_number',
    'meta.observation.observation_number',
    'meta.observation.visit_number',
    'meta.observation.visit_group',
    'meta.observation.sequence_id',
    'meta.observation.activity_id',
    'meta.observation.exposure_number',
    'meta.instrument.name',
    'meta.instrument.detector',
)
# Arrays with one entry per integration (or stripe read) along axis 0
_INTEGRATION_ARRAYS = ('data', 'groupdq', 'zeroframe', 'refout')
# Tables with rows identified by an integration_number column
_INTEGRATION_TABLES = ('int_times', 'int_times_stripe', 'group')
_SEGMENT_TAG = re.compile(r'-seg\d+')


def _writelog(log, message, mute=False):
    """Write a message to an Eureka! log if one is provided.

    Parameters
    ----------
    log : logedit.Logedit or None
        The open log in which notes can be added. If None, nothing is
        written.
    message : str
        The message to write.
    mute : bool; optional
        If True, only write the message to the log file and not to the
        terminal. Defaults to False.
    """
    if log is not None:
        log.writelog(message, mute=mute)


def _values_differ(first, other):
    """Compare two metadata values, allowing for float round-off.

    Parameters
    ----------
    first : object
        The metadata value from the first segment.
    other : object
        The metadata value from another segment.

    Returns
    -------
    bool
        True if the values differ. Floating point values are considered equal
        if they agree to a relative precision of 1e-12.
    """
    if isinstance(first, (float, np.floating)) and \
            isinstance(other, (float, np.floating)):
        return not np.isclose(first, other, rtol=1e-12, atol=0,
                              equal_nan=True)
    return first != other


def _exposure_id(metadata):
    """Build a hashable identifier for the exposure a segment belongs to.

    Parameters
    ----------
    metadata : dict
        The flattened metadata of a segment (e.g., from read_metadata).

    Returns
    -------
    tuple of str
        The program, observation, visit, visit group, sequence, activity,
        exposure number, instrument, and detector of the segment.
    """
    return tuple(str(metadata.get(key)) for key in _EXPOSURE_ID_KEYS)


def group_segments(filenames):
    """Group segment filenames by the exposure and detector they belong to.

    Grouping uses the exposure metadata (program, observation, visit,
    exposure number, detector, ...) rather than the filenames, so renamed
    files are still grouped correctly. Each group is sorted by segment number.

    Parameters
    ----------
    filenames : list of str
        The _uncal.fits files to group.

    Returns
    -------
    list of list of str
        The filenames for each exposure, in the order in which each exposure
        first appears in ``filenames``.
    """
    groups = defaultdict(list)
    for filename in filenames:
        metadata = read_metadata(filename, flatten=True)
        segment_number = metadata.get('meta.exposure.segment_number')
        if segment_number is None:
            segment_number = 1
        groups[_exposure_id(metadata)].append((segment_number, filename))

    return [[filename for _, filename in sorted(group)]
            for group in groups.values()]


def ramp_model_type(filename):
    """Get the ramp datamodel class that the jwst pipeline would use.

    Mirrors ``jwst.stpipe.JwstStep._ramp_type`` for science exposures.

    Parameters
    ----------
    filename : str
        The _uncal.fits filename.

    Returns
    -------
    type
        ``SuperstripeRampModel`` for superstripe readouts, otherwise
        ``RampModel``.
    """
    metadata = read_metadata(filename, flatten=True)
    nstripe = metadata.get('meta.subarray.num_superstripe')
    if nstripe is not None and nstripe > 0:
        return datamodels.SuperstripeRampModel
    return datamodels.RampModel


def _combined_filename(filename, first_segment, last_segment, segment_total):
    """Build the filename for a combined exposure.

    A full exposure uses the original name without the ``-seg###`` tag
    (e.g., ``jw01366004001_04101_00001_nrs1_uncal.fits``); a contiguous
    subset records the included segments (e.g., ``-seg002to004``).

    Parameters
    ----------
    filename : str
        The filename of the first segment being combined.
    first_segment : int
        The first segment number being combined.
    last_segment : int
        The last segment number being combined.
    segment_total : int
        The total number of segments in the exposure.

    Returns
    -------
    str
        The basename for the combined exposure.
    """
    basename = os.path.basename(filename)
    if first_segment == 1 and last_segment == segment_total:
        tag = ''
    else:
        tag = f'-seg{first_segment:03d}to{last_segment:03d}'
    if _SEGMENT_TAG.search(basename):
        return _SEGMENT_TAG.sub(tag, basename, count=1)
    root, ext = os.path.splitext(basename)
    return f'{root}{tag}{ext}'


def _validate_segments(filenames, metadatas, log=None):
    """Check that a set of segments can be combined into one exposure.

    Parameters
    ----------
    filenames : list of str
        The segment filenames, sorted by segment number.
    metadatas : list of dict
        The flattened metadata for each segment.
    log : logedit.Logedit; optional
        The open log in which notes can be added.

    Returns
    -------
    dict
        A summary of the combined exposure with keys ``first_segment``,
        ``last_segment``, ``segment_total``, ``integration_start``,
        ``integration_end``, ``nints``, ``num_superstripe``, and
        ``complete``.

    Raises
    ------
    ValueError
        If the files are not compatible segments of a single exposure.
    """
    first = metadatas[0]

    # Compare all metadata to the first segment
    mismatched = defaultdict(list)
    for filename, metadata in zip(filenames[1:], metadatas[1:]):
        keys = {key for key in set(first) | set(metadata)
                if key.startswith(('meta.', 'extra_fits.'))}
        for key in sorted(keys - _SEGMENT_SPECIFIC_KEYS):
            if _values_differ(first.get(key), metadata.get(key)):
                mismatched[key].append(os.path.basename(filename))
    critical = [key for key in mismatched
                if key.startswith(_MUST_MATCH_PREFIXES)]
    if critical:
        details = '\n'.join(f'  {key}: {first.get(key)!r} in '
                            f'{os.path.basename(filenames[0])} differs from '
                            f'{mismatched[key]}' for key in critical)
        raise ValueError('Cannot combine these files because they are not '
                         'compatible segments of a single exposure:\n'
                         + details)
    if mismatched:
        message = ('Some metadata differs between the segments being '
                   'combined; the values from '
                   f'{os.path.basename(filenames[0])} will be used for: '
                   + ', '.join(sorted(mismatched)))
        warnings.warn(message)
        _writelog(log, '  WARNING: ' + message)

    # Check that the segments are contiguous
    segment_numbers = [metadata.get('meta.exposure.segment_number')
                       for metadata in metadatas]
    starts = [metadata.get('meta.exposure.integration_start')
              for metadata in metadatas]
    ends = [metadata.get('meta.exposure.integration_end')
            for metadata in metadatas]
    if None in segment_numbers or None in starts or None in ends:
        raise ValueError('Each segment must define EXSEGNUM, INTSTART, and '
                         'INTEND to be combined.')
    if np.any(np.diff(segment_numbers) != 1):
        raise ValueError('Only consecutive segments can be combined, but '
                         f'found segment numbers {segment_numbers}.')
    for i in range(1, len(filenames)):
        if starts[i] != ends[i-1] + 1:
            raise ValueError(
                f'{os.path.basename(filenames[i])} starts at integration '
                f'{starts[i]}, but the previous segment ends at integration '
                f'{ends[i-1]}. Segments must be contiguous to be combined.')

    segment_total = first.get('meta.exposure.segment_total')
    if segment_total is None:
        segment_total = segment_numbers[-1]
    nints = first.get('meta.exposure.nints')
    complete = (segment_numbers[0] == 1 and
                segment_numbers[-1] == segment_total and
                starts[0] == 1 and (nints is None or ends[-1] == nints))
    if not complete:
        message = (f'Combining segments {segment_numbers[0]} to '
                   f'{segment_numbers[-1]} of {segment_total}, which is only '
                   'part of the exposure (integrations '
                   f'{starts[0]} to {ends[-1]} of {nints}).')
        warnings.warn(message)
        _writelog(log, '  WARNING: ' + message)

    # Superstripe data count integrations in stripe reads. The jwst pipeline
    # assigns stripes by their position in the file, so the combined data
    # must start and end on a complete set of stripes.
    nstripe = first.get('meta.subarray.num_superstripe')
    nstripe = 0 if nstripe is None else nstripe
    if nstripe > 0:
        if (starts[0] - 1) % nstripe != 0 or ends[-1] % nstripe != 0:
            raise ValueError(
                f'The combined integrations {starts[0]} to {ends[-1]} do not '
                f'cover complete sets of {nstripe} superstripes.')
        split = [os.path.basename(filename)
                 for filename, start in zip(filenames[1:], starts[1:])
                 if (start - 1) % nstripe != 0]
        if split:
            _writelog(log, '  Note: segment boundaries split a set of '
                      f'{nstripe} superstripes in {split}; combining the '
                      'segments restores complete sets.', mute=True)

    return dict(first_segment=segment_numbers[0],
                last_segment=segment_numbers[-1],
                segment_total=segment_total,
                integration_start=starts[0], integration_end=ends[-1],
                nints=nints, num_superstripe=nstripe, complete=complete)


def _check_table(name, table, start, end, log=None):
    """Check that a concatenated table matches the combined integrations.

    INT_TIMES must have exactly one row per integration from ``start`` to
    ``end``. The GROUP table is not guaranteed to have a row for every
    group, so it only needs ordered integration numbers within that range.
    INT_TIMES_STRIPE only needs ordered integration numbers. A warning is
    issued if a table does not satisfy these conditions.

    Parameters
    ----------
    name : str
        The name of the table (e.g., ``'int_times'`` or ``'group'``).
    table : numpy.ndarray or None
        The concatenated structured array.
    start : int
        The first combined integration number (1-indexed).
    end : int
        The last combined integration number (1-indexed, inclusive).
    log : logedit.Logedit; optional
        The open log in which notes can be added.
    """
    if table is None or len(table) == 0 or \
            'integration_number' not in table.dtype.names:
        return
    numbers = np.asarray(table['integration_number'])
    if name == 'group':
        # The GROUP table is not guaranteed to have a row for every group
        valid = (np.all(np.diff(numbers) >= 0) and numbers.min() >= start and
                 numbers.max() <= end)
    elif name == 'int_times_stripe':
        valid = np.all(np.diff(numbers) >= 0)
    else:
        valid = np.array_equal(numbers, np.arange(start, end + 1))
    if not valid:
        message = (f'The combined {name.upper()} table integration numbers '
                   f'are not consistent with integrations {start} to {end}.')
        warnings.warn(message)
        _writelog(log, '  WARNING: ' + message)


def combine_segments(filenames, model_type=datamodels.Level1bModel,
                     log=None):
    """Combine the segments of one exposure into a single datamodel.

    Arrays with one entry per integration (SCI, GROUPDQ, ZEROFRAME, REFOUT)
    are concatenated along the integration axis and the INT_TIMES and GROUP
    tables are appended in order. Metadata are taken from the first segment
    (after verifying that all exposure-level metadata agree between
    segments), with INTSTART, INTEND, EXSEGNUM, EXSEGTOT, FILENAME, and DATE
    updated to describe the combined exposure. A history entry records the
    input files. To limit memory usage, the combined arrays are preallocated
    and filled one segment at a time.

    For superstripe readouts (e.g., NIRISS SOSS ``SUB*STRIPE_SOSS``), the
    archive counts integrations in units of stripe reads
    (``NINTS = n_science_integrations * SSTR_NST``). The combined exposure
    keeps that convention so that the jwst pipeline can collate the stripes
    as usual, and must therefore contain complete sets of stripes.

    Parameters
    ----------
    filenames : list of str
        The segment filenames for a single exposure and detector.
    model_type : type; optional
        The datamodel class used to read each segment and hold the result.
        Use ``datamodels.Level1bModel`` (default) to preserve the raw uint16
        _uncal format (e.g., for saving), or the output of
        ``ramp_model_type`` to get a model that can be passed directly to the
        jwst Detector1Pipeline.
    log : logedit.Logedit; optional
        The open log in which notes can be added.

    Returns
    -------
    stdatamodels.jwst.datamodels.JwstDataModel
        The combined exposure. The caller is responsible for closing it.

    Raises
    ------
    ValueError
        If the files are not compatible, contiguous segments of a single
        exposure.
    """
    filenames = list(filenames)
    if len(filenames) == 0:
        raise ValueError('No files were provided to combine.')
    metadatas = [read_metadata(filename, flatten=True)
                 for filename in filenames]
    order = np.argsort([metadata.get('meta.exposure.segment_number') or 0
                        for metadata in metadatas], kind='stable')
    filenames = [filenames[i] for i in order]
    metadatas = [metadatas[i] for i in order]
    if len({_exposure_id(metadata) for metadata in metadatas}) > 1:
        raise ValueError('The files provided belong to more than one exposure '
                         'or detector; use group_segments to group them '
                         'first.')

    summary = _validate_segments(filenames, metadatas, log)
    start = summary['integration_start']
    end = summary['integration_end']
    n_combined = end - start + 1

    _writelog(log, f'  Combining {len(filenames)} segments into '
              f'integrations {start} to {end}', mute=True)

    combined = model_type(filenames[0])
    try:
        # Preallocate the combined arrays using the first segment's layout
        arrays = {}
        for name in _INTEGRATION_ARRAYS:
            if name not in combined.instance:
                continue
            array = getattr(combined, name)
            arrays[name] = np.empty((n_combined, *array.shape[1:]),
                                    dtype=array.dtype)
        nbytes = sum(array.nbytes for array in arrays.values())
        _writelog(log, f'  Combined exposure size in memory: '
                  f'{nbytes/1024**3:.2f} GB', mute=True)

        tables = defaultdict(list)
        offset = 0
        for i, filename in enumerate(filenames):
            segment = combined if i == 0 else model_type(filename)
            try:
                n_segment = (metadatas[i]['meta.exposure.integration_end'] -
                             metadatas[i]['meta.exposure.integration_start']
                             + 1)
                for name, array in arrays.items():
                    if name not in segment.instance:
                        raise ValueError(f'{os.path.basename(filename)} has '
                                         f'no {name} array, but the first '
                                         'segment does.')
                    values = getattr(segment, name)
                    if values.shape != (n_segment, *array.shape[1:]):
                        raise ValueError(
                            f'{os.path.basename(filename)} {name} array has '
                            f'shape {values.shape}, but INTSTART/INTEND '
                            f'imply {(n_segment, *array.shape[1:])}.')
                    array[offset:offset+n_segment] = values
                for name in _INTEGRATION_TABLES:
                    if name in segment.instance:
                        tables[name].append(np.asarray(getattr(segment,
                                                               name)))
                offset += n_segment
            finally:
                if i != 0:
                    segment.close()

        for name, array in arrays.items():
            setattr(combined, name, array)
        for name, parts in tables.items():
            table = np.concatenate(parts)
            _check_table(name, table, start, end, log)
            setattr(combined, name, table)

        # Update the metadata to describe the combined exposure
        exposure = combined.meta.exposure
        exposure.integration_start = start
        exposure.integration_end = end
        if summary['complete']:
            exposure.segment_number = 1
            exposure.segment_total = 1
        combined.meta.filename = _combined_filename(
            filenames[0], summary['first_segment'], summary['last_segment'],
            summary['segment_total'])
        combined.meta.date = Time.now().isot
        combined.add_history_entry(
            f'Eureka! v{version} combined segments '
            f'{summary["first_segment"]} to {summary["last_segment"]} of '
            f'{summary["segment_total"]}: '
            + ', '.join(os.path.basename(filename)
                        for filename in filenames))
    except Exception:
        combined.close()
        raise

    return combined


def save_combined_segments(filenames, outputdir, log=None):
    """Combine the segments of each exposure and save them as _uncal files.

    This can be used on its own to prepare combined _uncal.fits files for
    any JWST reduction software.

    Parameters
    ----------
    filenames : list of str
        Segment filenames, possibly from several exposures and/or detectors.
    outputdir : str
        The directory in which to save the combined files.
    log : logedit.Logedit; optional
        The open log in which notes can be added.

    Returns
    -------
    list of str
        The paths to the saved files (one per exposure and detector).
        Exposures with only one file are not copied; their original path is
        returned instead.
    """
    os.makedirs(outputdir, exist_ok=True)
    output_files = []
    for group in group_segments(filenames):
        if len(group) == 1:
            output_files.append(group[0])
            continue
        with combine_segments(group, datamodels.Level1bModel,
                              log=log) as combined:
            output = os.path.join(outputdir, combined.meta.filename)
            combined.save(output)
        _writelog(log, f'  Saved combined exposure to {output}')
        output_files.append(output)
    return output_files
