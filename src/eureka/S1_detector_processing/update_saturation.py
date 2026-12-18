import numpy as np
from jwst.datamodels import dqflags


def update_sat(input_model, log, meta):
    '''Expand saturation flags to detector columns before ramp fitting.

    Update ``input_model.groupdq`` in place and preserve existing DQ bits.
    A column saturated in the first group also receives ``DO_NOT_USE`` in
    every group and integration.

    Parameters
    ----------
    input_model : stdatamodels.jwst.datamodels.RampModel
        Group-level data with DQ axes ordered as integration, group, row,
        and column.
    log : eureka.lib.logedit.Logedit
        Open log for reporting the applied settings and saturation warnings.
    meta : eureka.S1_detector_processing.s1_meta.S1MetaClass
        Saturation settings. ``dq_sat_mode`` selects detection across
        integrations (``min`` or ``percentile``) or explicit per-group
        column ranges (``defined``). ``dq_sat_percentile`` sets the percentile
        and ``dq_sat_columns`` gives inclusive starts and exclusive ends
        for ``defined``. ``expand_prev_group`` applies the saturation flag to
        the preceding group as well.

    Returns
    -------
    input_model : stdatamodels.jwst.datamodels.RampModel
        The same model with the updated group DQ array.
    '''
    log.writelog('Applying a more severe saturation flagging.')

    groupdq = input_model.groupdq
    sat_flag = dqflags.group['SATURATED']
    do_not_use_flag = dqflags.group['DO_NOT_USE']

    # Combine saturation flags across integrations independently of other bits.
    if meta.dq_sat_mode == "percentile":
        log.writelog('  Creating a saturation map based on the ' +
                     'percentile set in the ecf file.')
        saturated = np.percentile(groupdq & sat_flag, meta.dq_sat_percentile,
                                  axis=0) == sat_flag
    elif meta.dq_sat_mode == "min":
        log.writelog('  Creating a saturation map based on the ' +
                     'minimum saturated group for each pixel.')
        saturated = np.any(groupdq & sat_flag, axis=0)

    # Expand saturated pixels to full columns
    log.writelog('  Expand flags along columns.')
    ngroups, _, ncols = groupdq.shape[1:]
    if meta.dq_sat_mode == "defined":
        log.writelog('  Creating a saturation map based on the ' +
                     'user defined columns.')
        saturated_columns = np.zeros((ngroups, ncols), dtype=bool)
        for group in range(ngroups):
            c1, c2 = meta.dq_sat_columns[group]
            saturated_columns[group, c1:c2] = True
    else:
        saturated_columns = np.any(saturated, axis=1)

    # Expand saturation flags to one group before
    if meta.expand_prev_group:
        log.writelog('  Expand flags to previous group.')
        saturated_columns[:-1] |= saturated_columns[1:]

    # If flags in first group, raise warning that columns will not be used
    if saturated_columns[0].any():
        log.writelog('  WARNING:')
        log.writelog('    Saturation found in the first group.')
        log.writelog('    Marking saturated columns as DO_NOT_USE')

    # If flags in the second group, raise a warning
    if ngroups > 1 and saturated_columns[1].any():
        log.writelog('  WARNING:')
        log.writelog('    Saturation flags found in the 2nd group ')
        log.writelog('    This means some columns only have nGroup=1... ')
        log.writelog('    Use caution for this part of the detector.')

    # A first-group-saturated column is unusable across the whole ramp.
    saturation_bits = saturated_columns.astype(groupdq.dtype) * sat_flag
    groupdq |= saturation_bits[None, :, None, :]
    groupdq[..., saturated_columns[0]] |= do_not_use_flag

    return input_model
