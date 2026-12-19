.. _ecf:

Eureka! Control Files (.ecf)
============================

To run the different Stages of ``Eureka!``, the pipeline requires control files (.ecf) where Stage-specific parameters are defined (e.g. aperture size, path of the data, etc.).

In the following, we look at the contents of the ecf for Stages 1, 2, 3, 4, 5, and 6.


Stage 1
-------

.. include:: ../media/S1_template.ecf
   :literal:

suffix
''''''
Data file suffix (e.g. uncal).


pmap
''''
Optional. If you want to use a specific CRDS context pmap (e.g. to reproduce someone else's work), you can specify the pmap number here. For example, to use ``jwst_1089.pmap``, set this ``pmap`` parameter to ``1089``.


ramp_fit_algorithm
''''''''''''''''''
Algorithm to use to fit a ramp to the frame-level images of uncalibrated files.
The current options offerered by the JWST pipeline are ``'OLS_C'`` (Ordinary Least-Squares, which can also be specified as ``'default'``),
``'OLS'`` (which is the same as ``'OLS_C'`` but only uses python),
and ``'LIKELY'`` (which uses a maximum likelihood estimator). The default is ``'OLS_C'``.

ramp_fit_firstgroup
'''''''''''''''''''
A zero-indexed integer that specifies the first group to use for all pixels when fitting the slopes of the ramps. If set to ``None`` or ``0``, the first group will be used (unless marked as DO_NOT_USE by another step). By default is set to ``None``.

ramp_fit_lastgroup
''''''''''''''''''
A zero-indexed integer that specifies the last group to use for all pixels when fitting the slopes of the ramps. If set to ``None`` or the number of groups minus 1, the last group will be used (unless marked as DO_NOT_USE by another step). By default is set to ``None``.

ramp_fit_suppress_one_group
'''''''''''''''''''''''''''
A boolean that specifies whether the slope should be set to zero or estimated for pixels with either a single group or the single frame zero value. By default is set to ``True`` which sets the slopes of such pixels to zero.


maximum_cores
'''''''''''''
Fraction of processor cores to use when computing the jump step and the ramp fits. Options are ``''none'``, ``'quarter'``, ``'half'``, or ``'all'``.

jump_rejection_threshold
''''''''''''''''''''''''
A floating-point value that sets the sigma threshold for jump detection. The default is 4.0, but it is often best to increase this number for time-series observations to avoid excessively high false-positives. The optimal value will vary between different datasets and different instruments, but from experience we have found that values around 6.0--8.0 are often reasonable.

minimum_sigclip_groups
''''''''''''''''''''''
The minimum number of groups to switch the jump detection to use sigma clipping. The default is 100.

The following optional jump-step settings default to ``None``, which leaves the installed JWST pipeline's coded default unchanged. Stage 1 does not apply CRDS parameter reference files; it still uses CRDS calibration reference files. See the `JWST jump-step arguments <https://jwst-pipeline.readthedocs.io/en/latest/jwst/jump/arguments.html>`__ for further details.

expand_large_events
'''''''''''''''''''
Boolean. Enable expanded flagging of large cosmic-ray events (snowballs) in near-infrared detectors. This requires the jump step to run.

expand_factor
'''''''''''''
Floating-point factor used to expand the flagged area around a snowball.

min_jump_to_flag_neighbors
''''''''''''''''''''''''''
Minimum jump significance, in sigma, for flagging neighboring pixels. This also affects ordinary jump detection, not just snowballs.

sat_required_snowball
'''''''''''''''''''''
Boolean. Require a saturated core when identifying a snowball, except near the detector edge as controlled by ``edge_size``.

edge_size
'''''''''
Distance in pixels from the detector edge within which a saturated core is not required for snowball detection.

skip_*
''''''
If True, skip the named step.

.. note::
   Note that some instruments and observing modes might skip a step either way! See the `calwebb_detector1 docs <https://jwst-pipeline.readthedocs.io/en/latest/jwst/pipeline/calwebb_detector1.html>`__ for the list of steps run for each instrument/mode by the STScI's JWST pipeline.

For MIRI data, ``skip_rscd`` also controls the first-group flagging that was
previously performed by the now-deprecated ``firstframe`` step. Legacy ECFs
that run ``firstframe`` but skip the old RSCD step are mapped to one-group
flagging in every integration.

rscd_group_skip1
''''''''''''''''
For MIRI data, the number of initial groups that the RSCD step should flag in
the first integration. The default is ``None``, which uses the effective
``rscd_group_skip`` value, including when that value comes from CRDS. Set this
to a nonnegative integer, including ``0``, to override the shared count for
the first integration.

rscd_group_skip
'''''''''''''''
For MIRI data, the number of initial groups that the RSCD step should flag in
the second and subsequent integrations. The default is ``None``, which uses
the ``group_skip`` value from the CRDS RSCD reference file. Set this to a
nonnegative integer to override the reference-file value.

These values are passed through the JWST pipeline's dynamic RSCD handling, so
the number of flagged groups can still be reduced for short ramps or pixels
that saturate quickly. Setting both parameters to 1 reproduces the group count
used by the deprecated ``firstframe`` step. These parameters are only used
when ``skip_rscd`` is ``False``.

emicorr_algorithm
'''''''''''''''''
A string that specifies the ``jwst`` EMI-correction algorithm to use if ``skip_emicorr`` is set to ``False``. The options are ``'joint'`` (default), which should work well for all observations (even with few groups per integration),
and ``'sequential'``, which is the legacy algorithm and works poorly on observations with few groups per integration.

custom_linearity
''''''''''''''''
Boolean. If True, allows user to supply a custom linearity correction file and overwrite the default file.

linearity_file
''''''''''''''
The fully qualified path to the custom linearity correction file to use if custom_linearity is True. The linearity file should be a FITS file that is formatted like the ``linearity`` `reference file <https://jwst-pipeline.readthedocs.io/en/latest/jwst/linearity/reference_files.html#linearity-reference-file>`__ from `CRDS <https://jwst-crds.stsci.edu/>`__, with any desired changes made to the values of the file.

custom_mask
'''''''''''
Boolean. If True, allows user to supply a custom bad pixel mask file and overwrite the default file.

mask_file
'''''''''
The fully qualified path to the custom bad pixel mask file to use if custom_mask is True. The mask file should be a FITS file that is formatted like the ``mask`` `reference file <https://jwst-pipeline.readthedocs.io/en/latest/jwst/dq_init/reference_files.html#mask-reference-file>`__ from `CRDS <https://jwst-crds.stsci.edu/>`__ with any additional bad pixels marked by changing the pixel value to the "DO_NOT_USE" value (see `the data quality flags documentation <https://jwst-pipeline.readthedocs.io/en/latest/jwst/references_general/references_general.html#data-quality-flags>`__ for more details on data quality flags)

bias_correction
'''''''''''''''
Method applied to correct the superbias using a scale factor (SF) when no bias pixels are available (i.e., with NIRSpec).  Here, SF = (median of group)/(median of superbias), using a background region that is ``expand_mask`` pixels from the measured trace.  The default option ``None`` applies no correction; ``group_level`` computes SF for every integration in ``bias_group``; ``smooth`` applies a smoothing filter of length ``bias_smooth_length`` to the ``group_level`` SF values; and ``mean`` uses the mean SF over all integrations.  For NIRSpec, we currently recommend using ``smooth`` with a ``bias_smooth_length`` that is ~15 minutes.

Note that this routine requires masking the trace; therefore, ``masktrace`` must be set to True.

bias_group
''''''''''
Integer or string.  Specifies which group number should be used when applying the bias correction.  For NIRSpec, we currently recommend using the first group (``bias_group`` = 1).  There is no group 0.  Users can also specify ``each``, which computes a unique bias correction for each group.

bias_smooth_length
''''''''''''''''''
Integer. When ``bias_correction = smooth``, this value is used as the window length during smoothing across integrations.

custom_bias
'''''''''''
Boolean, allows user to supply a custom superbias file and overwrite the default file.

mask_groups
'''''''''''
List of zero-based group indices to mark as ``DO_NOT_USE`` before ramp fitting. For example, ``[0, 1]`` masks the first and second groups. Default is ``False`` (no groups are manually masked).

superbias_file
''''''''''''''
The fully qualified path to the custom superbias file to use if custom_bias is True.

update_sat_flags
''''''''''''''''
Boolean, allows user to have more control over saturation flags. Must be True to use the settings expand_prev_group, dq_sat_mode, and dq_sat_percentile or dq_sat_columns.

expand_prev_group
'''''''''''''''''
Boolean, if a given group is saturated, this option will mark the previous group as saturated as well.

dq_sat_mode
'''''''''''
Method to use for updating the saturation flags. Options are percentile (a pixel must be saturated in this percent of integrations to be marked as saturated), min, and defined (user can define which columns are saturated in a given group)

dq_sat_percentile
'''''''''''''''''
If dq_sat_mode = percentile, percentile threshold to use

dq_sat_columns
''''''''''''''
If dq_sat_mode = defined, list of columns. Should have length Ngroups, each element containing a list of the start and end column to mark as saturated

remove_390hz
''''''''''''
Boolean, an experimental step which removes the 390 Hz periodic noise in MIRI/LRS SLITLESSPRISM group-level data. This step can be quite time consuming, and early testing suggests that it has little impact on the final spectra when also doing row-by-row background subtraction per group in Stage 1 or per integration in Stage 3.

grouplevel_bg
'''''''''''''
Boolean, runs background subtraction at the group level (GLBS) prior to ramp fitting. NOTE: NIRISS users should always set this to `False`, as group-level background subtraction is not supported for NIRISS. Standard background subtraction is performed in Stage 3.

ncpu
''''
Number of cpus to use for GLBS

bg_y1
'''''
The pixel number for the end of the bottom background region. The background region goes from the bottom of the subarray to this pixel.

bg_y2
'''''
The pixel number for the start of the top background region. The background region goes from this pixel to the top of the subarray.

bg_deg
''''''
See Stage 3 inputs

bg_method
'''''''''
See Stage 3 inputs

p3thresh
''''''''
See Stage 3 inputs

verbose
'''''''
See Stage 3 inputs

isplots_S1
''''''''''
Sets how many plots should be saved when running Stage 1. A full description of these outputs is available here: :ref:`Stage 3 Output <s3-out>`

nplots
''''''
See Stage 3 inputs

hide_plots
''''''''''
See Stage 3 inputs

bg_row_by_row
'''''''''''''
Set True to perform row-by-row background subtraction (only useful for NIRCam).

bg_x1
'''''
The pixel number for the left edge of the region excluded from row-by-row background subtraction (i.e., the first column that is *not* used as background). Columns to the left of this pixel are used as background. Pixel numbers are for the full, untrimmed detector frame (not relative to ``xwindow``).

bg_x2
'''''
The pixel number for the right edge of the region excluded from row-by-row background subtraction (i.e., the last column that is *not* used as background). Columns to the right of this pixel are used as background. All columns between ``bg_x1`` and ``bg_x2`` are excluded from the background fit, so these should enclose the spectrum. Pixel numbers are for the full, untrimmed detector frame (not relative to ``xwindow``).

masktrace
'''''''''
Boolean, creates a mask centered on the trace prior to GLBS for curved traces. ``bg_y1`` and ``bg_y2`` will be ignored if ``masktrace`` is ``True`` since the trace will already be masked.

window_len
''''''''''
Smoothing length for the trace location

expand_mask
'''''''''''
Aperture (in pixels) around the trace to mask

ignore_low
''''''''''
Columns below this index will not be used to create the mask

ignore_hi
'''''''''
Columns above this index will not be used to create the mask

refpix_corr
'''''''''''
Boolean, runs a custom ROEBA (Row-by-row, Odd-Even By Amplifier) routine for PRISM observations which do not have reference pixels within the subarray.

npix_top
''''''''
Number of rows to use for ROEBA routine along the top of the subarray

npix_bot
''''''''
Number of rows to use for ROEBA routine along the bottom of the subarray


topdir + inputdir
'''''''''''''''''
The path to the directory containing the Stage 0 JWST data (uncal.fits). Directories containing spaces should be enclosed in quotation marks.

topdir + outputdir
''''''''''''''''''
The path to the directory in which to output the Stage 1 JWST data and plots. Directories containing spaces should be enclosed in quotation marks.

testing_S1
''''''''''
If True, only a single file will be used, outputs won't be saved, and plots won't be made. Useful for making sure most of the code can run.

combine_segments
''''''''''''''''
Optional, defaults to ``False``. Long JWST exposures are split by the archive
into several segment files (e.g., ``*-seg001_nrs1_uncal.fits``,
``*-seg002_nrs1_uncal.fits``, ...). If ``True``, the segments of each exposure
(and detector) in the ``inputdir`` are combined into a single exposure before
Stage 1 processing, so the whole exposure is processed at once. This ensures
that detector-level steps behave consistently for every segment; for example,
the ``jump`` step changes its algorithm depending on the number of integrations
available (see ``minimum_sigclip_groups``), which can otherwise lead to flux
offsets in shorter segments.

Segments are grouped using their exposure metadata, must be consecutive, and
must have matching instrument, subarray, observation, and exposure settings. A
contiguous subset of an exposure's segments can be combined (a warning is
printed), as can superstripe/multistripe data (e.g., NIRISS SOSS
``SUB*STRIPE_SOSS`` subarrays) as long as the combined data contain complete
sets of stripes. The combined exposure has the metadata of an unsegmented
exposure (``INTSTART``, ``INTEND``, ``EXSEGNUM``, ``EXSEGTOT``, and
``FILENAME`` are updated) and the output files are named without the
``-seg###`` tag (e.g., ``jw01366004001_04101_00001_nrs1_rateints.fits``).

Note that this requires holding an entire exposure's group-level data in
memory at once (as float32), which can be many GB for long exposures.
Combining is skipped if ``testing_S1`` or ``firstSegOnly_S1`` is ``True``.

The same functionality is available outside of Stage 1 using
:func:`combine_segments.save_combined_segments<eureka.S1_detector_processing.combine_segments.save_combined_segments>`,
which writes combined ``_uncal.fits`` files that can be used with any JWST
reduction software.

save_combined_uncal
'''''''''''''''''''
Optional, defaults to ``False``. Only used if ``combine_segments`` is
``True``. If ``True``, the combined ``_uncal.fits`` file for each exposure is
also saved in the Stage 1 output directory (and then processed from disk). If
``False``, the combined exposure is only kept in memory.



default_ramp_fit_weighting
''''''''''''''''''''''''''
Define the method by which individual frame pixels will be weighted during the ramp fitting process. The is specifically for the case where ``ramp_fit_algorithm`` is ``'OLS_C'`` / ``default`` or ``'OLS'``. Options are ``default``, ``unweighted``, ``fixed``, ``interpolated``, ``uniform``, or ``custom``.


``default``: Algorithm provided by the ``jwst`` pipeline. Slope estimation using a least-squares algorithm with an "optimal" weighting, see the `ramp_fitting docs <https://jwst-pipeline.readthedocs.io/en/latest/jwst/ramp_fitting/description.html#optimal-weighting-algorithm>`__.

In short this weights each pixel, :math:`i`, within a slope following :math:`w_i = (i - i_{midpoint})^P`, where the exponent :math:`P` is selected depending on the estimated signal-to-noise ratio of each pixel (see link above).

``unweighted``: Algorithm provided by the ``jwst`` pipeline. Slope estimation using a least-squares algorithm with no weighting.


``fixed``: As with default, except the weighting exponent :math:`P` is fixed to a precise value through the ``default_ramp_fit_fixed_exponent`` entry


``interpolated``: As with default, except the SNR to :math:`P` lookup table is converted to a smooth interpolation.


``flat``: As with default, except the weighting equation is no longer used, and all pixels are weighted equally.


``custom``: As with default, except a custom SNR to :math:`P` lookup table can be defined through the ``default_ramp_fit_custom_snr_bounds`` and ``default_ramp_fit_custom_exponents`` (see example .ecf file).



Stages 1/3/4 Optimizer
----------------------
This tool allows users to optimize the parameter values of Stages 1, 3, and 4 by performing a parametric sweep over a specified set of parameter values and evaluating the resulting spectra with a user-defined weighting of the fitness function.  The optimizer starts with an intial run of a stage using the default parameter values, performs a sweep over the specified parameter values, and then completes a final run with the best parameter values from the sweep.

The fitness function is a weighted combination of the 2D MAED and the white light curve MAED.  The optimizer will generate a plot showing how the fitness function improves with each parameter sweep.  In the rare event that the final fitness value is worse than the initial value, users should consider trying smaller step sizes or a different set of parameter values that include the default parameter values.

**Important Warning:** The optimizer is designed as a tool for parameter exploration and fine-tuning, not as a black-box solution. Users must critically investigate all outputs before and after optimization to ensure the final tunings are appropriate and scientifically valid. The fitness metric is inherently imperfect and may lead to undesirable outcomes in complex scenarios, such as observations affected by nearby binary stars or other astrophysical contaminants. Always review the spectra from different parameter values in the sweep to understand their impact, and remember that optimal parameter values can vary significantly between datasets. Thus, re-running the optimizer for each new dataset is recommended.

scaling_MAED_spec
'''''''''''''''''
Scaling factor applied to the pixel-level 2D Median Absolute Element Difference (MAED) value in the fitness function. Higher values prioritize spectral quality.

scaling_MAED_white
''''''''''''''''''
Scaling factor applied to the white light curve MAED value in the fitness function. Higher values prioritize band-integrated quality.

params_to_optimize_s1
'''''''''''''''''''''
List of parameters to optimize in Stage 1. Commenting out this line uses the
instrument-specific default parameters. Single parameter options:
``jump_rejection_threshold``, ``expand_mask``, ``bg_deg``, ``bg_method``,
``p3thresh``, ``window_len``, ``skip_*``, ``rscd_group_skip1``,
``rscd_group_skip``. Double parameter options: any combination of the above,
joined by two underscores (e.g., ``expand_mask__p3thresh``).

For MIRI photometry and spectroscopy, the default list is
``['jump_rejection_threshold', 'skip_lastframe', 'rscd_group_skip',
'skip_rscd']``. The first integration inherits ``rscd_group_skip`` unless
``rscd_group_skip1`` is explicitly set; optimizing ``rscd_group_skip1``
requires including it in the parameter list.

RSCD group counts only affect the fit when ``skip_rscd`` is ``False``.
Count sweeps always use ``skip_rscd=False``. If ``skip_rscd`` is requested,
its sweep runs after all group-count sweeps, using the optimized counts to
compare whether enabling RSCD improves the result. This order also applies
to custom parameter lists. Joint count/skip requests are split into a count
sweep followed by a skip sweep, retaining their requested sweep ranges.
A successful count sweep records ``skip_rscd=False`` in the selected
configuration so later sweeps, the saved ECF, and the final run retain the
evaluated setting unless the later skip sweep chooses to disable it.
Example:

.. code-block:: python

   params_to_optimize_s1 = ['jump_rejection_threshold', 'expand_mask', 'p3thresh']

params_to_optimize_s3
'''''''''''''''''''''
List of parameters to optimize in Stage 3. Set to ``None`` or ``[]`` to skip optimizing Stage 3. Commenting out this line will use all single parameters. Single parameter options: dqmask, bg_deg, bg_thresh, bg_hw, bg_method, p3thresh, spec_hw, median_thresh, window_len, p7thresh. Double parameter options: any combination of the above, joined by two underscores (e.g., bg_hw__p3thresh). Special cases: spec_hw__bg_hw (requires spec_hw < bg_hw). Recommended parameters:

.. code-block:: python

   params_to_optimize_s3 = ['spec_hw__bg_hw', 'dqmask', 'bg_deg', 'bg_thresh', 'bg_method', 'p3thresh', 'median_thresh__window_len', 'p7thresh']

params_to_optimize_s4
'''''''''''''''''''''
List of parameters to optimize in Stage 4. Set to ``None`` or ``[]`` to skip optimizing Stage 4. Single parameter options: maed_sigma, maed_box_width, sigma, box_width. Double parameter options: maed_sigma__maed_box_width, sigma__box_width. Recommended parameters:

.. code-block:: python

    params_to_optimize_s4 = ['maed_sigma__maed_box_width', 'sigma__box_width']

sweep_<parameter_name>
''''''''''''''''''''''
Set of parameter values to optimize. Only specify if overriding the default values in the meta Python files. For single parameters, use any of the following formats:

.. code-block:: python

   sweep_<parameter_name> = range(min, max+1)
   sweep_<parameter_name> = np.arange(min, max+step, step)
   sweep_<parameter_name> = [3, 5, 6, 7]
   sweep_<parameter_name> = [True, False]

sweep_<parameter1>__<parameter2>
''''''''''''''''''''''''''''''''
Set of parameter values to optimize. Only specify if overriding the default values in the meta Python files. For double parameters, use the following format:

.. code-block:: python

   sweep_<parameter1>__<parameter2> = [range(min1, max1+1), range(min2, max2+1)]

isplots_S1opt and isplots_S3opt
'''''''''''''''''''''''''''''''
Sets how many plots should be saved during optimization. Can generate none (0), few (1), some (3), or many (5) figures (Options: 1 - 5).

delete_final
''''''''''''
If True, intermediate directories will be deleted after the optimizer finishes. Outputs from the optimizer's final run remain in the usual output location. Set to ``False`` if you want to retain all trial outputs for
inspection or debugging.

delete_intermediate
'''''''''''''''''''
If True, intermediate directories will be deleted after each optimization step.  Outputs from the optimizer's final run remain in the usual output location. This may be useful for Stage 1 optimization since the outputs can be quite large. For Stage 3 optimization, this can usually be set to ``False``.

verbose
'''''''
If True, more details will be printed about steps in the optimization process.

hide_plots
''''''''''
If True, plots will automatically be closed rather than popping up on the screen.



Stage 2
-------

 A full description of the Stage 2 Outputs is available here: :ref:`Stage 2 Output <s2-out>`

.. include:: ../media/S2_template.ecf
   :literal:

suffix
''''''
Data file suffix (e.g. rateints).

.. note::
	Note that other Instruments might used different suffixes!

pmap
''''
Optional. If you want to use a specific CRDS context pmap (e.g. to reproduce someone else's work), you can specify the pmap number here. For example, to use ``jwst_1089.pmap``, set this ``pmap`` parameter to ``1089``.

slit_y_low & slit_y_high
''''''''''''''''''''''''
Controls the cross-dispersion extraction for NIRSpec. Use None to rely on the default parameters.

tsgrism_extract_height
''''''''''''''''''''''
Controls the cross-dispersion extraction height for NIRCam (default is 64 pixels).

waverange_start & waverange_end
'''''''''''''''''''''''''''''''
Modify the existing file to change the dispersion extraction (DO NOT CHANGE).


skip_*
''''''
If True, skip the named step.

.. note::
   To produce flux-calibrated stellar spectra, it is recommended to set ``skip_flat_field`` and ``skip_photom`` to ``False``.

.. note::
	Note that some instruments and observing modes might skip a step either way! See the `calwebb_spec2 docs <https://jwst-pipeline.readthedocs.io/en/latest/jwst/pipeline/calwebb_spec2.html>`__ for the list of steps run for each instrument/mode by the STScI's JWST pipeline.


testing_S2
''''''''''
If True, outputs won't be saved and plots won't be made. Useful for making sure most of the code can run.


hide_plots
''''''''''
If True, plots will automatically be closed rather than popping up on the screen.


topdir + inputdir
'''''''''''''''''
The path to the directory containing the Stage 1 JWST data. Directories containing spaces should be enclosed in quotation marks.


topdir + outputdir
''''''''''''''''''
The path to the directory in which to output the Stage 2 JWST data and plots. Directories containing spaces should be enclosed in quotation marks.







Stage 3
-------

.. include:: ../media/S3_template.ecf
   :literal:

ncpu
''''
Sets the number of cores being used when ``Eureka!`` is executed.
Currently, the only parallelized part of the code is the **background subtraction** for every individual integration and is being initialized in s3_reduce.py with:

:func:`util.BGsubtraction<eureka.lib.util.BGsubtraction>`

nfiles
''''''
Sets the maximum number of data files to analyze batched together.

max_memory
''''''''''
Sets the maximum memory fraction (0--1) that should be used by the loaded in data files. This will reduce nfiles if needed. Note that more RAM than this may be used during operations like sigma clipping, so you're best off setting max_memory <= 0.5.

indep_batches
'''''''''''''
Do you want to independently treat each batch of files? When False, the median spectrum from the first batch is applied too all batches. Strongly recommended to leave this as False unless you have a clear reason to set it to True. If set to True, you may end up with jump discontinuities between batches.

suffix
''''''
If your data directory (``topdir + inputdir``, see below) contains files with different data formats, you want to consider setting this variable.


E.g.: Simulated NIRCam Data:

Stage 2 - For NIRCam, Stage 2 consists of the flat field correction, WCS/wavelength solution, and photometric calibration (counts/sec -> MJy). Note that this is specifically for NIRCam: the steps in Stage 2 change a bit depending on the instrument. The Stage 2 outputs are roughly equivalent to a "flt" file from HST.

- ``Stage 2 Outputs/*calints.fits`` - Fully calibrated images (MJy) for each individual integration. This is the one you want if you're starting with Stage 2 and want to do your own spectral extraction.

- ``Stage 2 Outputs/*x1dints.fits`` - A FITS binary table containing 1D extracted spectra for each integration in the "calint" files.


As we want to do our own spectral extraction, we set this variable to ``calints``.

.. note::
	Note that other Instruments might used different suffixes!

photometry
''''''''''
Only used for photometry analyses. Set to True if the user wants to analyze a photometric dataset.

calibrated_spectra
''''''''''''''''''
An optional input parameter. If False (default), convert the units of the images to electrons for easy noise estimation. If True (useful for flux-calibrated spectroscopy/photometry), the units of the images will be converted to mJy.

poly_wavelength
'''''''''''''''
If True, use an updated polynomial wavelength solution for NIRCam longwave spectroscopy instead of the linear wavelength solution currently assumed by STScI.

pmap
''''
Optional. If you want to use a specific CRDS context pmap (e.g. to reproduce someone else's work), you can specify the pmap number here. For example, to use ``jwst_1089.pmap``, set this ``pmap`` parameter to ``1089``.

gain
''''
Optional input. If None (default), automatically use reference files or FITS header to compute the gain. If not None *AND* gainfile is None, this specifies the gain in units of e-/ADU or e-/DN. The gain variable can either be a single value that is applied to the entire frame or an array of the same shape as the subarray you're using.

gainfile
''''''''
Optional input. If None (default), automatically use reference files or FITS header to compute the gain. If not None, this should be a fully qualified path to a FITS file with all the same formatting as the GAIN files hosted by the CRDS. This can be used to force the use of a different version of the reference file or the use of a customized reference file.

photfile
''''''''
Optional input. If None (default), automatically use reference files or FITS header to compute between brightness units (e.g. MJy/sr) to ADU or DN if required. If not None, this should be a fully qualified path to a FITS file with all the same formatting as the PHOTOM files hosted by the CRDS. This can be used to force the use of a different version of the reference file or the use of a customized reference file.

hst_cal
'''''''
Only used for HST analyses. The fully qualified path to the folder containing HST calibration files.

horizonsfile
''''''''''''
For HST/WFC3, set ``horizonsfile`` to ``'auto'`` to download an HST ephemeris from JPL Horizons. Eureka! caches the table in the ``horizons`` subdirectory of ``hst_cal``. If ``hst_cal`` is omitted in this mode, it defaults to ``<topdir>/cal``.

For a local vector table, specify its path relative to ``hst_cal`` or an absolute path. To prepare one in the `JPL Horizons web interface <https://ssd.jpl.nasa.gov/horizons/app.html#/>`__, select Vector Table, HST, the Solar System Barycenter (``@ssb``), the ICRF equatorial reference frame, UTC dates, and KM-S units. Choose a date range that covers the entire observation. Stage 3 raises an error if the table ends too early or starts too late. The default ``None`` skips this correction.

leapdir
'''''''
Only used for HST analyses. The folder with respect to hst_cal where leapsecond calibration files will be saved.

flatfile
''''''''
Only used for HST analyses. The path with respect to hst_cal to the flatfield file to use. The WFC3 flats can be downloaded `here (G102) <http://www.stsci.edu/~WFC3/grism-resources/G102/WFC3.IR.G102.flat.2.fits.gz>`_ and `here (G141) <http://www.stsci.edu/~WFC3/grism-resources/G141/WFC3.IR.G141.flat.2.fits.gz>`_; be sure to unzip the files after downloading them.

ywindow & xwindow
'''''''''''''''''
Can be set if one wants to remove edge effects (e.g.: many nans at the edges).

Below an example with the following setting:

.. code-block:: python

    ywindow     [5,64]
    xwindow     [100,1700]

.. image:: ../media/xywindow.png

Everything outside of the box will be discarded and not used in the analysis.

For most datasets, any element of xwindow or ywindow can be set to None to use the full frame in that direction. However, for MIRI photometry, any element of xwindow or ywindow that is set to None will be replaced by a default based on the value of ``subarray_halfwidth`` (described below).

subarray_halfwidth
''''''''''''''''''
Only used if any element of xwindow or ywindow is set to None, and only used for MIRI photometry data. This sets the half-width of the xwindow, ywindow subarray in pixels and is centered on the approximate centroid position. For MIRI photometry, the default is 75 pixels, which is a good value for most datasets since the MIRI full frame images are very large and it is generally helpful and faster to zoom-in on the science target.

orders
''''''
Only used for NIRISS. List of spectral orders to be reduced.

pwcpos_offset
'''''''''''''
Only used for NIRISS. An additional pupil-wheel position adjustment, in degrees, applied to the FITS ``PWCPOS`` header value when calculating the spectral trace. The default is ``0``, which uses the header value without adjustment.

trace_xoffset
'''''''''''''
Only used for NIRISS. An additional shift of the nominal trace along the dispersion direction, in pixels, before the pupil-wheel rotation. Positive values shift the nominal trace toward increasing detector X; negative values shift it toward decreasing detector X. The ECF value is added to the FITS header's ``XOFFSET`` after conversion from arcseconds using the X pixel scale of 0.0653 arcsec/pixel. A missing ``XOFFSET`` is treated as zero. The default ECF value of ``0`` uses the header-derived shift without adjustment.

trace_yoffset
'''''''''''''
Only used for NIRISS. An additional shift in the cross-dispersion direction, in pixels. The ECF value is added to the FITS header's ``YOFFSET`` after conversion from arcseconds using the Y pixel scale of 0.0658 arcsec/pixel. A missing ``YOFFSET`` is treated as zero. The default ECF value of ``0`` uses the header-derived shift without adjustment. The X and Y settings are independent, so either axis can have an additional explicit adjustment.

The legacy name ``trace_offset`` is still accepted when ``trace_yoffset`` is omitted. If both are supplied, ``trace_yoffset`` takes precedence, including an explicit ``0``. Replace ``trace_offset`` with ``trace_yoffset`` in existing ECFs.

Eureka! uses the PASTASOSS implementation in ``jwst`` with a reference file retrieved from CRDS, which already accounts for SUBSTRIP96 if needed. Existing SUBSTRIP96 configurations that specified -12 pixels to compensate for the stand-alone PASTASOSS implementation should remove that setting or retune it as an additional correction to the JWST trace.

Use Fig. 3304 to tune NIRISS trace alignment. If the trace is not centered, adjust ``trace_yoffset`` for a cross-dispersion shift or ``pwcpos_offset`` for a pupil-wheel-position/rotation mismatch. Adjust one parameter at a time. You will rarely need to adjust ``trace_xoffset`` for a dispersion-direction shift unless an offset was intentionally applied in APT.

src_ypos
''''''''
The user should only specify this parameter for NIRISS data. Spectral trace will be shifted to given vertical position.  Must be same size as meta.orders.

src_pos_type
''''''''''''
Determine the source position on the detector. Options: header, gaussian, weighted, max, or hst. The value 'header' uses the value of SRCYPOS in the FITS header.

record_ypos
'''''''''''
Option to record the cross-dispersion trace position and width (if Gaussian fit) for each integration.

dqmask
''''''
Masks odd data quality (DQ) entries which indicate "Do not use" pixels following the jwst package documentation: https://jwst-pipeline.readthedocs.io/en/latest/jwst/references_general/references_general.html#data-quality-flags

manmask
'''''''
Optional list of rectangular regions to mask manually. Each region is specified as ``[col_start, col_end, row_start, row_end]``, with the end coordinates included. To mask multiple regions, provide one four-element list for each region, e.g. ``[[10, 20, 5, 15], [40, 50, 30, 35]]``. Default is ``None``.

minskyfrac
''''''''''
Minimum fraction of the ideal background region that must remain unmasked for aperture-photometry background subtraction. Default is ``0.1``.

expand
''''''
Super-sampling factor along cross-dispersion direction.

centroidtrim
''''''''''''
Only used for HST analyses. The box width to cut around the centroid guess to perform centroiding on the direct images. This should be an integer.

centroidguess
'''''''''''''
Only used for HST analyses. A guess for the location of the star in the direct images in the format [x, y].

flatoffset
''''''''''
Only used for HST analyses. The positional offset to use for flatfielding. This should be formatted as a 2 element list with x and y offsets.

flatsigma
'''''''''
Only used for HST analyses. Used to sigma clip bad values from the flatfield image.

diffthresh
''''''''''
Only used for HST analyses. Sigma theshold for bad pixel identification in the differential non-destructive reads (NDRs).

bg_hw & spec_hw
'''''''''''''''
``bg_hw`` and  ``spec_hw`` set the background and spectrum aperture relative to the source position.

Let's looks at an **example** with the following settings:

.. code-block:: python

    bg_hw    = 23
    spec_hw  = 18

Looking at the fits file science header, we can determine the source position:

.. code-block:: python

    src_xpos = hdulist['SCI',1].header['SRCXPOS']-xwindow[0]
    src_ypos = hdulist['SCI',1].header['SRCYPOS']-ywindow[0]

Let's assume in our example that ``src_ypos = 29``.

(xwindow[0] and ywindow[0] corrects for the trimming of the data frame, as the edges were removed with the xwindow and ywindow parameters)

The plot below shows you which parts will be used for the background calculation (shaded in white; between the lower edge and src_ypos - bg_hw, and src_ypos + bg_hw and the upper edge) and which for the spectrum flux calculation (shaded in red; between src_ypos - spec_hw and src_ypos + spec_hw).

.. image:: ../media/bg_hw.png

If you want to try multiple values sequentially, you can provide a list in the format [Start, Stop, Step]; this will give you sizes ranging from Start to Stop (inclusively) in steps of size Step. For example, [10,14,2] tries [10,12,14], but [10,15,2] still tries [10,12,14]. If spec_hw and bg_hw are both lists, all combinations of the two will be attempted.

ff_outlier
''''''''''
Set False to use only the background region when searching for outliers along the time axis (recommended for deep transits).  Set True to apply the outlier rejection routine to the full frame (works well for shallow transits/eclipses).  Be sure to check the percentage of pixels that were flagged while ``ff_outlier = True``; the value should be << 1% when ``bg_thresh = [5,5]``.

bg_thresh
'''''''''
Double-iteration X-sigma threshold for outlier rejection along time axis.
The flux of every full-frame or background pixel will be considered over time for the current data segment.
e.g: ``bg_thresh = [5,5]``: Two iterations of 5-sigma clipping will be performed in time for every full-frame or background pixel. Outliers will be masked and not considered in the flux calculation.

skip_bg
'''''''
If True, skip background subtraction. Default is ``False``.

use_estsig
''''''''''
If True, use the estimated per-pixel uncertainties during extraction. Default is ``False``.

betahw
''''''
Half-width, in pixels, of the target-centered box used to calculate the noise-pixel parameter for aperture photometry. If ``None``, noise-pixel aperture scaling is skipped and the configured ``photap`` is used. Default is ``None``.

cutoff
''''''
Flux cutoff, in MJy, used when masking pixels during NIRSpec calibrated-spectra processing. Default is ``1e-4`` MJy.

wave_pixel_offset
'''''''''''''''''
Optional pixel offset applied to the polynomial NIRCam wavelength solution. Default is ``None``, which does not apply an offset.

bg_deg
''''''
Sets the degree of the column-by-column background subtraction. If bg_deg is negative, use the median background of entire frame. Set to None for no background subtraction.
Also, best to emphasize that we're performing column-by-column BG subtraction

The function is defined in :func:`S3_data_reduction.optspex.fitbg<eureka.S3_data_reduction.optspex.fitbg>`

Possible values:

- ``bg_deg = None``: No backgound subtraction will be performed.
- ``bg_deg < 0``: The median flux value in the background area will be calculated and subtracted from the entire 2D Frame for this paticular integration.
- ``bg_deg => 0``: A polynomial of degree `bg_deg` will be fitted to every background column (background at a specific wavelength). If the background data has an outlier (or several) which is (are) greater than 5  * (Median Absolute Element Difference), this value will be not considered as part of the background. Step-by-step:

1. Take background pixels of first column
2. Fit a polynomial of degree  ``bg_deg`` to the background pixels.
3. Calculate the residuals (flux(bg_pixels) - polynomial_bg_deg(bg_pixels))
4. Calculate the MAED (Median Absolute Element Difference) of the greatest background outlier.
5. If MAED of the greatest background outlier is greater than 5, remove this background pixel from the background value calculation. Repeat from Step 2. and repeat as long as there is no 5*MAED outlier in the background column.
6. Calculate the flux of the polynomial of degree  ``bg_deg`` (calculated in Step 2) at the spectrum and subtract it.

bg_method
'''''''''
Sets the method for calculating the sigma for use in outlier rejection. Options: 'std', 'median', 'mean'. Defaults to 'std'.

bg_row_by_row
'''''''''''''
Set True to perform row-by-row background subtraction (only useful for NIRCam).

bg_x1
'''''
The pixel number for the left edge of the region excluded from row-by-row background subtraction (i.e., the first column that is *not* used as background). Columns to the left of this pixel are used as background. Pixel numbers are for the full, untrimmed detector frame (not relative to ``xwindow``).

bg_x2
'''''
The pixel number for the right edge of the region excluded from row-by-row background subtraction (i.e., the last column that is *not* used as background). Columns to the right of this pixel are used as background. All columns between ``bg_x1`` and ``bg_x2`` are excluded from the background fit, so these should enclose the spectrum. Pixel numbers are for the full, untrimmed detector frame (not relative to ``xwindow``).

p3thresh
''''''''
Only important if ``bg_deg => 0`` (see above). # sigma threshold for outlier rejection during background subtraction which corresponds to step 3 of optimal spectral extraction, as defined by Horne (1986).

p5thresh
''''''''
Used during Optimal Extraction. # sigma threshold for outlier rejection during step 5 of optimal spectral extraction, as defined by Horne (1986). Default is 10. For more information, see the source code of :func:`optspex.optimize<eureka.S3_data_reduction.optspex.optimize>`.

p7thresh
''''''''
Used during Optimal Extraction. # sigma threshold for outlier rejection during step 7 of optimal spectral extraction, as defined by Horne (1986). Default is 10. For more information, see the source code of :func:`optspex.optimize<eureka.S3_data_reduction.optspex.optimize>`.

fittype
'''''''
Used during Optimal Extraction. fittype defines how to construct the normalized spatial profile for optimal spectral extraction. Options are: 'smooth', 'meddata', 'wavelet', 'wavelet2D', 'gauss', or 'poly'. Using the median frame (meddata) should work well with JWST. Otherwise, using a smoothing function (smooth) is the most robust and versatile option. Default is meddata. For more information, see the source code of :func:`optspex.optimize<eureka.S3_data_reduction.optspex.optimize>`.

For HST/WFC3, ``meddata`` uses a separate median for each read position and scan
direction, after background subtraction and 2D drift correction. With
``indep_batches=False``, the first batch with usable data for a given read
position and scan direction supplies a fixed template for subsequent batches.
Templates with no usable source aperture, wholly unobserved aperture rows,
or no positive source flux are retried when later batches provide usable
data. Missing template pixels are interpolated along the dispersion direction,
including when ``window_len=1`` disables smoothing. With
``indep_batches=True``, templates are rebuilt independently for each batch.
Include multiple exposures per scan direction in the template-building batch
for a more robust median; if only one usable exposure is available at a read
position and scan direction, that exposure supplies its template. Templates
are reset for each aperture/background combination.
The saved overall median image remains a diagnostic rather than the extraction
template for individual reads.

window_len
''''''''''
Used during Optimal Extraction. window_len is only used when fittype = 'smooth' or 'meddata' (when computing median frame). It sets the length scale over which the data are smoothed. You can set this to 1 for no smoothing when computing median frame for fittype=meddata.
For more information, see the source code of :func:`optspex.optimize<eureka.S3_data_reduction.optspex.optimize>`.

median_thresh
'''''''''''''
Used during Optimal Extraction. Sigma threshold when flagging outliers in median frame, when fittype=meddata and window_len > 1. Default is 5.

sigma_clip_cenfunc
''''''''''''''''''
Used during optimal spectral extraction when cleaning the median frame. This selects the ``cenfunc`` passed to ``astropy.stats.sigma_clip``. Options are ``'ma_median'`` (default), ``'nanmedian'``, or ``'median'``.

sigma_clip_stdfunc
''''''''''''''''''
Used during optimal spectral extraction when cleaning the median frame. This selects the ``stdfunc`` passed to ``astropy.stats.sigma_clip``. Options are ``'ma_std'`` (default), ``'nanstd'``, or ``'std'``.

prof_deg
''''''''
Used during Optimal Extraction. prof_deg is only used when fittype = 'poly'. It sets the polynomial degree when constructing the spatial profile. Default is 3. For more information, see the source code of :func:`optspex.optimize<eureka.S3_data_reduction.optspex.optimize>`.

iref
''''
Only used for HST analyses. The file indices to use as reference frames for 2D drift correction. This should be a 1-2 element list with the reference indices for each scan direction.

curvature
'''''''''
Current options: 'None', 'correct'. Using 'None' will not use any curvature correction and is strongly recommended against for instruments with strong curvature like NIRSpec/G395. Using 'correct' will bring the center of mass of each column to the center of the detector and perform the extraction on this straightened trace. If using 'correct', you should also be using fittype = 'meddata'.

trace_y_file
''''''''''''
Optional path to a Stage 3 ``_SpecData.h5`` file containing a previously computed one-dimensional ``trace_y`` variable. When supplied with ``curvature = 'correct'``, this trace is used for every batch of the current reduction. With ``indep_batches = True``, the trace from the first batch is saved in the combined output. This option is not available for NIRISS, which uses separate traces for its spectral orders. This option can be useful when computing calibrated spectra.

interp_method
'''''''''''''
Only used for photometry analyses. Interpolate bad pixels. Options: None (if no interpolation should be performed), linear, nearest, cubic

oneoverf_corr
'''''''''''''
Only used for photometry analyses. The NIRCam detector exhibits 1/f noise along the long axis. Furthermore, each amplifier area (which are all 512 columns in length) has its own 1/f characteristics. Correcting for the 1/f effect will improve the quality of the final light curve. So, performing this correction is advised if it has not been done in any of the previous stages. The 1/f correction in Stage 3 treats every amplifier region separately. It does a row by row subtraction while avoiding pixels close to the star (see oneoverf_dist). "oneoverf_corr" sets which method should be used to determine the average flux value in each row of an amplifier region. Options: None, meanerr, median. If the user sets oneoverf_corr = None, no 1/f correction will be performed in S3. meanerr calculates a mean value which is weighted by the error array in a row. median calculated the median flux in a row.

oneoverf_dist
'''''''''''''
Only used for photometry analyses. Set how many pixels away from the centroid should be considered as background during the 1/f correction. E.g., Assume the frame has the shape 1000 in x and 200 in y. The centroid is at x,y = 400,100. Assume, oneoverf_dist has been set to 250. Then the area 0-150 and 650-1000 (in x) will be considered as background during the 1/f correction. The goal of oneoverf_dist is therefore basically to not subtract starlight during the 1/f correction.

centroid_method
'''''''''''''''
Only used for photometry analyses. Selects the method used for determining the centroid position (options: fgc or mgmc). For it's initial centroid guess, the 'mgmc' method creates a median frame from each batch of integrations and performs centroiding on the median frame (with the exact centroiding method set by the centroid_tech parameter). For each integration, the 'mgmc' method will then crop out an area around that guess using the value of ctr_cutout_size, and then perform a second round of centroiding to measure how the centroid moves over time. The 'fgc' method is the legacy centroiding method and is not currently recommended.

ctr_guess
'''''''''
Optional, and only used for photometry analyses. An initial guess for the [x, y] location of the star that will replace the default behavior of first doing a full-frame Gaussian centroiding to get an initial guess. If set to 'fits', the code will use the approximate centroid position information contained in the FITS header as an starting point. If set to None, the code will first perform centroiding on whole frame (which can sometimes fail).

ctr_cutout_size
'''''''''''''''
Only used for photometry analyses. For the 'fgc' and 'mgmc' methods this parameter is the amount of pixels all around the guessed centroid location which should be used for the more precise second centroid determination after the coarse centroid calculation. E.g., if ctr_cutout_size = 10 and the centroid (as determined after coarse step) is at (200, 200) then the cutout will have its corners at (190,190), (210,210), (190,210) and (210,190). The cutout therefore has the dimensions 21 x 21 with the centroid pixel (determined in the coarse centroiding step) in the middle of the cutout image.

centroid_tech
'''''''''''''
Only used for photometry analyses. The centroiding technique used if centroid_method is set to mgmc. The options are: com, 1dg, 2dg. The recommended technique is com (standing for Center of Mass). More details about the options can be found in the photutils documentation at https://photutils.readthedocs.io/en/stable/centroids.html.

gauss_frame
'''''''''''
Only used for photometry analyses. Half-width of the pixel box centered around the centroid measurement to include in estimating gaussian width of the PSF. Options: this should be set to something larger than your expected PSF size; ~100 should work for defocused NIRCam photometry, and ~15 for MIRI photometry.

phot_method
'''''''''''
Only used for photometry analyses. The method used to do photometric extraction.
Options: 'photutils' (aperture photometry using photutils), 'poet' (aperture photometry using code from POET), or 'optimal' (for optimal photometric extraction).

aperture_edge
'''''''''''''
Only used for photometry analyses. Specifies how to treat pixels near the edge of the aperture.
Options are 'center' (each pixel is included only if its center lies within the aperture), or 'exact' (each pixel is weighted by the fraction of its area that lies within the aperture).

aperture_shape
''''''''''''''
Only used for photometry analyses. Specifies the shape of the extraction aperture.
If phot_method is photutils or optimal: circle, ellipse, or rectangle. If phot_method is poet: circle or hexagon. Used to set both the object aperture shape and the sky annulus shape.
Hexagonal apertures may better match the shape of the JWST primary mirror for defocused NIRCam photometry.

moving_centroid
'''''''''''''''
Only used for photometry analyses. If False (recommended), the aperture will stay fixed on the median centroid location. If True, the aperture will track the moving centroid.

skip_apphot_bg
''''''''''''''
Only used for photometry analyses. Skips the background subtraction in the aperture photometry routine. If the user does the 1/f noise subtraction during S3, the code will subtract the background from each amplifier region. The aperture photometry code will again subtract a background flux from the target flux by calculating the flux in an annulus in the background. If the user wants to skip the annular background subtraction step, skip_apphot_bg has to be set to True.

photap
''''''
Only used for photometry analyses. Size of photometry aperture in pixels. If aperture_shape is 'circle', then photap is the radius of the circle. If aperture_shape is 'hexagon', then photap is the radius of the circle circumscribing the hexagon. If aperture_shape is 'rectangle', then photap is the half-width of the rectangle along the x-axis. If the center of a pixel is not included within the aperture, it is being considered. If you want to try multiple values sequentially, you can provide a list in the format [Start, Stop, Step]; this will give you sizes ranging from Start to Stop (inclusively) in steps of size Step. For example, [10,14,2] tries [10,12,14], but [10,15,2] still tries [10,12,14]. If skyin and/or skywidth are also lists, all combinations of the three will be attempted.

photap_b
''''''''
Only used for photometry analyses. If aperture_shape is 'ellipse', then photap is the size of photometry aperture radius along the y-axis in units of pixels. If aperture_shape is 'rectangle', then photap is the half-width of the rectangle along the y-axis. This parameter can only be used if aperture_shape is ellipse or rectangle.

photap_theta
''''''''''''
Only used for photometry analyses. The rotation angle of photometry aperture in degrees. This parameter can only be used if aperture_shape is ellipse or rectangle. The aperture is rotated about the center of the aperture.

skyin
'''''
Only used for photometry analyses. Inner sky annulus edge, in pixels. If aperture_shape is 'circle', then skyin is the radius of the circle. If aperture_shape is 'hexagon', then skyin is the radius of the circle circumscribing the hexagon. If you want to try multiple values sequentially, you can provide a list in the format [Start, Stop, Step]; this will give you sizes ranging from Start to Stop (inclusively) in steps of size Step. For example, [10,14,2] tries [10,12,14], but [10,15,2] still tries [10,12,14]. If photap and/or skywidth are also lists, all combinations of the three will be attempted.

skywidth
''''''''
Only used for photometry analyses. The width of the sky annulus, in pixels. If you want to try multiple values sequentially, you can provide a list in the format [Start, Stop, Step]; this will give you sizes ranging from Start to Stop (inclusively) in steps of size Step. For example, [10,14,2] tries [10,12,14], but [10,15,2] still tries [10,12,14]. If photap and/or skyin are also lists, all combinations of the three will be attempted.

isplots_S3
''''''''''
Sets how many plots should be saved when running Stage 3. A full description of these outputs is available here: :ref:`Stage 3 Output <s3-out>`

nplots
''''''
Sets how many integrations will be used for per-integration figures (Figs 3301, 3302, 3303, 3307, 3501, 3505). Useful for in-depth diagnoses of a few integrations without making thousands of figures. If set to None, a plot will be made for every integration.

vmin
''''
Optional. Sets the vmin of the color bar for Figure 3101. Defaults to 0.97.

vmax
''''
Optional. Sets the vmax of the color bar for Figure 3101. Defaults to 1.03.

time_axis
'''''''''
Optional. Determines whether the time axis in Figure 3101 is along the y-axis ('y') or the x-axis ('x'). Defaults to 'y'.

testing_S3
''''''''''
If set to ``True`` only the last segment (which is usually the smallest) in the ``inputdir`` will be run. Also, only five integrations from the last segment will be reduced.

save_output
'''''''''''
If set to ``True`` output will be saved as files for use in S4. Setting this to ``False`` is useful for quick testing

save_fluxdata
'''''''''''''
If set to ``True`` (the default if save_fluxdata is not in your ECF), then save FluxData outputs for debugging or use with other tools. Note that these can be quite large files and may fill your drive if you are trying many spec_hw,bg_hw pairs.

hide_plots
''''''''''
If True, plots will automatically be closed rather than popping up on the screen.

verbose
'''''''
If True, more details will be printed about steps.

topdir + inputdir
'''''''''''''''''
The path to the directory containing the Stage 2 JWST data, or, for HST observations, the _ima FITS files (including both direct images and spectra) downloaded from MAST. Directories containing spaces should be enclosed in quotation marks.

topdir + outputdir
''''''''''''''''''
The path to the directory in which to output the Stage 3 JWST data and plots. Directories containing spaces should be enclosed in quotation marks.

topdir + time_file
''''''''''''''''''
Optional. The path to a file that contains the time array you want to use instead of the one contained in the FITS file. Directories containing spaces should be enclosed in quotation marks.






Stage 4
-------

.. include:: ../media/S4_template.ecf
   :literal:

nspecchan
'''''''''
Number of spectroscopic channels spread evenly over given wavelength range. Set to None to leave the spectrum unbinned.

data_format
'''''''''''
Format of the Stage 4 input data. The default ``'eureka'`` reads Eureka! ``SpecData.h5`` files; other values select non-Eureka input handling.

npixelbins
''''''''''
Number of detector pixels in each wavelength bin, used when ``nspecchan`` is not specified.

npixelshift
'''''''''''
Number of detector pixels by which the wavelength-binning grid is shifted after locating the requested wavelength range. This changes which pixels are grouped into each bin and is useful for exploring pixel-phase and other detector systematics in MIRI LRS data. Positive values shift the binning grid toward later detector pixels. Default is ``0``.


compute_white
'''''''''''''
If True, also compute the white-light lightcurve.


wave_min & wave_max
'''''''''''''''''''
Start and End of the wavelength range being considered. Set to None to use the shortest/longest extracted wavelength from Stage 3.

wave_low & wave_hi
''''''''''''''''''
Lower and upper wavelength edges to use for each spectral bin. If specified, these must be lists or arrays.

wave_input
''''''''''
Path to a user supplied txt file with pre-defined wavelength bins. Two columns (separated by whitespace): first column is the lower edge of the wavelength bins and the second column is the upper edge of the wavelength bins.


allapers
''''''''
If True, run S4 on all of the apertures considered in S3. Otherwise the code will use the only or newest S3 outputs found in the inputdir. To specify a particular S3 save file, ensure that "inputdir" points to the procedurally generated folder containing that save file (e.g. set inputdir to /Data/JWST-Sim/NIRCam/Stage3/S3_2021-11-08_nircam_wfss_ap10_bg10_run1/).
When ``allapers`` is ``True``, ``inputdir`` can include glob-style patterns to restrict which previous-stage aperture/background folders are processed. For example, setting ``inputdir`` to ``Stage3/S3_*_run*/ap5_bg*`` and ``allapers`` to ``True`` runs Stage 4 for aperture 5 over all matching background settings.

s4_order
''''''''
The NIRISS spectral order to retain when generating light curves. Set to ``None`` to retain all available orders (default).


mask_columns
''''''''''''
List of pixel columns that should not be used when constructing a light curve.  Absolute (not relative) pixel columns should be used. Figure 3102 is very helpful for identifying bad pixel columns.


recordDrift
'''''''''''
If True, compute drift/jitter in 1D spectra (always recorded if correctDrift is True)


correctDrift
''''''''''''
If True, correct for drift/jitter in 1D spectra.


drift_preclip
'''''''''''''
Ignore first drift_preclip points of spectrum when correcting for drift/jitter in 1D spectra.


drift_postclip
''''''''''''''
Ignore the last drift_postclip points of spectrum when correcting for drift/jitter in 1D spectra. None = no clipping.


drift_range
'''''''''''
Trim spectra by +/- drift_range pixels to compute valid region of cross correlation when correcting for drift/jitter in 1D spectra.


drift_hw
''''''''
Half-width in pixels used when fitting Gaussian when correcting for drift/jitter in 1D spectra. Must be smaller than drift_range.


drift_iref
''''''''''
Index of reference spectrum used for cross correlation when correcting for drift/jitter in 1D spectra. -1 = last spectrum.


sub_mean
''''''''
If True, subtract spectrum mean during cross correlation (can help with cross-correlation step).

sub_continuum
'''''''''''''
Set True to subtract the continuum from the spectra using a highpass filter

highpassWidth
'''''''''''''
The integer width of the highpass filter when subtracting the continuum

clip_unbinned
'''''''''''''
Whether or not sigma clipping should be performed on the unbinned 1D time series

clip_binned
'''''''''''
Whether or not sigma clipping should be performed on the binned 1D time series


sigma
'''''
Only used if sigma_clip=True. The number of sigmas a point must be from the rolling median to be considered an outlier

box_width
'''''''''
Only used if sigma_clip=True. The width of the box-car filter (used to calculated the rolling median) in units of number of data points

maxiters
''''''''
Only used if sigma_clip=True. The number of iterations of sigma clipping that should be performed.

boundary
''''''''
Only used if sigma_clip=True. Use 'fill' to extend the boundary values by the median of all data points (recommended), 'wrap' to use a periodic boundary, or 'extend' to use the first/last data points

fill_value
''''''''''
Only used if sigma_clip=True. Either the string 'mask' to mask the outlier values (recommended), 'boxcar' to replace data with the mean from the box-car filter, or a constant float-type fill value.

maed_sigma
''''''''''
The number of sigmas an unbinned MAED value must be from the rolling median (using maed_box_width) to be considered an outlier.  Outlier columns are masked.

maed_box_width
''''''''''''''
The width of the box-car filter (used to calculated the rolling median) in units of number of wavelength elements. Used in calculating whether wavelength elements are outliers in the unbinned spectrum.

sum_reads
'''''''''
Only used for HST analyses. Should differential non-destructive reads be summed together to reduce noise and data volume or not.

compute_ld
''''''''''
Whether or not to compute limb-darkening coefficients using exotic-ld.

spam_file
'''''''''
Path to the SPAM limb-darkening coefficient file, required when ``compute_ld='spam'``. It has no default when that mode is selected.

metallicity
'''''''''''
Used by exotic-ld if compute_ld=True. The metallicity of the star.

teff
''''
Used by exotic-ld if compute_ld=True. The effective temperature of the star in K.

logg
''''
Used by exotic-ld if compute_ld=True. The surface gravity in log g.

exotic_ld_direc
'''''''''''''''
Used by exotic-ld if compute_ld=True. The fully qualified path to the directory for ancillary files for exotic-ld, available for download at https://zenodo.org/doi/10.5281/zenodo.6047317.

exotic_ld_grid
''''''''''''''
Used by exotic-ld if compute_ld=True. You can choose from "phoenix", "kurucz" (or "1D"), "stagger" (or "3D"), "mps1", or "mps2" model grids, if you're using exotic-ld v3. For more details about these grids, see https://exotic-ld.readthedocs.io/en/latest/views/supported_stellar_grids.html.
You can also use "custom" for a custom stellar intensity grid specified through the ``custom_si_grid`` parameter.

exotic_ld_file
''''''''''''''
Used by exotic-ld as throughput input file. If none, exotic-ld uses throughput from ancillary files. Make sure that wavelength is given in Angstrom!

nirspec_filter
''''''''''''''
The NIRSpec blocking filter, ``F070LP`` or ``F100LP``, used to select the
ExoTiC-LD throughput file for G140H and G140M. Stage 3 records this from the
FITS ``FILTER`` keyword. When using older Stage 3 outputs, set this parameter
in the Stage 4 ECF to match the original FITS header. It is not required when
using a custom throughput file.

rescale_phoenix
'''''''''''''''
If True and when exotic_ld_grid = phoenix, Eureka! rescales the PHOENIX mu/intensity profiles using the critical-mu transformation described in Section 2.2 of Espinoza & Jordan (2015, https://academic.oup.com/mnras/article/450/2/1879/985166), then interpolates them onto a uniform mu grid before computing limb-darkening coefficients. If False, the original PHOENIX profiles are used.

custom_si_grid
''''''''''''''
If exotic_ld_grid = custom, supply the fully qualified path to your stellar intensity grid file here.

minmu
'''''
Minimum stellar-disk ``mu`` value used when calculating limb-darkening coefficients with exotic-ld. Default is ``0.1``.

isplots_S4
''''''''''
Sets how many plots should be saved when running Stage 4. A full description of these outputs is available here: :ref:`Stage 4 Output <s4-out>`

nplots
''''''
Sets how many integrations will be used for per-integration figures (Figs 4301 and 4302). Useful for in-depth diagnoses of a few integrations without making thousands of figures. If set to None, a plot will be made for every integration.

vmin
''''
Optional. Sets the vmin of the color bar for Figure 4101. Defaults to 0.97.

vmax
''''
Optional. Sets the vmax of the color bar for Figure 4101. Defaults to 1.03.

time_axis
'''''''''
Optional. Determines whether the time axis in Figure 4101 is along the y-axis ('y') or the x-axis ('x'). Defaults to 'y'.

hide_plots
''''''''''
If True, plots will automatically be closed rather than popping up on the screen.

verbose
'''''''
If True, more details will be printed about steps.

topdir + inputdir
'''''''''''''''''
The path to the directory containing the Stage 3 JWST data. Directories containing spaces should be enclosed in quotation marks.


topdir + outputdir
''''''''''''''''''
The path to the directory in which to output the Stage 4 JWST data and plots. Directories containing spaces should be enclosed in quotation marks.




Stage 4cal
----------

.. include:: ../media/S4cal_template.ecf
   :literal:

t0
''
Transit or eclipse midpoint (in days), or a list of midpoints. A single midpoint selects one event. For an observation with multiple events, supply their midpoints so all of them are excluded from each baseline using ``t14``. Midpoints within the observation window are used as provided. Midpoints outside the window are shifted by whole orbital periods to the equivalent event nearest the mean observation time.


time_offset
'''''''''''
Absolute time offset of time-series data (in days).  Defaults to 0.


rprs
''''
Planet-to-star radius ratio.


period
''''''
Orbital period (in days).


inc
'''
Orbital inclination (in degrees).


ars
'''
Ratio of the semimajor axis to the stellar radius, a/R*.


t14
'''
Optional. Total transit duration, from t1 to t4 (see image below).  The data points before t1 and after t4 are used to determine the out-of-transit baseline flux.  When not given, t14 is computed using the orbital parameters above.  When given, the orbital parameters are ignored.


t23
'''
Optional. Full transit duration, from t2 to t3 (see image below). The data points between t2 and t3 are used to determine the in-occultation flux. If unset, Stage 4cal computes ``t23`` from the orbital parameters above. If those parameters describe a grazing occultation, Stage 4cal warns, saves the baseline spectrum, and writes NaN for the in-occultation flux and uncertainties.

.. image:: ../media/transit_shape2.png

base_dur
''''''''
Baseline duration used before t1 and after t4 (in days). If unset, all out-of-occultation samples are eligible for the baseline. If set, samples must also be within ``base_dur`` of t1 or t4 on the baseline side. Stage 4cal raises an error if an event has no usable baseline samples.


exclude_time_ranges
'''''''''''''''''''
Optional. Time interval or list of intervals to exclude from both the baseline
and in-occultation spectra, for example ``[0.0, 0.02]`` or
``[[0.0, 0.02], [0.3, 0.31]]``. Each interval includes both endpoints and uses
the same units and offset-relative time convention as ``t0``: ``time_offset``
is added to the specified times. Excluded samples are also omitted from
time-axis outlier detection. Defaults to None.


apcorr
''''''
Float specifying the multiplicative scalar necessary for correcting extracted imaging and spectroscopic photometry to the equivalent of an infinite aperture.
By default is set to `1.0`, but if set to this you will need to manually estimate the aperture correction value yourself by repeating the same procedure on one or (ideally) many calibrator targets and comparing the extracted flux to a stellar model.
Aperture corrections are also hosted on `CRDS <https://jwst-crds.stsci.edu/>`_, and you can learn more about the `APCORR reference file here <https://jwst-pipeline.readthedocs.io/en/latest/jwst/references_general/apcorr_reffile.html>`_.

sigma_thresh
''''''''''''
Sigma threshold when flagging outliers along the wavelength axis.  Process is performed X times, where X is the length of the list. Defaults to [4, 4, 4].


isplots_S4cal
'''''''''''''
Sets how many plots should be saved when running Stage 4cal. Defaults to 3.


nbin_plot
'''''''''
The number of bins that should be used for figures 5104 and 5304. Defaults to 100.

s4cal_plotErrorType
'''''''''''''''''''
The type of error bar to be plotted in Figure 4201. The currently supported options are: 'stderr' (the standard error of the mean), and 'stddev' (the standard deviation of the data). Defaults to 'stderr'.
The standard error of the mean is the standard deviation of the sample divided by the square root of the number of samples.

hide_plots
''''''''''
If True, plots will automatically be closed rather than popping up on the screen.


topdir + inputdir
'''''''''''''''''
The path to the directory containing the Stage 3 JWST data. Directories containing spaces should be enclosed in quotation marks.


topdir + outputdir
''''''''''''''''''
The path to the directory in which to output the Stage 4cal JWST data and plots. Directories containing spaces should be enclosed in quotation marks.




Stage 5
-------

.. include:: ../media/S5_template.ecf
   :literal:

To use the JAX-based ``lsq_jax``, ``optimistix``, ``nuts``, or ``jaxns`` fitters, start from the following template and its companion
fit parameter file (``demos/JWST/S5_jax_template.ecf`` and ``demos/JWST/S5_fit_par_jax_template.epf``):

.. include:: ../media/S5_jax_template.ecf
   :literal:

ncpu
''''
Integer. Sets the number of CPUs to use for multiprocessing Stage 5 fitting.

allapers
''''''''
Boolean to determine whether Stage 5 is run on all the apertures considered in Stage 4. If False, will just use the most recent output in the input directory.
When ``allapers`` is ``True``, ``inputdir`` can include glob-style patterns to restrict which previous-stage aperture/background folders are processed. For example, setting ``inputdir`` to ``Stage4/S4_*_run*/ap5_bg*`` and ``allapers`` to ``True`` runs Stage 5 for aperture 5 over all matching background settings.

skip_channels
'''''''''''''
List of wavelength-channel indices to omit from the Stage 5 fit.

wl_groups
'''''''''
Optional integer group labels for wavelength channels. Channels with the same label share fitted parameters where supported.

multwhite
'''''''''
Boolean to determine whether to run a joint fit of multiple white light curves. If True, must use inputdirlist.

fit_par
'''''''
Path to Stage 5 priors and fit parameter file.

verbose
'''''''
If True, more details will be printed about steps.

fit_method
''''''''''
Fitting routines to run for Stage 5 lightcurve fitting.
This can be one or more of the following: [lsq, emcee, dynesty, lsq_jax, optimistix, nuts, jaxns].
When multiple fitters are used, Stage 6 selects their results in the order dynesty (including dynamic dynesty), jaxns, emcee, nuts, lsq, lsq_jax, and optimistix.
``lsq``, ``emcee``, and ``dynesty`` are derivative-free and work with all of the models listed under ``run_myfuncs``.
``lsq_jax`` finds the maximum a posteriori (MAP) fit with
``scipy.optimize.minimize``, using a JIT-compiled log posterior and, for
gradient-based methods, exact JAX gradients. ``optimistix`` finds the MAP fit
with a native JAX solver from
`Optimistix <https://docs.kidger.site/optimistix/>`_.
``nuts`` uses NumPyro's No U-Turn Sampler and ``jaxns`` uses JAXNS nested
sampling. These four fitters require every model to be JAX-compatible.
The PyMC3-based ``exoplanet`` fitter is no longer supported.

run_myfuncs
'''''''''''
Determines the astrophysical and systematics models used in the Stage 5 fitting.
With the ``lsq``, ``emcee``, and ``dynesty`` fitters, this can be one or more (separated by commas) of the following:
[batman_tr, batman_ecl, jaxoplanet, harmonica_tr, catwoman_tr, fleck_tr, starry, poet_tr, poet_ecl, poet_pc, sinusoid_pc, quasilambert_pc, expramp, hstramp, polynomial, step, xpos, ypos, xwidth, ywidth, lorentzian, damped_osc, common_mode, GP].
With the ``lsq_jax``, ``optimistix``, ``nuts``, and ``jaxns`` fitters, this can be one or more of the following JAX-compatible models:
[jaxoplanet, starry, harmonica_tr, fleck_tr, sinusoid_pc, quasilambert_pc, expramp, hstramp, polynomial, step, xpos, ypos, xwidth, ywidth, lorentzian, damped_osc, common_mode, GP],
where ``jaxoplanet`` is a transit model and ``starry`` replaces both the transit and eclipse models and offers a more complicated phase variation model than sinusoid_pc that accounts for eclipse mapping signals.
The ``batman_tr``, ``batman_ecl``, ``catwoman_tr``, ``poet_tr``, ``poet_ecl``, and ``poet_pc`` models require ``lsq``, ``emcee``, or ``dynesty``.
The POET transit and eclipse models assume a symmetric transit shape and, thus, are best-suited for planets with small eccentricities (e < 0.2).  POET has a fast implementation of the 4-parameter limb darkening model that is valid for small planets (Rp/Rs < 0.1).

compute_ltt
'''''''''''
Optional. Determines whether to correct the astrophysical model for the light travel time effect (True) or to ignore the effect (False).
The light travel time effect is caused by the finite speed of light which means that the signal from a secondary eclipse (which occurs on the far side of the orbit) arrive later than would be expected if the speed of light were infinite.
With the default setting, batman_ecl applies this correction when its required orbital and stellar parameters are available. The correction is unavailable in the JAX models. Set this option to False or omit it when using starry.

num_planets
'''''''''''
Optional. By default, the code will assume that you are only fitting for a single exoplanet. If, however, you are fitting signals from multiple planets simultaneously, you must set ``num_planets`` to the number of planets being fitted.

force_positivity
''''''''''''''''
Optional boolean. Used by the sinusoid_pc and poet_pc models. If True, enforce nonnegative planet flux. The sinusoid_pc likelihood rejects proposals with a negative phase curve. Physically speaking, a negative phase curve is impossible, but strictly enforcing this can hide issues with the decorrelation or potentially bias your measured minimum flux level. Either way, use caution when choosing the value of this parameter.

common_mode_file
''''''''''''''''
Optional. Fully qualified path to the location of the common-mode file that you want to use. This is usually the ECSV generated from a Stage 5 white LC fit.

common_mode_name
''''''''''''''''
Required when ``common_mode_file`` is given. ECSV parameter name that represents the common-mode variations.  This is usually ``GP`` or ``residuals``.

pixelsampling
'''''''''''''
Optional boolean for starry's phase curve and/or eclipse mapping model. Set to ``True`` to use starry's pixel-sampling method to ensure non-negative fluxes across the planet and set priors on the ``pixel`` parameter(s) in your EPF. Set to ``False`` (default) or leave undefined if you want to use starry's spherical harmonic method and are okay with permitting negative fluxes, or if you intend to use Eureka!'s ``sinusoid_pc``, ``quasilambert_pc``, or ``poet_pc`` methods.

ydeg
''''
Optional integer. An integer specifying the spherical harmonic order to use with starry's phase curve and/or eclipse mapping model. This setting is mandatory if you set ``pixelsampling`` to ``True``. A positive ``ydeg`` is also required when modeling star spots with ``starry``. For planetary maps using spherical harmonic coefficients, the map degree is inferred from your EPF settings.

oversample
''''''''''
Optional integer. Used by starry's phase curve and/or eclipse mapping model when ``pixelsampling`` is set to ``True``. The default value is ``3`` when ``pixelsampling`` is set to ``True`` which should generally suffice for most/all fits. For more details, read the documentation for the ``get_pixel_transforms`` function at https://starry.readthedocs.io/en/latest/SphericalHarmonicMap.

mutualOccultations
''''''''''''''''''
Optional boolean, only relevant for starry astrophysical models. If True (default), then the model will account for planet-planet occultations; if False, then the model will not include planet-planet occultations (and will likely take longer since each planet needs to be modelled separately).

manual_clip
'''''''''''
Optional. A list of lists specifying the start and end integration numbers for manual removal. E.g., to remove the first 20 data points specify [[0,20]], and to also remove the last 20 data points specify [[0,20],[-20,None]]. If you want to clip the 10th integration, this would be index 9 since python uses zero-indexing. And the manual_clip start and end values are used to slice a numpy array, so they follow the same convention of *inclusive* start index and *exclusive* end index. In other words, to trim the 10th integrations, you would set manual_clip to [[9,10]].

Catwoman Convergence Parameters
'''''''''''''''''''''''''''''''
The following two parameters can help in the case of convergence issues when using catwoman_tr.

catwoman_max_err
^^^^^^^^^^^^^^^^
The ``max_err`` parameter used by catwoman; defaults to ``1.0``. For more information, see the relevant location of catwoman's `readthedocs page <https://catwoman.readthedocs.io/en/latest/tutorial.html#error-tolerance>`_ or the relevant location of `catwoman's API <https://catwoman.readthedocs.io/en/latest/API.html#catwoman.TransitModel>`_.

catwoman_fac
^^^^^^^^^^^^
The ``fac`` parameter used by catwoman; defaults to ``None``. For more information, see the relevant location of catwoman's `readthedocs page <https://catwoman.readthedocs.io/en/latest/tutorial.html#error-tolerance>`_ or the relevant location of `catwoman's API <https://catwoman.readthedocs.io/en/latest/API.html#catwoman.TransitModel>`_.

Limb Darkening Parameters
'''''''''''''''''''''''''
The following three parameters control the use of pre-generated limb darkening coefficients.

use_generate_ld
^^^^^^^^^^^^^^^
If you want to use the generated limb-darkening coefficients from Stage 4, use ``exotic-ld`` or ``spam``. Otherwise, use ``None``. Important: limb-darkening coefficients are not automatically fixed, change the limb darkening parameters to ``'fixed'`` in the .epf file if they should be fixed instead of fitted! The limb-darkening laws available to exotic-ld and spam are linear, quadratic, 3-parameter, and 4-parameter (non-linear).

ld_file
^^^^^^^
If you want to use custom calculated limb-darkening coefficients, set to the fully qualified path to a file containing limb-darkening coefficients that you want to use. Otherwise, set to ``None``. Note: this option only works if ``use_generate_ld=None``. The file should be a plain .txt file with one column for each limb-darkening coefficient and one row for each wavelength range. Important: limb-darkening coefficients are not automatically fixed, change the limb darkening parameters to ``'fixed'`` in the .epf file if they should be fixed instead of fitted!

ld_file_white
^^^^^^^^^^^^^
The same type of parameter as ``ld_file``, but for the limb-darkening coefficients to be used for the white-light fit. This parameter is required if ``ld_file`` is not None and any of your EPF parameters are set to ``white_free`` or ``white_fixed``. If no parameter is set to ``white_free`` or ``white_fixed``, then this parameter is ignored.

recenter_ld_prior
^^^^^^^^^^^^^^^^^
If one of ``use_generate_ld`` or ``ld_file`` is not set to ``None``, then this setting allows you apply a Normal prior centered on the limd-darkening model. To do this, you will need to keep the limb-darkening coefficients specified as ``'free'`` in your EPF with your desired Gaussian standard deviation; any initial guess and Gaussian mean values you enter will be replaced with the values loaded in from the limb-darkeing model for each wavelength.

spotcon_file
^^^^^^^^^^^^
Path to a text file containing custom spot contrasts. Defaults to ``None``.
The file has one row per wavelength bin in channel order. Fleck uses one
column. With ``jaxoplanet.starry``, use one column for a common input
contrast or supply one column per spot in increasing spot number. With one
column, define ``spotcon`` in the EPF as the fallback for spots without
their own contrast. With separate columns, define each spot's contrast in
the EPF, starting with ``spotcon`` for the first spot and ``spotcon1`` for
the next. Use ``'fixed'`` in the EPF to hold a contrast at the file value
during fitting.

spotcon_file_white
^^^^^^^^^^^^^^^^^^
The same type of parameter as ``spotcon_file``, but for the spot contrast coefficients to be used for the white-light fit. This parameter is required if ``spotcon_file`` is not ``None`` and any of your EPF parameters are set to ``white_free`` or ``white_fixed``. If no parameter is set to ``white_free`` or ``white_fixed``, then this parameter is ignored.

recenter_spotcon_prior
^^^^^^^^^^^^^^^^^^^^^^
If ``spotcon_file`` is not set to ``None``, then this setting allows you apply a Normal prior centered on the model provided by ``spotcon_file``. To do this, you will need to keep the spot-contrast coefficients specified as ``'free'`` in your EPF with your desired Gaussian standard deviation; any initial guess and Gaussian mean values you enter will be replaced with the values loaded in from ``spotcon_file`` for each wavelength.

GP parameters
'''''''''''''
The following parameters control part of the GP model (if listed in run_myfuncs).

kernel_inputs
^^^^^^^^^^^^^
Only used for fits with a GP. A list of the covariates to be used when fitting a GP to the model. At present, only GPs as a function of time are allowed, so this must be ['time']

kernel_class
^^^^^^^^^^^^
Only used for fits with a GP. With ordinary fitters, ``george`` and ``tinygp``
support ``ExpSquared``, ``Matern32``, ``Exp``, and ``RationalQuadratic``.
List multiple kernels to sum them with those backends. ``celerite`` supports
one ``Matern32`` or ``SHO`` kernel. With ``tinygp``, choose a single kernel
for ``SHO``. The JAX fitters (``lsq_jax``, ``optimistix``, ``nuts``, and
``jaxns``) require ``tinygp`` with one ``Matern32`` or ``SHO`` kernel.

GP_package
^^^^^^^^^^
Only used for fits with a GP. Choose ``'george'``, ``'celerite'`` (celerite2),
or ``'tinygp'``.

useHODLR
^^^^^^^^
Only used for fits with a GP. If True and GP_package is set to 'george', use the (potentially faster) HODLRSolver instead of the (more robust) BasicSolver.


Least-Squares Fitting Parameters
''''''''''''''''''''''''''''''''
The following set the parameters for running the ``lsq`` and ``lsq_jax``
fitters.

lsq_method
^^^^^^^^^^
Least-squares fitting method: one of any of the scipy.optimize.minimize least-squares methods.  We recommend using Powell.

lsq_tol
^^^^^^^
Float specifying the tolerance of the scipy.optimize.minimize method. Default is ``1e-7``.

lsq_maxiter
^^^^^^^^^^^
Integer.  Maximum number of iterations to perform.  Set to None to use the default value for the given scipy.optimize.minimize method.


Optimistix Fitting Parameters
'''''''''''''''''''''''''''''
The following set the parameters for running the ``optimistix`` fitter.
See the `Optimistix minimisation documentation
<https://docs.kidger.site/optimistix/api/minimise/>`_ for details.

optimistix_method
^^^^^^^^^^^^^^^^^
Optimistix solver: ``BFGS``, ``LBFGS``, ``NelderMead``, or ``NonlinearCG``.
Defaults to ``BFGS``.

optimistix_rtol
^^^^^^^^^^^^^^^
Float. Relative convergence tolerance. Defaults to ``1e-7``.

optimistix_atol
^^^^^^^^^^^^^^^
Float. Absolute convergence tolerance. Defaults to ``1e-7``.

optimistix_max_steps
^^^^^^^^^^^^^^^^^^^^
Integer. Maximum number of solver steps. The fit fails without saving results
if the solver has not converged by then. Defaults to ``256``.


Emcee Fitting Parameters
''''''''''''''''''''''''
The following set the parameters for running emcee.

old_chain
^^^^^^^^^
Output folder containing previous emcee chains to resume previous runs. To start from scratch, set to None.

old_fitparams
^^^^^^^^^^^^^
Path, relative to ``topdir``, to a previous Stage 5 fit-parameter output used to initialize a new fit.

lsq_first
^^^^^^^^^
Boolean to determine whether to run least-squares fitting before MCMC. This can shorten burn-in but should be turned off if least-squares fails. Only used if old_chain is None.

run_nsteps
^^^^^^^^^^
Integer. The number of steps for emcee to run.

run_nwalkers
^^^^^^^^^^^^
Integer. The number of walkers to use.

run_nburn
^^^^^^^^^
Integer. The number of burn-in steps to run.

stretch_scale
^^^^^^^^^^^^^
Float controlling the scale of emcee's stretch-move proposals. Defaults to
``2.0``. Larger values propose broader moves, while smaller values propose
narrower moves. This value must be greater than ``1``.


Dynesty Fitting Parameters
''''''''''''''''''''''''''
The following set the parameters for running dynesty. These options are described in more detail in: https://dynesty.readthedocs.io/en/latest/api.html#module-dynesty.dynesty

run_nlive
^^^^^^^^^
Integer or ``'min'``. Number of live points for dynesty to use. Should be at least greater than ``(ndim * (ndim + 1)) / 2``, where ``ndim`` is the number of fitted parameters. For shared fits, multiply the number of free parameters by the number of wavelength bins specified in Stage 4.

For convenience, this can be set to ``'min'`` to automatically use the minimum recommended value.

run_bound
^^^^^^^^^
The bounding method to use. Options are: ``['none', 'single', 'multi', 'balls', 'cubes']``

run_sample
^^^^^^^^^^
The sampling method to use. Options are: ``['auto', 'unif', 'rwalk', 'rstagger', 'slice', 'rslice', 'hslice']``

run_tol
^^^^^^^
Float. The convergence tolerance for the dynesty run. The run will stop when the estimated contribution of the remaining prior volume to the total evidence falls below this threshold.

dynesty_checkpoint
^^^^^^^^^^^^^^^^^^
Boolean. If ``True``, dynesty will periodically write checkpoint files while running. These files are intended for resuming interrupted long runs and should generally be resumed with the same dynesty version.

dynesty_resume
^^^^^^^^^^^^^^
Boolean. If ``True``, dynesty will resume from an existing checkpoint file instead of starting a fresh sampler. Set ``old_dynesty_checkpoint`` to the previous checkpoint file or to the parent folder that contains Eureka's standardized checkpoint file. The checkpoint should generally come from the same dynesty version.

dynesty_checkpoint_every
^^^^^^^^^^^^^^^^^^^^^^^^
Float or integer. Number of seconds between dynesty checkpoint writes. Defaults to ``600``.

old_dynesty_checkpoint
^^^^^^^^^^^^^^^^^^^^^^
String or ``None``. Previous dynesty checkpoint file or parent folder, relative to ``topdir``, used when ``dynesty_resume`` is ``True``. If this points to a folder, Eureka will look inside that folder for the standardized fitter/channel-specific checkpoint filename.

dynesty_maxiter
^^^^^^^^^^^^^^^
Integer or ``None``. Optional maximum number of dynesty iterations to run. Defaults to ``None``.

dynesty_maxcall
^^^^^^^^^^^^^^^
Integer or ``None``. Optional maximum number of likelihood calls for dynesty. Defaults to ``None``.

For normal science runs, it is strongly recommended leaving both ``dynesty_maxiter`` and ``dynesty_maxcall``
set to ``None`` so dynesty can run until its convergence criterion is satisfied. These parameters are
hard stop limits, and setting either one too low can stop the sampler before convergence, producing unreliable
posterior samples and evidence estimates. Finite values are mainly useful for debugging, smoke tests, benchmarking,
CI tests, or intentionally running only a partial fit.


Dynamic Nested Sampling Parameters
''''''''''''''''''''''''''''''''''
The following parameters control dynesty's **dynamic nested sampling** behavior. These are only used if ``run_dynamic`` is set to ``True``. Dynamic nested sampling adaptively allocates live points to focus more efficiently on the posterior distribution. More details are available in the dynesty documentation: https://dynesty.readthedocs.io/en/stable/dynamic.html

Dynamic nested sampling is typically preferred for complex or multimodal posteriors, as it adaptively allocates live points to focus more efficiently on the regions of interest.
It is generally more efficient for parameter estimation, especially when the posterior has sharp features or multiple peaks.
However, because it adds samples in batches based on runtime decisions, the estimated evidence (logZ) can vary more between runs.
Static nested sampling, on the other hand, uses a fixed number of live points from start to finish, which can make evidence estimates more stable and repeatable; this is particularly useful if you are comparing models using Bayes factors or need exact reproducibility.
If you are primarily focused on estimating parameters, dynamic sampling with a high ``run_pfrac`` (e.g., 0.8) is a good choice.
If you care most about comparing models based on their evidence, consider using static sampling or dynamic sampling with a lower ``run_pfrac`` (e.g., 0.1-0.3).

When ``run_dynamic = True``, dynesty uses ``run_nlive`` to set the number of live points in the initial exploratory phase. The parameters ``run_nlive_batch`` and ``run_pfrac`` then control the behavior of refinement batches. Other static parameters such as ``run_bound``, ``run_sample``, and ``run_tol`` still apply and should be set as usual.

run_dynamic
^^^^^^^^^^^
Boolean. If ``True``, dynesty will use its ``DynamicNestedSampler`` instead of ``NestedSampler``. Dynamic nested sampling is often more efficient for complex or multimodal posteriors, as it adaptively refines high-posterior regions. If ``False``, static nested sampling will be used with a fixed number of live points (``run_nlive``).

run_nlive_batch
^^^^^^^^^^^^^^^
Integer or ``'auto'``. The number of live points to allocate in each refinement batch during dynamic nested sampling. Controls how many new live points are used to zoom in on regions of high posterior probability.

Typical values range from one-half to equal the value of ``run_nlive``. For example, if ``run_nlive = 200``, a common value for ``run_nlive_batch`` would be 100-200.

If set to ``'auto'``, a safe default of ``max(25, run_nlive // 2)`` is used.

run_pfrac
^^^^^^^^^
Float between 0 and 1 (exclusive). The fraction of samples to draw from the posterior distribution versus the prior during refinement. A higher value prioritizes detailed posterior exploration, while a lower value improves evidence (logZ) estimation.

Use ``run_pfrac = 0.5`` for a balanced approach. Increase to ``0.7-0.9`` if you are primarily interested in posterior parameter estimation. If your goal is Bayesian model comparison, where precise estimation of the evidence (logZ) is important, consider lower values such as ``run_pfrac = 0.1-0.3``.


JAXNS Fitting Parameters
''''''''''''''''''''''''
Set ``fit_method [jaxns]`` to run JAX-based nested sampling. Install the
optional JAXNS dependencies from the repository root with
``python -m pip install -e '.[jaxns]'``. Every fitted EPF parameter needs
a proper ``U``, ``N``, ``LU``, or ``LN`` prior. JAXNS uses the same physical
truncations on normal priors as the other JAX fitters.

``jaxns_nlive`` sets the initial number of live points. ``None`` uses the
JAXNS default of 30 per free parameter. ``jaxns_remaining_evidence`` sets
the remaining-evidence fraction threshold and defaults to ``0.001``.
``jaxns_max_samples`` caps the number of nested samples, with ``None`` using
the JAXNS default. Reaching the cap before convergence stops the fit with an
error. ``jaxns_seed`` defaults to ``1``.

``jaxns_num_samples`` sets how many equally weighted posterior draws are
saved for Stage 6 and defaults to ``2000``. The HDF5 sample file also stores
the log evidence, its uncertainty, posterior effective sample size, and
number of likelihood evaluations as dataset attributes.

NUTS Fitting Parameters
'''''''''''''''''''''''
These settings apply to ``fit_method [nuts]``, which uses NumPyro's NUTS sampler.
See the `NumPyro NUTS documentation <https://num.pyro.ai/en/stable/mcmc.html>`_
for the sampler options.

nuts_init_fitter
^^^^^^^^^^^^^^^^
Run a MAP fit with ``lsq_jax`` or ``optimistix`` and start NUTS from its
result. Set to ``None`` to start from the EPF values. Defaults to ``None``.

run_nburn
^^^^^^^^^
Integer. Number of warmup iterations per chain for adapting the step size and
mass matrix. Warmup draws are excluded from the posterior samples.

run_nsteps
^^^^^^^^^^
Integer. Number of posterior draws per chain after warmup.

chains
^^^^^^
Integer. Number of independent chains. Defaults to 3. With ``ncpu=1``, Eureka!
runs the chains sequentially. With ``ncpu>1``, it requests parallel chains.

dense_mass
^^^^^^^^^^
Use ``False`` for a diagonal mass matrix (default) or ``True`` for a full one.
A list such as ``[('u1', 'u2')]`` estimates correlations within that block and
uses a diagonal matrix for the remaining parameters. Use the exact sampled
parameter names, including any channel suffixes.

nuts_regularize_mass_matrix
^^^^^^^^^^^^^^^^^^^^^^^^^^^
Boolean. NumPyro regularizes the mass matrix estimated during warmup by
default (``True``). If the log shows long or capped trajectories in a
well-identified fit with parameters on very different scales, try ``False``.
This can help the sampler adapt to very narrow posteriors. It can also make
adaptation less stable when the covariance estimate is poor. Compare
divergences, R-hat, and effective sample size across independent chains before
using the results.

Plotting and Diagnostics
''''''''''''''''''''''''

interp
^^^^^^
Boolean to determine whether the astrophysical model is interpolated when plotted. This is useful when there is uneven sampling in the observed data.

isplots_S5
^^^^^^^^^^
Sets how many plots should be saved when running Stage 5. A full description of these outputs is available here: :ref:`Stage 5 Output <s5-out>`

nbin_plot
^^^^^^^^^
The number of bins that should be used for figures 5104 and 5304. Defaults to 100.

hide_plots
^^^^^^^^^^
If True, plots will automatically be closed rather than popping up on the screen.


topdir + inputdir
'''''''''''''''''
The path to the directory containing the Stage 4 JWST data. Directories containing spaces should be enclosed in quotation marks.


topdir + inputdirlist
'''''''''''''''''''''
List of paths to the additional white lightcurve directories. topdir + inputdir contains the first white lightcurve, while this list contains additional lightcurves. Each item must be enclosed in quotation marks. Ensure there are brakets around the list.
For example, to simultaneously fit white light curves of WASP-39b from NIRSpec/G395H NRS1 & NRS2 and MIRI/LRS, you might set ``topdir`` to ``/home/User/Data/WASP-39b``, ``inputdir`` to ``NIRSpec/NRS1/Stage4_white/S4_2024-06-04_nirspec_fs_template_run1/``, and ``inputdirlist`` to ``['NIRSpec/NRS2/Stage4_white/S4_2024-06-04_nirspec_fs_template_run1/','MIRI/LRS/Stage4_white/S4_2024-06-04_miri_lrs_template_run1/']``.


topdir + outputdir
''''''''''''''''''
The path to the directory in which to output the Stage 5 JWST data and plots. Directories containing spaces should be enclosed in quotation marks.


Stage 5 Fit Parameters
----------------------

.. warning::
   The Stage 5 fit parameter file has the file extension ``.epf``, not ``.ecf``. These have different formats, and are not interchangeable.

This file describes the transit/eclipse and systematics parameters and their prior distributions. Each line describes a new parameter, with the following basic format:

``Name    Value    Free    PriorPar1    PriorPar2    PriorType``

``Name`` defines the specific parameter being fit for. When fitting for multiple channels simultaneously, you can add optionally add ``_ch#`` after the parameter (e.g., ``rprs``, ``rprs_ch1``, ``rprs_ch2``, etc.) to set channel-specific priors; if you don't manually set a different prior for each channel, the code will default to the prior for the 0th channel (e.g., ``rprs``).
Available fitting parameters are:

   - Transit and Eclipse Depth Parameters
      - ``rp`` or ``rprs`` - planet-to-star radius ratio, for all transit models.
      - ``a#`` and/or ``b#`` - nth harmonic amplitude (Harmonica only).  Add  ``a1`` to fit different morning/evening limbs.  Add ``b1`` to fit different north/south limbs.  Higher-order harmonics (up to ``n=3``) are also available.  We recommend starting with ``rp`` and ``a1`` as free parameters. See the `Harmonica documentation <https://harmonica.readthedocs.io/en/latest/views/transmission_strings.html#>`__ for a detailed description of transmission strings and the Fourier series used to parameterize them.
      - ``fp`` or ``fpfs`` - planet-to-star flux ratio, for the eclipse models.
      - ``rp2`` or ``rprs2`` - an additional planet-to-star radius ratio for use with the catwoman transit model to model transit limb-asymmetries.
      - ``phi`` - the angle (in degrees) of the line separating the semi-circles defined by ``rp`` and ``rp2`` in the catwoman transit model. If ``phi`` is set to 90 degrees (the parameter's default value), the ``rp`` is the trailing hemisphere and ``rp2`` is the leading hemisphere. If ``phi`` is set to 0, then ``rp`` is the northern hemisphere and ``rp2`` is the southern hemisphere.

      When fitting for multiple planets, add ``_pl#`` after the parameter (e.g., ``rprs``, ``rprs_pl1``, ``rprs_pl2``, etc.). This also applies to the planetaty orbital parameters below. Also be sure to set the ``num_planets`` parameter in your ECF (not EPF) to specify the number of planets being modelled simultaneously.
   - Orbital Parameters
      - ``per`` - orbital period (in days)
      - ``t0`` - transit time (in the same units as your input data - most likely BMJD_TDB)
      - ``time_offset`` - (optional), the absolute time offset of your time-series data (in days)
      - ``inc`` - orbital inclination (in degrees)

        - OR, ``b`` - projected planet-star separation at inferior conjunction in units of the stellar radius. For an eccentric orbit, ``b = (a/Rs)*cos(inc)*(1-ecc**2)/(1+ecc*sin(w))``.
      - ``a`` or ``ars`` - a/R*, the ratio of the semimajor axis to the stellar radius
      - ``ecc`` and ``w`` - orbital eccentricity (unitless) and argument of periapsis (degrees)

        - OR, ``ecosw`` and ``esinw`` - the signed components ``ecc*cos(w)`` and ``ecc*sin(w)``. Their squared sum must be below one for a bound orbit. Independent uniform component priors in the unit disk induce a radial density proportional to eccentricity. To specify independent uniform priors in eccentricity and argument of periapsis, use ``ecc`` and ``w`` directly.
      - ``t_secondary`` - (optional) time of secondary eclipse. If not provided, it is computed from ``t0``, ``per``, and the orbital eccentricity. With ``starry``, the transit remains at ``t0`` and each planet's emission (eclipse and phase variation) is shifted in time so that mid-eclipse occurs at ``t_secondary``; the eclipse duration still follows from the orbital parameters. The sinusoidal and quasi-Lambertian phase curves also use this eclipse time as their phase reference for eccentric orbits.
      - ``Rs`` - the host star's radius in units of solar radii.

         This parameter is recommended for batman_ecl and poet_ecl fits as it allows for a conversion of a/R* to physical units in order to account for light travel time.
         If not provided for batman_ecl fits, the finite speed of light will not be accounted for.
         Fits with the starry model **require** that ``Rs`` be provided as starry always uses physical units. This parameter should be set to ``fixed``
         unless you really want to marginalize over ``Rs``.
   - Sinusoidal Phase Curve Parameters
      The sinusoid_pc phase curve model for the standard numpy models allows for the inclusion of up to four sinusoids into a single phase curve. The theano-based differentiable functions allow for any number of sinusoids.

      - ``AmpCos1`` - Amplitude of the first cosine with one peak near eclipse (orbital phase 0.5). The units are in fractions of the eclipse depth.
      - ``AmpSin1`` - Amplitude of the first sine with one peak near quadrature at orbital phase 0.75. The units are in fractions of the eclipse depth.
      - ``AmpCos2`` - Amplitude of the second cosine with two peaks near eclipse (orbital phase 0.5) and transit (orbital phase 0). The units are in fractions of the eclipse depth.
      - ``AmpSin2`` - Amplitude of the second sine with two peaks near quadrature at orbital phases 0.25 and 0.75. The units are in fractions of the eclipse depth.
   - POET Phase Curve Parameters
      The poet_pc phase curve model allows for the inclusion of up to two sinusoids into a single phase curve, but allows for the inclusion of offsets, thus making it functionally identical to sinusoid_pc.

      - ``cos1_amp`` - Amplitude of the first cosine with period, per. The units are in fractions of the eclipse depth.
      - ``cos1_off`` - Offset (in degrees) of the first cosine, relative to the time of secondary eclipse.
      - ``cos2_amp`` - Amplitude of the second cosine with period, per/2. The units are in fractions of the eclipse depth.
      - ``cos2_off`` - Offset (in degrees) of the second cosine, relative to the time of secondary eclipse.
   - Quasi-Lambertian Phase Curve Parameters
      The quasilambert_pc phase curve model allows modelling of thermal phase variations of airless planets or reflected light due to aerosols. The phase function follows the formalism of `Agol+2007 <https://ui.adsabs.harvard.edu/abs/2007MNRAS.374.1271A/abstract>`__ and has the form ``np.abs(np.cos((phi+quasi_offset*np.pi/180)/2))**quasi_gamma``, where ``phi`` is the orbital phase in radians with a value of zero at mid-eclipse.

      - ``quasi_gamma`` - The exponential coefficient of the quasi-Lambertian phase function. A true Lambertian phase function is closely approximated with a value of 3.285.  A value below 2 produces unphysical results.
      - ``quasi_offset`` - Offset in degrees East (i.e., before eclipse) of the quasi-Lambertian phase function, relative to the time of secondary eclipse.
   - Starry Phase Curve and Eclipse Mapping Parameters
      The starry model allows for the modelling of an arbitrarily complex phase curve by fitting the phase curve using spherical harmonics terms for the planet's brightness map

      - You can use ``Yl_m`` - Spherical harmonic coefficients normalized by the Y0_0 term where ``l`` and ``m`` should be replaced with integers.

         ``l`` can be any integer greater than or equal to 1, and ``m`` can be any integer between ``-l`` to ``+l``.
         For example, the ``Y1_0`` term fits for the sub-stellar to anti-stellar brightness ratio (comparable to ``AmpCos1``),
         the ``Y1_1`` term fits for the East--West brightness ratio (comparable to ``-AmpSin1``),
         and the ``Y1_-1`` term fits for the North--South pole brightness ratio (undetectable using phase variations, but potentially detectable using eclipse mapping).
         The ``Y0_0`` term cannot be fit directly but is instead fit through the more observable ``fp`` term which is composed of the ``Y0_0`` term and the square of the ``rp`` term.
      - OR, you can use ``pixel#`` - Spherical harmonic coefficients converted into pixel space as described at https://starry.readthedocs.io/en/latest/notebooks/PixelSampling/; using pixel sampling can allow you to impose a physicality constraint that the planetary flux does not go negative anywhere.

         Replace the # with the pixel number (starting with just ``pixel`` for pixel #0).
         The number of pixels for any given fit is a function of the spherical harmonic order (set by ``ydeg`` in your ECF) as well as the oversampling factor (set by ``oversample`` in your ECF).
         In most cases, you will just want to set the same prior for all pixels, regardless of the spherical harmonic order or oversampling factor;
         the simplest way to do this is to just set a prior for the ``pixel`` parameter in your EPF which will then automatically be copied to all other pixels not specified in your EPF.
         Since the numerical values of the pixels are normalized to give the eclipse depth specified by ``fp``, it is recommended to impose a uniform prior spanning the range 0--1 for all pixels.
   - Limb Darkening Parameters
      - ``limb_dark`` - The limb darkening model to be used.

         Options are: ``['uniform', 'linear', 'quadratic', 'kipping2013', 'squareroot', 'logarithmic', 'exponential', '4-parameter']``.
         ``uniform`` limb-darkening has no parameters, ``linear`` has a single parameter ``u1``,
         ``quadratic``, ``kipping2013``, ``squareroot``, ``logarithmic``, and ``exponential`` have two parameters ``u1, u2``,
         and ``4-parameter`` has four parameters ``u1, u2, u3, u4``.
   - Stellar Variability Parameters, Flares
      - ``lor_amp``, ``lor_amp_lhs``, ``lor_amp_rhs`` - The amplitude of the Lorentzian.  For a single basline/amplitude, use ``lor_amp``.  For different baselines/amplitudes, use ``lor_amp_lhs`` and ``lor_amp_rhs`` for the left and right hand sides, respectively.
      - ``lor_hwhm``, ``lor_hwhm_lhs``, ``lor_hwhm_rhs`` - The half-width at half maximum.  For a symmetric Lorentzian, use ``lor_hwhm``.  For an asymmetric Lorentzian, use ``lor_hwhm_lhs`` and ``lor_hwhm_rhs`` for the left and right hand sides, respectively.
      - ``lor_t0`` - The midpoint of the Lorentzian.
      - ``lor_power`` - The exponent, ``p``, in a modified Lorentzian with functional form, ``1/(1+x^p)``.  The default is 2, representing a standard Lorentzian.

         The symmetric Lorentzian model uses ``lorentzian = 1 + lor_amp/(1 + x**lor_power)``, where ``x = abs(time-lor_t0)/lor_hwhm``.
         For fits made before v1.5, halve the symmetric ``lor_hwhm`` starting value and prior parameters to retain the same width in time. For a log-uniform prior, subtract ``ln(2)`` from the log bounds.
   - Stellar Variability Parameters, Quasi-Periodic Pulsations
      - ``osc_amp`` - The initial amplitude of the sinusoidal function.
      - ``osc_amp_decay`` - The rate of amplitude damping.
      - ``osc_per`` - The initial period of the sinusoidal function.
      - ``osc_per_decay`` - The rate of period damping.
      - ``osc_t0`` - The start time of the oscillations.  The models returns unity flux for all times before ``osc_t0``.
      - ``osc_t1`` - This offset determined the start phase of the sinusoidal function.

         The time-dependent amplitude and period are defined as follows: ``amp = osc_amp * np.exp(-osc_amp_decay * (time - osc_t0))`` and ``per = osc_per * np.exp(-osc_per_decay * (time - osc_t0))``.  The damped oscillator model is then defined as: ``osc = 1 + amp * np.sin(2 * np.pi * (time - osc_t1) / per)``.  Note that ``osc[time < osc_t0] = 1``.

   - Star Spot Parameters (using fleck_tr or starry)
      - ``spotstari`` - The stellar inclination in degrees. Only matters when the star is rotating so that spots move appropriately relative to the planet, do not need to set unless you're accounting for stellar rotation (fleck slow mode, see ``spotrot`` below), then place priors based on inclination measurements of the stellar inclination. Recommend using fast mode if this is not known! If running multwhite or shared fits, this should be set to 'shared'.
      - ``spotrot`` - The stellar rotation rate in days. For fleck, only assign if you'd like to run in slow mode! (In slow mode the star rotates and spots move appropriately. Otherwise, Eureka! will use fleck's fast mode which assumes the stellar rotation is >> transit time and spots are stationary). If running multwhite or shared fits, this should be set to 'shared'.
      - ``spotcon#`` - The spot contrast ratio. Fleck only supports a single contrast ratio that is used for all spots, but for starry assign one value per spot. Replace the # with the spot number (starting with nothing (just ``spotcon``) for spot #0, and then ``spotcon1`` for the next spot)
      - ``spotrad#`` - The spot radius relative to the star. Replace the # with the spot number (starting with nothing (just ``spotrad``) for spot #0, and then ``spotrad1`` for the next spot)
      - ``spotlat#`` - The spot latitude in degrees. 0 is the center of the star (at time=0 if you have set the ``spotrot`` parameter). Replace the # with the spot number (starting with nothing (just ``spotlat``) for spot #0, and then ``spotlat1`` for the next spot)
      - ``spotlon#`` - The spot longitude in degrees. 0 is the center of the star (at time=0 if you have set the ``spotrot`` parameter). Replace the # with the spot number (starting with nothing (just ``spotlon``) for spot #0, and then ``spotlon1`` for the next spot)

      Starry specific parameters:
      - ``spotnpts`` - The number of points used to project each spot onto the star map (default 300). The degree of the star map is set by ``ydeg`` in the ECF; ~30 is needed to appropriately model a spot.

   - Systematics Parameters. Depends on the model specified in the Stage 5 ECF.
      - ``c0--c9`` - Coefficients for 0th to 9th order polynomials.

         The polynomial coefficients are numbered as increasing powers (i.e. ``c0`` a constant, ``c1`` linear, etc.).
         The x-values of the polynomial are the time with respect to the mean of the time of the lightcurve time array.
         Polynomial fits should include at least ``c0`` for usable results.
      - ``r0--r1`` and ``r2--r3`` - Coefficients for the first and second exponential ramp models.

         The exponential ramp model is defined as follows: ``r0*np.exp(-r1*time_local) + r2*np.exp(-r3*time_local) + 1``,
         where ``r0--r1`` describe the first ramp, and ``r2--r3`` the second. ``time_local`` is the time relative to the first frame of the dataset.
         If you only want to fit a single ramp, you can omit ``r2--r3`` or set them as fixed to ``0``.

      - ``h0--h5`` - Coefficients for the HST exponential + polynomial ramp model.

         The HST ramp model is defined as follows: ``1 + h0*np.exp(-h1*time_batch) + h2*time_batch + h3*time_batch**2``,
         where ``h0--h1`` describe the exponential ramp per HST orbit, ``h2--h3`` describe the polynomial (up to order two) per HST orbit, ``h4`` is the orbital period of HST (in the same time units as the data, usually days), and ``h5`` is the time offset when computing ``time_batch``.  A good starting point for ``h4`` is 0.066422 days and ``h5`` is 0.03 days.  ``time_batch = (time_local-h5) % h4``.
         If you want to fit a linear trend in time, you can omit ``h3`` or fix it to ``0``.

      - ``step0`` and ``steptime0`` - The step size and time for the first step function (useful for removing mirror segment tilt events).

         For additional steps, simply increment the integer at the end (e.g. ``step1`` and ``steptime1``).  The change in flux is relative to the flux from the previous step.
         Specify each ``steptime#`` on the Stage 5 light curve time axis after subtracting ``time_offset``. To migrate values from before v1.5, add the first integration's time on that axis to each old step time and the location of its prior. For multi-visit white-light fits, use each visit's own first integration time and specify visit-specific parameters if needed.
      - ``xpos`` - Coefficient for linear decorrelation against drift/jitter in the x direction (spectral direction for spectroscopy data).
      - ``xwidth`` - Coefficient for linear decorrelation against changes in the PSF width in the x direction (cross-correlation width in the spectral direction for spectroscopy data).
      - ``ypos`` - Coefficient for linear decorrelation against drift/jitter in the y direction (spatial direction for spectroscopy data).
      - ``ywidth`` - Coefficient for linear decorrelation against changes in the PSF width in the y direction (spatial direction for spectroscopy data).

      - ``cm1`` and ``cm2`` - Coefficients for the 1st and 2nd order common-mode systematics.

         The common-mode systematics model is defined as follows: ``1 + cm1*cm_flux + cm2*cm_flux**2``, where ``cm1`` and ``cm2`` are common-mode amplitude parameters and ``cm_flux`` represents the common-mode flux variations.  The ``cm_flux`` array is read in from ``common_mode_file`` (generated from a Stage 5 white light curve fit) and uses mean-subtracted values from the ECSV parameter name ``common_mode_name`` (e.g., ``GP`` or ``residuals``).

      - ``A`` and ``m`` - ``A`` is the natural logarithm of the GP variance.
         The interpretation of ``m`` depends on the kernel and backend. For
         ``Matern32``, the length scale is ``exp(m)`` with celerite2 and
         ``exp(2*m)`` with tinygp.

         Significant care should be used when specifying the priors on these parameters as an excessively flexible GP model may end up competing with your astrophysical model.
         That said, there are no hard and fast rules about what your priors should be, and you will need to experiment to find what works best.
         If there are multiple kernels that are being added, the second kernel's parameters will be ``A1`` and ``m1``, and so on.

      - ``Q`` - The positive, linear quality factor for the ``SHO`` kernel.
         Use it alongside ``A`` and ``m``. In both celerite2 and tinygp,
         the undamped angular frequency is ``sqrt(3)*exp(-m)`` and the
         undamped period is ``2*pi*exp(m)/sqrt(3)``, in the units of the GP
         time coordinates. At critical damping (``Q = 0.5``), the
         covariance has the Matérn-3/2 form with length scale ``exp(m)``.
         To initialize ``SHO`` from a tinygp ``Matern32`` fit at this
         limit, use twice the fitted ``m`` and the same ``A``. For a
         discussion of quality factors, see
         `Foreman-Mackey et al. (2017), Section 3 <https://arxiv.org/abs/1703.09710>`_.

   - White Noise Parameters - options are ``scatter_mult`` for a multiplier to the expected noise from Stage 3 (recommended), or ``scatter_ppm`` to directly fit the noise level in ppm.



``Free`` determines whether the parameter is ``fixed``, ``free``, ``white_fixed``, ``white_free``, ``independent``, or ``shared``.
``fixed`` parameters are fixed in the fitting routine and not fit for.
``free`` parameters are fit for according to the specified prior distribution, independently for each wavelength channel.
``white_fixed`` and ``white_free`` parameters are first fit using ``free`` on the white-light light curve to update the prior for the parameter, and then treated as ``fixed`` or ``free`` (respectively) for the spectral fits.
``shared`` parameters are fit for according to the specified prior distribution, but are common to all wavelength channels.
``independent`` variables set auxiliary functions needed for the fitting routines.



The ``PriorType`` can be U (Uniform), LU (Log Uniform), N (Normal), or LN (Log Normal). If U, then ``PriorPar1`` and ``PriorPar2`` are the lower and upper limits of the prior distribution. If LU, then ``PriorPar1`` and ``PriorPar2`` are the natural logarithms of the lower and upper limits. If N, then ``PriorPar1`` is the mean and ``PriorPar2`` is the standard deviation of the Gaussian prior. If LN, then ``PriorPar1`` and ``PriorPar2`` are the mean and standard deviation of the natural logarithm of the parameter, which must be positive. All fitters accept these four prior types. The ``lsq_jax``, ``optimistix``, ``nuts``, and ``jaxns`` fitters additionally truncate normal priors to the physical range of some parameters (e.g., ``ecc`` to [0, 1] and ``inc`` to at most 90 degrees).

Here's an example fit parameter file:


.. include:: ../media/S5_fit_par_template.epf
   :literal:

And here's the companion fit parameter file for the JAX template:

.. include:: ../media/S5_fit_par_jax_template.epf
   :literal:


Stage 6
-------

.. include:: ../media/S6_template.ecf
   :literal:

allapers
''''''''
Boolean to determine whether Stage 6 is run on all the apertures considered in Stage 5. If
False, will just use the most recent output in the input directory.
When ``allapers`` is ``True``, ``inputdir`` can include glob-style patterns to restrict which previous-stage aperture/background folders are processed. For example, setting ``inputdir`` to ``Stage5/S5_*_run*/ap5_bg*`` and ``allapers`` to ``True`` runs Stage 6 for aperture 5 over all matching background settings.

y_params
''''''''
The parameter to use when plotting and saving the output table. To plot the transmission spectrum,
the value can be 'rp' or 'rp^2'. To plot the dayside emission spectrum, the value must be fp. To plot
the spectral dependence of any other parameters, simply enter their name as formatted in your EPF.
For convenience, it is also possible to plot '1/r1' and '1/r4' to visualize the exonential ramp
timescales. It is also possible to plot
'fn' (the nightside flux from a sinusoidal phase curve),
'pc_offset' (the sinusoidal offset of the phase curve),
'pc_amp' (the sinusoidal amplitude of the phase curve),
'offset_order1' or 'offset_order2' (the first or second order sinusoidal offset of the phase curve),
'amp_order1' or 'amp_order2' (the first or second order sinusoidal amplitude of the phase curve), and
'morning_limb' or 'evening_limb' (the Harmonica transmission spectrum for the morning or evening limb).
y_params can also be formatted as a list to make many different plots. A "cleaned" version
of y_params will be used in the filenames of the figures and save files relevant for that y_param
(e.g. '1/r1' would not work in a filename, so it becomes '1-r1').

y_labels
''''''''
The formatted string you want on the label of the y-axis. Set to None to use the default formatting
which has been nicely formatted in LaTeX for most y_params. If y_params is a list, then y_labels must
also be a list unless you want the same value applied to all y_params.

y_label_units
'''''''''''''
The formatted string for the units you want on the label of the y-axis. For example '(ppm)', '(seconds)',
or '(days$^{-1})$'. Set to None to automatically add any implied units from y_scalar
(e.g. ppm if y_scalar=1e6), or set to '' to force no units. If y_params is a list, then y_label_units
must also be a list unless you want the same value applied to all y_params.

y_scalar
''''''''
This parameter can be used to rescale the y-axis. If set to 100, the y-axis will be in units of
percent. If set to 1e6, the y-axis will be in units of ppm. If set to any other value other than
1, 100, 1e6, then the y-axis will simply be multiplied by that value and the scalar will be noted
in the y-axis label. If y_params is a list, then y_scalar must also be a list unless you want the
same value applied to all y_params. Default is ``1``.

x_unit
''''''
The x-unit to use in the plot. This can be any unit included in astropy.units.spectral
(e.g. um, nm, Hz, etc.) but cannot include wavenumber units.

pc_nstep
''''''''
The number of time steps used to sample the phase variation when computing the phase curve amplitude and offset.  Defaults to 1000.

pc_stepsize
'''''''''''
Stage 6 derives phase observables from the unocculted model evaluated for each posterior draw. The nightside flux is evaluated at the reference transit time. For starry maps, phase offsets are measured in degrees of elapsed orbital period before eclipse. Derived uncertainties are reported in lower, upper order. Columns labeled three-sigma upper limits use the one-sided Gaussian probability at three sigma (approximately 99.865%).

Computing uncertainties on the phase curve amplitude and offset can be slow; however, thinning the number of MCMC samples will speed up the calculation.  Increasing ``pc_stepsize`` to larger integer values will steadily decrease the computation time at the cost of accuracy.  Defaults to 50.  Use 1 for no thinning.

strings_stepsize
''''''''''''''''
Same as ``pc_stepsize`` but applied to the Harmonica strings morning/evening limb calculation.  Defaults to 50.  Use 1 for no thinning.

strings_angle
'''''''''''''
Harmonica strings angle (in degrees) to include in morning/evening limb calculation. As shown in the figure below, the default angle of 60 degrees will span 0+/-30 degrees for the morning limb and 180+/-30 degrees for the evening limb.

.. image:: ../media/HarmonicaStringAngle_60.png

ncols
'''''
The number of columns you want in your LaTeX formatted tables. Defaults to 4.

star_Rad
''''''''
The stellar radius. Used to compute the scale height if y_unit is transmission type and
isplots_S6>=3.

planet_Teq
''''''''''
The planet's zero-albedo, complete redistribution equlibrium temperature in Kelvin. Used to
compute the scale height if y_unit is transmission type and isplots_S6>=3.

planet_Mass
'''''''''''
The planet's mass in units of Jupiter masses. Used to compute the scale height if y_unit
is transmission type and isplots_S6>=3.

planet_Rad
''''''''''
The planet's radius in units of Jupiter radii. Set to None to use the average fitted radius.
Used to compute the scale height if y_unit is transmission type and isplots_S6>=3.

planet_mu
'''''''''
The mean molecular mass of the atmosphere (in atomic mass units).
Used to compute the scale height if y_unit is transmission type and isplots_S6>=3.

planet_R0
'''''''''
The reference radius (in Jupiter radii) for the scale height measurement. Set to None to
use the mean fitted radius. Used to compute the scale height if y_unit is transmission
type and isplots_S6>=3.

isplots_S6
''''''''''
Sets how many plots should be saved when running Stage 6. A full description of these
outputs is available here: :ref:`Stage 6 Output <s6-out>`.

hide_plots
''''''''''
If True, plots will automatically be closed rather than popping up on the screen.

topdir + inputdir
'''''''''''''''''
The path to the directory containing the Stage 5 JWST data. Directories containing spaces should be enclosed in quotation marks.

topdir + outputdir
''''''''''''''''''
The path to the directory in which to output the Stage 6 JWST data and plots. Directories containing spaces should be enclosed in quotation marks.

topdir + model_spectrum
'''''''''''''''''''''''
The path to a model spectrum to plot underneath the observations to show how the fitted results
compare to the input model for simulated observations or how the fitted results compare to a
retrieved model for real observations. Set to None if no model should be plotted.
The file should have column 1 as the wavelength and column 2 should contain the transmission
or emission spectrum. Any headers must be preceded by a #. Directories containing spaces should be enclosed in quotation marks.

model_x_unit
''''''''''''
The x-unit of the model. This can be any unit included in astropy.units.spectral
(e.g. um, nm, Hz, etc.) but cannot include wavenumber units.

model_y_param
'''''''''''''
The y-unit of the model. Follow the same format as y_params. If desired, can be
rp if y_params is rp^2, or vice-versa. Only one model model_y_param can be provided,
but if y_params is a list then the code will only use model_y_param on the relevant
plots (e.g. if model_y_param=rp, then the model would only be shown where y_params
is rp or rp^2).

model_y_scalar
''''''''''''''
Indicate whether model y-values have already been scaled (e.g. write 1e6 if
model_spectrum is already in ppm).

model_zorder
''''''''''''
The zorder of the model on the plot (0 for beneath the data, 1 for above the data).

model_delimiter
'''''''''''''''
Delimiter between columns. Typical options: None (for whitespace), ',' for comma.

wave_units
''''''''''
Units used when writing wavelength values in the Stage 6 outputs. Default is ``'microns'``.

time_units
''''''''''
Time units or time scale used when writing time values in the Stage 6 outputs. The default is ``BMJD_TDB``.
