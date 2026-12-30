"""Focused tests of Stage 6 unit conversions, uncertainties, and tables."""
from types import SimpleNamespace

import numpy as np
from astropy import units

from eureka.lib import astropytable
from eureka.S6_planet_spectra import s6_spectra

LOG = SimpleNamespace(writelog=lambda *args, **kwargs: None)


def _meta(**kwargs):
    """Set the minimal Stage 6 metadata for one channel."""
    values = dict(planetNumber=0, channelNumber=0, nspecchan=1, sharedp=False,
                  run_dynamic=False, run_myfuncs=['sinusoid_pc'],
                  force_positivity=False, upper_limits=False, ncols=1,
                  y_param='rp^2', y_param_basic='rp^2', y_scalar=1e6,
                  y_label_unit=' (ppm)', x_unit=units.um)
    values.update(kwargs)
    return SimpleNamespace(**values)


def test_latex_table_scales_uncertainties(tmp_path):
    """The LaTeX uncertainties should have the same scaling as the values."""
    filename = str(tmp_path/'S6_Table_Save.txt')
    astropytable.savetable_S6(filename, 'rp^2', np.array([1.5]),
                              np.array([0.5]), np.array([0.0123]),
                              np.array([[41e-6], [57e-6]]))
    meta = _meta(tab_filename_s6=filename, x_unit=units.um)
    s6_spectra.transit_latex_table(meta, LOG)
    with open(meta.tab_filename_s6_latex) as file:
        table = file.read()
    assert '1.50 & 12300^{+57}_{-41}\\\\' in table
    assert table.count('$') % 2 == 0
