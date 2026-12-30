"""Focused tests of Stage 6 unit conversions, uncertainties, and tables."""
from types import SimpleNamespace

import numpy as np
import pytest
from astropy import units

from eureka.lib import astropytable
from eureka.S6_planet_spectra import plots_s6, s6_spectra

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


@pytest.mark.parametrize('x_unit', ['um', 'nm', 'Hz'])
def test_latex_table_scales_uncertainties(tmp_path, x_unit):
    """The LaTeX uncertainties should have the same scaling as the values."""
    filename = str(tmp_path/'S6_Table_Save.txt')
    astropytable.savetable_S6(filename, 'rp^2', np.array([1.5]),
                              np.array([0.5]), np.array([0.0123]),
                              np.array([[41e-6], [57e-6]]))
    meta = _meta(tab_filename_s6=filename, x_unit=getattr(units, x_unit))
    s6_spectra.transit_latex_table(meta, LOG)
    with open(meta.tab_filename_s6_latex) as file:
        table = file.read()
    assert '1.50 & 12300^{+57}_{-41}\\\\' in table
    assert table.count('$') % 2 == 0


def test_plot_spectrum_shows_model_for_descending_frequency_axis(tmp_path):
    """Model selection should work when x decreases (e.g. frequency units)."""
    import matplotlib.pyplot as plt
    (tmp_path / 'figs').mkdir()
    meta = _meta(
        wavelengths=np.array([250.0, 150.0]),
        wave_errs=np.array([25.0, 25.0]),
        spectrum_median=np.array([0.01, 0.012]),
        spectrum_err=np.array([[1e-4, 1e-4], [1e-4, 1e-4]]),
        model_zorder=1, isplots_S6=1, hide_plots=True, testing_S6=True,
        outputdir=f'{tmp_path}/', eventlabel='syn', expand=1, spec_hw=3,
        bg_hw=6, y_param_basic='rp^2', y_label='Depth',
        y_label_unit=' (ppm)', model_y_param='rp^2',
    )
    model_x = np.array([260.0, 200.0, 140.0])
    model_y = np.array([1e4, 1.1e4, 1.2e4])
    plt.close('all')
    plots_s6.plot_spectrum(meta, model_x, model_y, 1e6, 'Depth',
                           'Frequency (THz)')
    ax = plt.gcf().axes[0]
    red_lines = [line for line in ax.lines if line.get_color() == 'r']
    assert len(red_lines) >= 1
    assert len(red_lines[0].get_xdata()) == 3
    plt.close('all')


def test_convert_shared_light_curves_keeps_channels_separate(tmp_path):
    """A shared fit table holds all channels one after the other."""
    nint, meta = 5, _meta(
        sharedp=True, multwhite=False, nspecchan=2, nints=np.array([5, 5]),
        wavelengths=np.array([1.25, 1.75]), expand=1, spec_hw=3, bg_hw=6,
        eventlabel='x', inputdir=f'{tmp_path}/', outputdir=f'{tmp_path}/',
        wave_units='microns', time_units='BMJD_TDB')
    time = np.arange(nint)*1.
    flux = np.arange(2*nint)*1.
    models = np.array([['polynomial', flux]], dtype=object)
    astropytable.savetable_S5(
        f'{tmp_path}/S5_x_ap3_bg6_Table_Save_shared.txt', meta, time,
        meta.wavelengths, np.full(2, 0.25), flux, flux, flux, models, flux,
        flux)
    _, lc = s6_spectra.convert_s5_LC(meta, LOG)
    np.testing.assert_array_equal(lc.lcdata.values, flux.reshape(2, nint))
    np.testing.assert_array_equal(lc.time.values, time)
    np.testing.assert_array_equal(lc.wavelength.values, [1.25, 1.75])


@pytest.mark.parametrize('scalar, stored', [(1, 0.01), (1e6, 1e4)])
def test_load_model_removes_existing_scaling(tmp_path, scalar, stored):
    """A model in ppm should match the same model without scaling."""
    np.savetxt(tmp_path/'model.txt', [[1., stored], [2., stored]])
    meta = _meta(topdir=str(tmp_path), model_spectrum='model.txt',
                 model_delimiter=None, model_x_unit='um', model_y_param='rp^2',
                 model_y_scalar=scalar)
    x, y = s6_spectra.load_model(meta, LOG, units.THz)
    np.testing.assert_allclose(y, 1e4)
    np.testing.assert_allclose(x, [299.792458, 149.896229])


def test_timescale_uncertainties_are_not_swapped():
    """The lower error of 1/r should come from the upper error of r."""
    meta = SimpleNamespace(spectrum_median=np.array([2.]),
                           spectrum_err=np.array([[0.5], [2.]]))
    meta = s6_spectra.compute_timescale(meta)
    np.testing.assert_allclose(meta.spectrum_median, 0.5)
    np.testing.assert_allclose(meta.spectrum_err, [[0.25], [1/1.5-0.5]])


def test_scale_height_does_not_change_reference_radius():
    """Repeated calls should return the same reference radius."""
    meta = _meta(planet_Rad=1., planet_R0=1., star_Rad=1., planet_Mass=1.,
                 planet_Teq=1000., planet_mu=2.3)
    first = s6_spectra.compute_scale_height(meta, LOG)
    second = s6_spectra.compute_scale_height(meta, LOG)
    assert first == second
    assert first[1] == pytest.approx(0.10276, rel=1e-3)
    assert meta.planet_R0 == 1.
