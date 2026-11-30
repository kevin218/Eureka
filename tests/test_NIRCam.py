import os
import sys
import time as time_pkg
from importlib import reload
from pathlib import Path

import numpy as np

sys.path.insert(0, '..'+os.sep+'src'+os.sep)

from eureka.lib.readECF import MetaClass
from eureka.lib.util import COMMON_IMPORTS, pathdirectory
from eureka.S3_data_reduction import s3_reduce as s3
from eureka.S4_generate_lightcurves import s4_genLC as s4
from eureka.S5_lightcurve_fitting import s5_fit as s5
from eureka.S6_planet_spectra import s6_spectra as s6

try:
    import harmonica  # noqa: F401
    harmonica_installed = True
except ModuleNotFoundError:
    harmonica_installed = False


def test_NIRCam(capsys, keep_s3_output, keep_s4_output):
    with capsys.disabled():
        # is able to display any message without failing a test
        # useful to leave messages for future users who run the tests
        print("\n\nIMPORTANT: Make sure that any changes to the ecf files "
              "are\nincluded in demo ecf files and documentation "
              "(docs/source/ecf.rst).")
        print("\nNIRCam S3-6 test: ", end='', flush=True)

    # explicitly define meta variables to be able to run
    # pathdirectory fn locally
    meta = MetaClass()
    meta.eventlabel = 'NIRCam'
    meta.datetime = time_pkg.strftime('%Y-%m-%d')
    meta.topdir = f'..{os.sep}tests'
    ecf_path = f'.{os.sep}NIRCam_ecfs{os.sep}'

    reload(s3)
    reload(s4)
    reload(s5)
    reload(s6)

    s3_spec, s3_meta = s3.reduce(meta.eventlabel, ecf_path=ecf_path)
    s4_spec, s4_lc, s4_meta = s4.genlc(meta.eventlabel, ecf_path=ecf_path,
                                       s3_meta=s3_meta)
    s5_meta = s5.fitlc(meta.eventlabel, ecf_path=ecf_path, s4_meta=s4_meta)
    s6_meta, s6_lc = s6.plot_spectra(meta.eventlabel, ecf_path=ecf_path,
                                     s5_meta=s5_meta)

    # run assertions for S3
    meta.outputdir_raw = (f'data{os.sep}JWST-Sim{os.sep}NIRCam{os.sep}'
                          f'Stage3{os.sep}')
    name = pathdirectory(meta, 'S3', s3_meta.run_s3, ap=8, bg=12,
                         old_datetime=s3_meta.datetime)
    assert os.path.exists(name)
    assert os.path.exists(name+os.sep+'figs')
    assert s3_meta.ff_outlier
    # This ECF subtracts the background row by row before trimming.
    s3_log = Path(s3_meta.s3_logname).read_text()
    assert 'Performing RxR background subtraction' in s3_log
    assert 'Skipping background subtraction' in s3_log

    s3_cites = np.union1d(COMMON_IMPORTS[2], ["nircam"])
    assert np.array_equal(s3_meta.citations, s3_cites)

    # run assertions for S4
    meta.outputdir_raw = (f'data{os.sep}JWST-Sim{os.sep}NIRCam{os.sep}'
                          f'Stage4{os.sep}')
    name = pathdirectory(meta, 'S4', s4_meta.run_s4, ap=8, bg=12,
                         old_datetime=s4_meta.datetime)
    assert os.path.exists(name)
    assert os.path.exists(name+os.sep+'figs')

    s4_cites = np.union1d(s3_cites, COMMON_IMPORTS[3])
    assert np.array_equal(s4_meta.citations, s4_cites)

    # run assertions for S5
    meta.outputdir_raw = (f'data{os.sep}JWST-Sim{os.sep}NIRCam{os.sep}'
                          f'Stage5{os.sep}')
    name = pathdirectory(meta, 'S5', s5_meta.run_s5, ap=8, bg=12,
                         old_datetime=s5_meta.datetime)
    assert os.path.exists(name)
    assert os.path.exists(name+os.sep+'figs')

    s5_cites = np.union1d(s4_cites, COMMON_IMPORTS[4] +
                          ["emcee", "dynesty", "batman", "celerite"])
    assert np.array_equal(s5_meta.citations, s5_cites)

    # run assertions for S6
    meta.outputdir_raw = (f'data{os.sep}JWST-Sim{os.sep}NIRCam{os.sep}'
                          f'Stage6{os.sep}')
    name = pathdirectory(meta, 'S6', s6_meta.run_s6, ap=8, bg=12,
                         old_datetime=s6_meta.datetime)
    assert os.path.exists(name)
    assert os.path.exists(name+os.sep+'figs')

    s6_cites = np.union1d(s5_cites, COMMON_IMPORTS[5])
    assert np.array_equal(s6_meta.citations, s6_cites)

    # Rerun Stages 5 and 6 using POET
    # remove Stage 5 and 6 temporary files
    os.system(f"rm -r data{os.sep}JWST-Sim{os.sep}NIRCam{os.sep}Stage5")
    os.system(f"rm -r data{os.sep}JWST-Sim{os.sep}NIRCam{os.sep}Stage6")

    ecf_path = f'.{os.sep}NIRCam_ecfs{os.sep}POET{os.sep}'
    s5_meta = s5.fitlc(meta.eventlabel, ecf_path=ecf_path, s4_meta=None)
    s6_meta, s6_lc = s6.plot_spectra(meta.eventlabel, ecf_path=ecf_path,
                                     s5_meta=s5_meta)

    # run assertions for S5
    meta.outputdir_raw = (f'data{os.sep}JWST-Sim{os.sep}NIRCam{os.sep}'
                          f'Stage5{os.sep}')
    name = pathdirectory(meta, 'S5', s5_meta.run_s5, ap=8, bg=12,
                         old_datetime=s5_meta.datetime)
    assert os.path.exists(name)
    assert os.path.exists(name+os.sep+'figs')

    # run assertions for S6
    meta.outputdir_raw = (f'data{os.sep}JWST-Sim{os.sep}NIRCam{os.sep}'
                          f'Stage6{os.sep}')
    name = pathdirectory(meta, 'S6', s6_meta.run_s6, ap=8, bg=12,
                         old_datetime=s6_meta.datetime)
    assert os.path.exists(name)
    assert os.path.exists(name+os.sep+'figs')

    # Rerun Stages 5 and 6 using Harmonica
    if harmonica_installed:
        # remove Stage 5 and 6 temporary files
        os.system(f"rm -r data{os.sep}JWST-Sim{os.sep}NIRCam{os.sep}Stage5")
        os.system(f"rm -r data{os.sep}JWST-Sim{os.sep}NIRCam{os.sep}Stage6")

        ecf_path = f'.{os.sep}NIRCam_ecfs{os.sep}Harmonica{os.sep}'
        s5_meta = s5.fitlc(meta.eventlabel, ecf_path=ecf_path, s4_meta=None)
        s6_meta, s6_lc = s6.plot_spectra(meta.eventlabel, ecf_path=ecf_path,
                                         s5_meta=s5_meta)

        # run assertions for S5
        meta.outputdir_raw = (f'data{os.sep}JWST-Sim{os.sep}NIRCam{os.sep}'
                              f'Stage5{os.sep}')
        name = pathdirectory(meta, 'S5', s5_meta.run_s5, ap=8, bg=12,
                             old_datetime=s5_meta.datetime)
        assert os.path.exists(name)
        assert os.path.exists(name+os.sep+'figs')

        # run assertions for S6
        meta.outputdir_raw = (f'data{os.sep}JWST-Sim{os.sep}NIRCam{os.sep}'
                              f'Stage6{os.sep}')
        name = pathdirectory(meta, 'S6', s6_meta.run_s6, ap=8, bg=12,
                             old_datetime=s6_meta.datetime)
        assert os.path.exists(name)
        assert os.path.exists(name+os.sep+'figs')

    # remove temporary files
    if not keep_s3_output:
        os.system(f"rm -r data{os.sep}JWST-Sim{os.sep}NIRCam{os.sep}Stage3")
    if not keep_s4_output:
        os.system(f"rm -r data{os.sep}JWST-Sim{os.sep}NIRCam{os.sep}Stage4")
    os.system(f"rm -r data{os.sep}JWST-Sim{os.sep}NIRCam{os.sep}Stage5")
    os.system(f"rm -r data{os.sep}JWST-Sim{os.sep}NIRCam{os.sep}Stage6")
