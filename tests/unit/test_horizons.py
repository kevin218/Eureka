from io import BytesIO
from urllib.parse import parse_qs, urlparse

import numpy as np
import pytest
from scipy.constants import c

from eureka.lib import suntimecorr


def _vector_table():
    rows = ''.join(f'{jd:.1f} = A.D. UTC\n X ={1000 * i} Y =0 Z =0\n'
                   for i, jd in enumerate([2456705.0, 2456705.1, 2456705.2,
                                           2456705.3]))
    return f'JDUT\n$$SOE\n{rows}$$EOE\n'


def test_horizons_correction_accepts_exact_endpoints(tmp_path):
    path = tmp_path / 'hst.vec'
    path.write_text(_vector_table())
    times = np.array([[2456705.3, 2456705.0], [2456705.2, 2456705.1]])

    correction = suntimecorr.suntimecorr(0, 0, times, path)

    expected = 1e6 / c * np.array([[3, 0], [2, 1]])
    np.testing.assert_allclose(correction, expected, atol=1e-15)


@pytest.mark.parametrize('time', [2456704.9, 2456705.4])
def test_horizons_correction_rejects_times_outside_table(tmp_path, time):
    path = tmp_path / 'hst.vec'
    path.write_text(_vector_table())

    with pytest.raises(ValueError, match='covers JD .* require JD'):
        suntimecorr.suntimecorr(0, 0, [time], path)


def test_hst_download_caches_utc_vectors(tmp_path, monkeypatch):
    queries = []

    def download(url, timeout):
        queries.append(parse_qs(urlparse(url).query))
        return BytesIO(_vector_table().encode())

    monkeypatch.setattr(suntimecorr, 'urlopen', download)
    dates = 2456705.1, 2456705.2
    path = suntimecorr.download_hst_vectors(*dates, tmp_path)
    assert suntimecorr.download_hst_vectors(*dates, tmp_path) == path
    assert path.read_text() == _vector_table()
    assert len(queries) == 1
    assert queries[0]['COMMAND'] == ["'-48'"]
    assert queries[0]['CENTER'] == ["'500@0'"]
    assert queries[0]['REF_PLANE'] == ['FRAME']
    assert queries[0]['TIME_TYPE'] == ['UT']


@pytest.mark.parametrize('text', ['API error without a vector table',
                                 _vector_table()])
def test_hst_download_does_not_cache_invalid_response(tmp_path, monkeypatch,
                                                      text):
    monkeypatch.setattr(suntimecorr, 'urlopen',
                        lambda *args, **kwargs: BytesIO(text.encode()))

    with pytest.raises(RuntimeError, match='Could not get HST vectors'):
        suntimecorr.download_hst_vectors(2456705.2, 2456705.4, tmp_path)
    assert not list(tmp_path.iterdir())
