import os
from pyriemann_hurricane.data import load_hurdat2_year


def test_load_sample_hurdat2_clean():
    sample = os.path.join(os.path.dirname(__file__), 'data', 'sample_hurdat2.txt')
    X, y, meta = load_hurdat2_year(sample, year=2021, min_points=3, n_times=10)
    # We expect two storms (Ana and Bill) in the sample
    assert X.shape[0] == 2
    assert X.shape[1] == 4  # channels
    assert X.shape[2] == 10  # resampled time length
    assert y.shape == (2, 2)
    assert len(meta) == 2
