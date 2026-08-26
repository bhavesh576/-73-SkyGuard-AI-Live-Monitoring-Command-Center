from __future__ import annotations

import numpy as np
import pandas as pd

from skyguard.imputation import _kalman_smooth


def test_kalman_interpolation_fills_gap_and_preserves_valid_values() -> None:
    values = pd.Series([10.0, 10.5, np.nan, np.nan, 12.0, 12.5])
    mask = values.isna().to_numpy()
    result = _kalman_smooth(values, mask)
    assert np.isfinite(result).all()
    assert result[0] == values.iloc[0]
    assert result[1] == values.iloc[1]
    assert result[4] == values.iloc[4]
    assert result[5] == values.iloc[5]
    assert 10.0 < result[2] < 12.5
    assert 10.0 < result[3] < 12.5
