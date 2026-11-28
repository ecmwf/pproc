# SPDX-FileCopyrightText: 2026 European Centre for Medium-Range Weather Forecasts (ECMWF)
# SPDX-License-Identifier: Apache-2.0

import json
from collections.abc import Sequence

import numpy as np
import pandas as pd
import xarray as xr
from earthkit.meteo.regimes import ModulatedPatterns, project

from pproc.regimes.classifiers import RegimesClassifier
from pproc.regimes._utils import needs_valid_time, detect_time_coords


class SevenRegimesClassifier(RegimesClassifier):
    def __init__(self, path):
        self.path = path
        self.data = xr.load_dataset(path)
        modulator_dims = ["month", "day", "hour"]
        self.modulator_series = self.data["pattern_modulator"].to_series()
        self.modulator_series.index = pd.MultiIndex.from_arrays(
            [self.data.coords[dim].values for dim in modulator_dims],
            names=modulator_dims,
        )
        self.patterns = ModulatedPatterns(
            labels=self.data.coords["pattern"].values.tolist(),
            base_patterns=self.data["base_pattern"].values,
            modulator=self.pattern_modulator,
            grid=json.loads(self.data["base_pattern"].attrs["earthkit_grid_spec"]),
        )

    @needs_valid_time
    def pattern_modulator(self, *, valid_time):
        shape = valid_time.shape
        dates = pd.to_datetime(valid_time.ravel())
        return self.modulator_series.loc[
            list(zip(dates.month, dates.day, dates.hour))
        ].values.reshape(shape)

    def classify(self, anomaly, **kwargs):
        kwargs = {"patterns_coords": detect_time_coords(anomaly), **kwargs}
        weights = np.cos(np.deg2rad(self.data.coords["latitude"]))
        proj = project(anomaly, self.patterns, weights, **kwargs)
        return self.regime_index(proj)

    def filter_regime_index(
        self,
        iwr: xr.DataArray,
        window: Sequence[float],
    ) -> xr.DataArray:
        """Filter a regime index as if the projections had been filtered.

        The Grams scheme is implemented as time-modulated patterns. Filtering
        the index directly mixes different modulations. The filter is applied
        to the unmodulated, unstandardised projections instead, and the
        modulation of the target time is reapplied afterwards:

            I_filtered(t) = a(t) * F[(I + c) / a](t) - c,
            where c = mean / std, F is the filter

        This equals the index of the projection of the filtered anomalies.
        """
        kernel = np.asarray(window, dtype=float)
        if kernel.ndim != 1 or kernel.size % 2 == 0:
            raise ValueError("Filter window must be a 1D kernel of odd length")
        if not np.isclose(kernel.sum(), 1.0):
            raise ValueError(f"Filter window must sum to 1, got {kernel.sum()}")

        valid_time = iwr.coords["valid_time"]
        modulation = xr.DataArray(
            self.pattern_modulator(valid_time=valid_time.values),
            dims=valid_time.dims,
            coords=valid_time.coords,
        )

        c = self.data["projection_mean"] / self.data["projection_std"]
        # Convolution weights apply to y(t - k), the rolling window is in time order
        weights = xr.DataArray(kernel[::-1], dims="__window__")
        shape_proj = (iwr + c) / modulation
        filtered = (
            shape_proj.rolling(valid_time=kernel.size, center=True)
            .construct("__window__")
            .dot(weights)
        )
        result = modulation * filtered - c
        result.name = iwr.name
        result.attrs = iwr.attrs
        return result
