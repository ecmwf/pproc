# SPDX-FileCopyrightText: 2026 European Centre for Medium-Range Weather Forecasts (ECMWF)
# SPDX-License-Identifier: Apache-2.0

import json

from earthkit.meteo.regimes import ConstantPatterns, project

from pproc.regimes.classifiers import RegimesClassifier


class NAOBLRegimesClassifier(RegimesClassifier):
    def __init__(self, path):
        super().__init__(path)
        self.patterns = ConstantPatterns(
            labels=self.data.coords["pattern"].values.tolist(),
            patterns=self.data["eof_pattern"].values,
            grid=json.loads(self.data.attrs["earthkit_grid_spec"]),
        )

    def classify(self, anomaly, **kwargs):
        kwargs = {"patterns_coords": None, **kwargs}
        weights = self.data["gridpoint_weights"]
        proj = project(anomaly, self.patterns, weights, **kwargs)
        return self.regime_index(proj)
