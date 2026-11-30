# SPDX-FileCopyrightText: 2026 European Centre for Medium-Range Weather Forecasts (ECMWF)
# SPDX-License-Identifier: Apache-2.0

import abc
from typing import Literal

import xarray as xr
from earthkit.meteo.regimes import regime_index


class RegimesClassifier(abc.ABC):
    def __init__(self, path):
        self.path = path
        self.data = xr.load_dataset(self.path)

    @abc.abstractmethod
    def classify(self):
        pass

    def regime_index(self, proj: xr.DataArray) -> xr.Dataset:
        """Standardise the projections and set the attributes of the index.

        The index is returned as a dataset with the DOI of the pattern data, if
        available, as the global ``references`` attribute.
        """
        index = regime_index(
            proj, self.data["projection_mean"], self.data["projection_std"]
        )
        index.attrs = {
            "long_name": "Regime index",
            "units": "1",
            "description": (
                "Area-weighted regime projection standardised with the "
                "reference mean and standard deviation"
            ),
        }
        ds = index.to_dataset()
        if doi := self.data.attrs.get("original_source_doi"):
            ds.attrs["references"] = f"https://doi.org/{doi}"
        return ds

    def crop_region(self, ds):
        return ds.sel(
            {
                "latitude": self.data.coords["latitude"].values,
                "longitude": self.data.coords["longitude"].values,
            }
        )


def get_classifier(name: Literal["naobl", "four", "seven"], path: str) -> RegimesClassifier:
    if name == "naobl":
        from pproc.regimes.naobl_regimes import NAOBLRegimesClassifier

        return NAOBLRegimesClassifier(path)
    elif name == "four":
        from pproc.regimes.four_regimes import FourRegimesClassifier

        return FourRegimesClassifier(path)
    elif name == "seven":
        from pproc.regimes.seven_regimes import SevenRegimesClassifier

        return SevenRegimesClassifier(path)
    raise ValueError(name)
