# SPDX-FileCopyrightText: 2026 European Centre for Medium-Range Weather Forecasts (ECMWF)
# SPDX-License-Identifier: Apache-2.0

import json

import numpy as np
import pandas as pd
import xarray as xr
from earthkit.meteo.regimes import Patterns, project
from earthkit.utils.array import array_namespace

from pproc.regimes._utils import (
    detect_time_coords,
    needs_valid_time,
    valid_time_month,
)
from pproc.regimes.classifiers import RegimesClassifier


class LookupPatterns(Patterns):
    """Patterns selected from a lookup table by a custom index function.

    Parameters
    ----------
    labels : Iterable[str]
        Labels for the patterns.
    table : array_like
        The sets of patterns to select from, of shape
        ``(n_entries, n_patterns, *grid_shape)``.
    lookup : Callable[Any,array_like]
        Function that returns the integer index into the first axis of `table`.
        The parameters required to evaluate this function must be provided when
        projecting as `patterns_coords` kwargs.
    grid : dict
        Specification of the grid on which the patterns live.
    xp : array_namespace, optional
        The array namespace used for the patterns and their generation. By
        default, it is inferred from the type of `table`.
    """

    def __init__(self, labels, table, lookup, *, grid, xp=None):
        if xp is None:
            xp = array_namespace(table)
        super().__init__(labels, grid=grid, xp=xp)
        self._table = self.xp.asarray(table)
        # Pattern verification
        if self._table.ndim != 2 + len(self.shape):
            raise ValueError("table must have one entry and one label axis")
        if len(self.labels) != self._table.shape[1]:
            raise ValueError("number of labels does not match number of patterns")
        if self._table.shape[2:] != self.shape:
            raise ValueError(
                f"shape of patterns {self._table.shape[2:]} does not match the "
                f"shape {self.shape} implied by the grid"
            )
        self._lookup = lookup
        if not callable(self._lookup):
            raise ValueError("lookup must be callable")

    def patterns(self, **patterns_coords):
        """Patterns selected for a given input to the lookup function.

        Parameters
        ----------
        **patterns_coords : dict[str,Any], optional
            Keyword arguments for the lookup function.

        Returns
        -------
        array_like
            Shape ``(*index.shape, n_patterns, *grid_shape)``.
        """
        index = np.asarray(self._lookup(**patterns_coords))
        if ((index < 0) | (index >= self._table.shape[0])).any():
            raise ValueError("lookup index is outside of the table")
        return self._table[self.xp.asarray(index)]


class FourRegimesClassifier(RegimesClassifier):
    """Projection onto the EOFs of the four-regimes scheme.

    The file stores the EOF basis per season, which is selected for each valid
    time with ``season_of_month`` as the map.
    """

    def __init__(self, path):
        super().__init__(path)
        data = self.data
        assert list(data["month"].values) == list(range(1, 13))
        # Index of the season (the entry in the table) for each month
        self.season_index = data["season"].to_index().get_indexer(
            data["season_of_month"].values
        )
        # Fold the EOF norm in, so that the projection gives the PC coordinate
        table = (data["eof_pattern"] / data["eof_norm"]).transpose(
            "season", "pattern", "latitude", "longitude"
        )
        self.patterns = LookupPatterns(
            labels=data["pattern"].values.tolist(),
            table=table.values,
            lookup=self.season_of,
            grid=json.loads(data["eof_pattern"].attrs["earthkit_grid_spec"]),
        )

    @needs_valid_time
    def season_of(self, *, valid_time):
        """Index of the season of the valid time in the table of patterns."""
        # datetime64[M] counts months since 1970-01, which started in January
        month = np.asarray(valid_time).astype("datetime64[M]").astype(int) % 12
        return self.season_index[month]

    def classify(self, anomaly, **kwargs):
        kwargs = {"patterns_coords": detect_time_coords(anomaly), **kwargs}
        pc = project(anomaly, self.patterns, self.data["weights"], **kwargs)
        pc.attrs = {
            "long_name": "EOF projection",
            "description": (
                "Area-weighted projection of the anomaly onto the EOF patterns, "
                "normalised with the pattern norm"
            ),
        }
        # The units cancel between the patterns and their norm, so the
        # projection has the units of the anomaly, if known
        if "units" in anomaly.attrs:
            pc.attrs["units"] = anomaly.attrs["units"]
        return xr.Dataset({"pc": pc, "regime": self.attribute(pc)})

    def attribute(self, pc):
        """Attribute each field to one of the regimes, or to "no regime".

        The regime is the one with the nearest centroid, by the RMS distance
        over the leading EOFs of the season of the valid time. A field is
        attributed to "no regime" if the distance to the nearest centroid is
        beyond the significance limit of that regime, or if the two nearest
        centroids are too close to tell apart.

        Parameters
        ----------
        pc : xarray.DataArray
            Projection onto the EOFs, as returned by `classify`, with the
            ``pattern`` dimension and the time coordinates.

        Returns
        -------
        xarray.DataArray
            The name of the regime of each field. Same dimensions as `pc`
            without ``pattern``.
        """
        data = self.data
        month = valid_time_month(pc)
        season = data["season_of_month"].sel(month=month)

        # Distance to the centroids over the EOFs of the season. The modes
        # beyond n_eof do not count (the centroid is NaN there).
        n_eof = data["n_eof"].sel(season=season)
        centroid = data["centroid"].sel(month=month)
        diff = (pc - centroid).where(data["eof"] <= n_eof, 0.0)
        distance = np.sqrt((diff**2).sum("pattern", skipna=False) / n_eof)

        if distance.isnull().any():
            raise ValueError("cannot attribute fields with missing projections")
        nearest = distance.idxmin("regime")
        d_min = distance.min("regime")
        gap = distance.where(distance > d_min).min("regime") - d_min

        limit = data["dist_mean"] + data["sigma_lenient"] * data["dist_std"]
        significant = d_min <= limit.sel(season=season, regime=nearest)
        distinct = gap > data["ambiguity_threshold"].sel(season=season)

        name = data["regime_name"].sel(season=season, regime=nearest)
        label = name.where(significant & distinct, "no regime")
        label = label.drop_vars(
            ["month", "season", "season_of_month", "regime", "regime_name"],
            errors="ignore",
        )
        label.attrs = {
            "long_name": "Weather regime",
            "description": (
                "Regime of the nearest centroid in the space of the leading "
                "EOFs, or 'no regime' if it is too far or if the two nearest "
                "centroids are too close to tell apart"
            ),
        }
        return label
