# SPDX-FileCopyrightText: 2026 European Centre for Medium-Range Weather Forecasts (ECMWF)
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import xarray as xr


def needs_valid_time(f):
    """Allow functions requiring valid time to also accept forecast_reference_time and step"""

    def wrapped(*args, valid_time=None, **kwargs):
        if valid_time is None:
            forecast_reference_time = kwargs.pop("forecast_reference_time", None)
            step = kwargs.pop("step", None)
            assert forecast_reference_time is not None and step is not None
            valid_time = np.asarray(forecast_reference_time) + np.asarray(step)
        return f(*args, valid_time=valid_time, **kwargs)

    return wrapped


def valid_time_month(da: xr.DataArray) -> xr.DataArray:
    """Calendar month (1 to 12) of the valid time of each field.

    Returned over the time dimensions of the input only (see
    `detect_time_coords`).
    """
    if detect_time_coords(da) == ["valid_time"]:
        valid_time = da["valid_time"]
    else:
        valid_time = da["forecast_reference_time"] + da["step"]
    return valid_time.dt.month


def detect_time_coords(anomaly: xr.DataArray) -> list[str]:
    """Detect the time coordinates for use as patterns_coords"""
    if "valid_time" in anomaly.dims:
        return ["valid_time"]
    forecast_dims = ["forecast_reference_time", "step"]
    if all(dim in anomaly.dims for dim in forecast_dims):
        return forecast_dims
    raise ValueError(
        "Cannot determine time coordinates: expected a 'valid_time' dimension or "
        f"'forecast_reference_time' and 'step' dimensions, got {list(anomaly.dims)}"
    )
