# (C) Copyright 2021- ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

from typing import Optional, Sequence

import numpy as np

import eccodes
import earthkit.data
from earthkit.data.readers.grib.handle import GribCodesHandle

from pproc.common.grib_helpers import construct_message


def field_to_handle(field: earthkit.data.Field) -> GribCodesHandle:
    grib = field._get_grib(strict=True)
    if grib is None:
        # GRIB metadata out of sync after setting format-independent keys
        grib = field.sync()._get_grib(strict=True)
    if grib is None:
        raise ValueError("Field has no GRIB metadata")
    return grib.handle.clone()


def fieldlist_from_array(
    values: np.ndarray | Sequence[np.ndarray],
    templates: list[eccodes.Message],
    overrides: Optional[dict] = None,
) -> earthkit.data.FieldList:
    overrides = dict(overrides or {})
    override_bits = overrides.pop("bitsPerValue", None)
    if isinstance(values, np.ndarray) and values.ndim == 1:
        values = [values]
    arrays = [np.asarray(x) for x in values]
    if len(templates) == 1:
        templates = templates * len(arrays)
    if len(templates) != len(arrays):
        raise ValueError(
            f"Inconsistent number of fields: {len(arrays)} arrays, "
            f"{len(templates)} templates"
        )

    fields = []
    for array, template in zip(arrays, templates):
        if overrides:
            # construct_message returns a copy of the template
            message = construct_message(template, overrides)
        else:
            message = eccodes.Message(eccodes.codes_clone(template._handle))
        # Headers only templates do not have the bitsPerValue of the message
        bits_per_value = override_bits
        if bits_per_value is None:
            bits_per_value = getattr(template, "extra", {}).get("bitsPerValue")
        if bits_per_value is not None:
            message.set("bitsPerValue", bits_per_value)
        field = earthkit.data.from_source("memory", message.get_buffer())
        fields.append(field.to_fieldlist()[0].set(values=array))
    return earthkit.data.create_fieldlist(fields)
