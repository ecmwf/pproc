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
    set_data: bool = False,
) -> earthkit.data.FieldList:
    """
    Create an EarthKit FieldList from arrays of values and GRIB message templates.

    Parameters:
        values: A single numpy array or a sequence of numpy arrays containing the data.
        templates: A list of GRIB message templates.
        overrides: Optional dictionary of key-value pairs to override in the templates.
        set_data: If True, encode the values into the GRIB messages.

    Returns:
        An EarthKit FieldList containing the fields created from the arrays and templates.
    
    """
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
            bits_per_value = getattr(template, "extra", {}).get("bitsPerValue", 16)
        if bits_per_value is not None:
            message.set("bitsPerValue", bits_per_value)
        field = earthkit.data.from_source("memory", message.get_buffer()).to_fieldlist()[0]
        if set_data:
            # Data is always set in fieldlist, but not necessarily encoded in the GRIB message.
            # For certain entrypoints, information such as the geographical layout is extracted
            # from the values in the GRIB message 
            encoder = earthkit.data.create_encoder("grib")
            field = encoder.encode(data=field, values=array).to_field()
        fields.append(field.set(values=array))
    return earthkit.data.create_fieldlist(fields)
