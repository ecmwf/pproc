# (C) Copyright 2021- ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

from typing import Dict
import numpy as np
import re

import eccodes
from earthkit.data.utils.message import CodesHandle


def construct_message(template_grib, metadata: dict):
    # CodesHandle.set does not support check_values so we need to cast to
    # eccodes.Message here
    if isinstance(template_grib, CodesHandle):
        out_grib = eccodes.Message(eccodes.codes_clone(template_grib._handle))
    elif isinstance(template_grib, eccodes.Message):
        out_grib = template_grib.copy()
    else:
        raise ValueError(f"Unsupported template_grib type: {type(template_grib)}")
    key_values = metadata.copy()
    arr_grib_keys = {
        key: value for key, value in metadata.items() if np.ndim(value) > 0
    }
    missing = [
        key
        for key, value in metadata.items()
        if key not in arr_grib_keys and value == "MISSING"
    ]
    for arr_key in missing + list(arr_grib_keys.keys()):
        key_values.pop(arr_key)

    template_edition = out_grib.get("edition")
    if key_values.get("edition", template_edition) == 2:
        key_values.setdefault("packingType", "grid_ccsds")
    if key_values.get("edition", template_edition) != template_edition:
        # Set grib 1 and grib 2 keys separately as value check can fail when
        # grib 1 keys are removed in the switch to grib 2, or vice versa
        keys = list(key_values.keys())
        edition_index = keys.index("edition")
        out_grib.set(
            {key: key_values[key] for key in keys[:edition_index]},
            check_values=True,
        )
        out_grib.set(
            {key: key_values[key] for key in keys[edition_index:]},
            check_values=True,
        )
    else:
        out_grib.set(key_values, check_values=True)

    for key in missing:
        out_grib.set_missing(key)
    for key, value in arr_grib_keys.items():
        out_grib.set_array(key, value)
    return out_grib


_TEMPLATE_RE = re.compile("^{([a-z_]*)}:?([a-z]*)$", re.I)
_EXPR_TEMPLATE_RE = re.compile(r"^\{([^{}]+)\}$")
_TYPES = {
    "int": int,
    "str": str,
    "float": float,
}


def fill_template_value(val: str, template_map: dict | eccodes.GRIBMessage):
    m = _TEMPLATE_RE.fullmatch(val)
    if m is not None:
        value, tp = m.groups()
        if value not in template_map:
            return val
        return template_map[value] if len(tp) == 0 else _TYPES[tp](template_map[value])

    expr_match = _EXPR_TEMPLATE_RE.fullmatch(val)
    in_map = [k for k in template_map.keys() if k in val]
    if expr_match is None or len(in_map) == 0:
        return val
    return eval(
        expr_match.group(1).strip(),
        {"__builtins__": {}},
        {**_TYPES, **{k: template_map[k] for k in in_map}},
    )


def fill_template_values(
    metadata: dict, template_map: dict | eccodes.GRIBMessage, prefix: str = ""
) -> dict:
    metadata = metadata.copy()
    for key, val in metadata.items():
        if prefix and isinstance(val, str):
            if f"{prefix}." not in val:
                continue
            val = val.replace(f"{prefix}.", "")
        if isinstance(val, str):
            metadata[key] = fill_template_value(val, template_map)
        if isinstance(val, list):
            metadata[key] = [
                fill_template_value(v, template_map) if isinstance(v, str) else v
                for v in val
            ]
    return metadata
