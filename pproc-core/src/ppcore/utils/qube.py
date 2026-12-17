# SPDX-FileCopyrightText: 2026 European Centre for Medium-Range Weather Forecasts (ECMWF)
#
# SPDX-License-Identifier: Apache-2.0

from typing import Any, Iterable

from qubed import Qube  # ty: ignore[unresolved-import]


def union(qubes: Iterable[Qube]) -> Qube:
    """
    Return the union of a list of Qubes. The Qubes given are not modified
    """
    out = Qube.empty()
    # append consumes the Qube it is given, so merge copies
    out.append_many([qube.clone_qube() for qube in qubes], reordering=True)
    return out


def qube_from_datacubes(datacubes: Iterable[dict]) -> Qube:
    """
    Return a Qube from a list of datacubes
    """
    out = Qube.empty()
    # reordering only avoids mixing up dimensions: datacubes are merged into the same
    # branch only if their keys are in the same order, so build them in sorted order.
    # qubed guesses the type of single string values ("130" becomes an int, "20230914"
    # a datetime) but keeps strings given in a list as strings, so wrap single values
    out.append_many(
        [
            Qube.from_datacube(
                {
                    key: list(val) if isinstance(val, (list, tuple)) else [val]
                    for key, val in cube.items()
                },
                sorted(cube),
            )
            for cube in datacubes
        ],
        reordering=True,
    )
    return out


def qube_to_datacubes(qube: Qube) -> list[dict[str, Any]]:
    """
    Return the datacubes of a Qube with every value as a list, and no datacubes for an
    empty Qube. Qube.to_datacubes unwraps single values and returns one empty datacube
    for an empty Qube
    """
    if qube.is_empty():
        return []
    return [
        {key: val if isinstance(val, list) else [val] for key, val in cube.items()}
        for cube in qube.to_datacubes()
    ]
