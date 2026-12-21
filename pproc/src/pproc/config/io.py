# (C) Copyright 2021- ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

from typing import Any, ClassVar, Optional, Union, Tuple
import re
import copy

from annotated_types import Annotated
from conflator import CLIArg, ConfigModel
from pydantic import (
    BeforeValidator,
    ConfigDict,
    Discriminator,
    Field,
    Tag,
    create_model,
    model_validator,
    field_validator,
)

from pproc.config import utils
from pproc.config.targets import (
    FDBTarget,
    FileSetTarget,
    FileTarget,
    NullTarget,
    OverrideTargetWrapper,
    NetCDFTarget,
)
from pproc.extremes.indices import SUPPORTED_INDICES

_LOCATION_RE = re.compile("^([a-z](?:[a-z0-9+-.])*):(.*)$", re.I)


def split_location(
    loc: str, default: Optional[str] = None
) -> Tuple[Optional[str], str]:
    m = _LOCATION_RE.fullmatch(loc)
    if m is None:
        return (default, loc)
    return m.groups()


class Source(ConfigModel):
    model_config = ConfigDict(populate_by_name=True)

    type_: str = Field(alias="type")
    path: Optional[str] = None

    @model_validator(mode="before")
    @classmethod
    def validate_source(cls, data: Any) -> Any:
        if isinstance(data, str):
            type_, loc = split_location(data, default="file")
            config = {"type": type_}
            if loc:
                config["path"] = loc
            return config
        return data


class Input(ConfigModel):
    model_config = ConfigDict(populate_by_name=True)

    source: Source
    request: dict | list[dict] = {}

    @property
    def type(self) -> str:
        return self.source.type_

    @type.setter
    def type(self, value: str):
        self.source.type_ = value

    @property
    def path(self) -> str:
        return self.source.path

    @path.setter
    def path(self, value: str):
        self.source.path = value

    def location(self) -> str:
        return f"{self.type}:{self.path}" if self.type == "file" else f"{self.type}:req"

    def legacy_config(self) -> dict:
        if self.type in ["fileset", "fdbmars"]:
            request = copy.deepcopy(self.request)
            if isinstance(request, dict):
                request.setdefault("location", self.path)
            else:
                for req in request:
                    req.setdefault("location", self.path)
        else:
            request = self.request
        return {self.type: {"req": request}}

    def base_request(self) -> dict:
        if isinstance(self.request, dict):
            return self.request

        keys = set(self.request[0].keys())
        for ireq in range(1, len(self.request)):
            keys.intersection_update(self.request[ireq].keys())
        return {
            k: self.request[0][k]
            for k in keys
            if all(self.request[0][k] == x[k] for x in self.request)
        }


class InputsCollection(ConfigModel):
    names: ClassVar[list[str]]
    overrides: Annotated[
        dict,
        BeforeValidator(utils.validate_overrides),
        CLIArg(
            "--override-input",
            action="append",
            default=[],
            metavar="KEY=VALUE,...",
        ),
        Field(
            default_factory=dict, description="Override input requests with these keys"
        ),
    ]

    @model_validator(mode="before")
    @classmethod
    def set_defaults(cls, data: Any) -> Any:
        if not isinstance(data, dict) or "default" not in data:
            return data
        def_source = data["default"]
        for sub in cls.names:
            subsec = data.setdefault(sub, {})
            data[sub] = utils.deep_update(subsec, def_source)
        return data


def target_discriminator(target: Any):
    if utils._get(target, "overrides", None):
        return "override"
    return utils._get(target, "type", utils._get(target, "type_", "null"))


class Output(ConfigModel):
    target: Annotated[
        Union[
            Annotated[NullTarget, Tag("null")],
            Annotated[FileTarget, Tag("file")],
            Annotated[FileSetTarget, Tag("fileset")],
            Annotated[FDBTarget, Tag("fdb")],
            Annotated[OverrideTargetWrapper, Tag("override")],
            Annotated[NetCDFTarget, Tag("netcdf")],
        ],
        Discriminator(target_discriminator),
        Field(default_factory=NullTarget),
    ]
    metadata: dict = {}

    @field_validator("target", mode="before")
    @classmethod
    def validate_target(cls, data: Any) -> Any:
        if isinstance(data, str):
            type_, loc = split_location(data, default="file")
            config = {"type": type_}
            if loc:
                if type_ == "fdb":
                    config["config"] = loc
                else:
                    config["path"] = loc
            return config
        return data


class OutputsCollection(ConfigModel):
    names: ClassVar[list[str]]
    metadata_defaults: ClassVar[dict[str, dict]]
    default: Output = Output()
    overrides: Annotated[
        dict,
        BeforeValidator(utils.validate_overrides),
        CLIArg(
            "--override-output",
            action="append",
            default=[],
            metavar="KEY=VALUE,...",
        ),
        Field(default_factory=dict, description="Override outputs with these keys"),
    ]

    @model_validator(mode="before")
    @classmethod
    def set_overrides(cls, data: Any) -> Any:
        defaults = utils._get(data, "default", {})
        overrides = utils._get(data, "overrides", None)
        for sub in cls.names:
            subsec = utils._get(data, sub, {})
            # Insert default metadata for each output type
            def_metadata = cls.metadata_defaults.get(sub, {})
            metadata = {
                **utils._get(defaults, "metadata", {}),
                **def_metadata,
                **utils._get(subsec, "metadata", {}),
            }
            # Set target from default, if specified
            target = Output.validate_target(
                utils._get(subsec, "target", utils._get(defaults, "target", {}))
            )
            if overrides:
                utils._set(target, "overrides", overrides)
            utils._set(data, sub, {"target": target, "metadata": metadata})
        return data


def create_input_model(
    name: str, inputs: list[str], optional: list[str] = [], **kwargs
):
    field_definitions = {input: (Input, ...) for input in inputs}
    for input in optional:
        field_definitions[input] = (Input, Input(source={"type": "null"}))
    return create_model(
        f"{name}InputModel",
        names=(ClassVar[list[str]], inputs + optional),
        **field_definitions,
        __base__=InputsCollection,
        **kwargs,
    )


def create_output_model(
    name: str, outputs: Union[list[str], dict[str, dict]], **kwargs
):
    field_definitions = {output: (Output, ...) for output in outputs}
    names = outputs if isinstance(outputs, list) else list(outputs.keys())
    return create_model(
        f"{name}OutputModel",
        names=(ClassVar[list[str]], names),
        metadata_defaults=(
            ClassVar[dict[str, dict]],
            outputs if isinstance(outputs, dict) else {},
        ),
        **field_definitions,
        __base__=OutputsCollection,
        **kwargs,
    )


BaseInputModel = create_input_model("Base", ["fc"])
BaseOutputModel = create_output_model("Base", [])
EnsmsOutputModel = create_output_model(
    "Ensms",
    {"mean": {"type": "em"}, "std": {"type": "es"}},
)
QuantilesOutputModel = create_output_model("Quantiles", {"quantiles": {"type": "pb"}})
AccumOutputModel = create_output_model("Accum", ["accum"])
MonthlyStatsOutputModel = create_output_model("MonthlyStats", ["stats"])
HistogramOutputModel = create_output_model("Histogram", {"histogram": {"type": "pd"}})
SignificanceInputModel = create_input_model("Significance", ["fc", "clim", "clim_em"])
SignificanceOutputModel = create_output_model(
    "Significance", {"signi": {"type": "taem"}}
)
ClimInputModel = create_input_model("Clim", ["fc", "clim"])
AnomalyOutputModel = create_output_model(
    "Anomaly", {"ens": {"type": "fcmean"}, "ensm": {"type": "taem"}}
)
ProbOutputModel = create_output_model("Prob", {"prob": {"type": "ep"}})
QuantileProbOutputModel = create_output_model(
    "QuantileProb", {"bound": {"type": "pb"}, "prob": {"type": "pd"}}
)
ExtremeOutputModel = create_output_model("Extreme", SUPPORTED_INDICES)
WindOutputModel = create_output_model(
    "Wind",
    {"mean": {"type": "em"}, "std": {"type": "es"}, "ws": {}},
)
ThermoInputModel = create_input_model("Thermo", ["inst"], optional=["accum"])
ThermoOutputModel = create_output_model("Thermo", ["indices", "accum", "intermediate"])
ECPointOutputModel = create_output_model(
    "ECPoint", ["bias_corrected", "weather_types", "members"]
)
ClusterInputModel = create_input_model(
    "Cluster", ["fc", "spread"], optional=["deterministic"]
)
ClusterOutputModel = create_output_model(
    "Cluster",
    {
        "centroids": {"type": "cm"},
        "representative": {"type": "cr"},
        "cen_anomalies": {"type": "cm"},
        "rep_anomalies": {"type": "cr"},
    },
)
ClusterClusterOutputModel = create_output_model(
    "ClusterCluster", {"centroids": {"type": "cm"}, "representative": {"type": "cr"}}
)
ClusterAttributionInputModel = create_input_model(
    "ClusterAttribution", ["centroids", "representative"]
)
FlightLevelsInputModel = create_input_model("FlightLevels", ["fc", "lnsp"])
FlightLevelsOutputModel = create_output_model("FlightLevels", ["levels"])
# sfc first: output requests (levtype, members) are derived from the first input
CapeInputModel = create_input_model("Cape", ["sfc", "pl", "zsfc"])
CapeOutputModel = create_output_model("Cape", ["cape", "cin"])
