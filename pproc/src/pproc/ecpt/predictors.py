import numpy as np
import datetime
import functools

from earthkit.data import FieldList

from pproc.config.param import ParamConfig
from pproc.config.types import ECPointConfig
from pproc.config.preprocessing import Expression


def _local_solar_time(hour: int, longitudes: np.ndarray) -> np.ndarray:
    lst_pos = np.where(longitudes >= 0, hour + (longitudes / 15), 0)
    temp_pos = np.where(lst_pos >= 24, lst_pos - 24, lst_pos)
    lst_neg = np.where(longitudes < 0, hour - abs((longitudes / 15)), 0)
    temp_neg = np.where(lst_neg < 0, lst_neg + 24, lst_neg)
    return temp_pos + temp_neg


def select_param(inputs: FieldList, param: str) -> FieldList:
    return inputs.sel({"metadata.param": param})


def lst(
    config: ECPointConfig, param: ParamConfig, step_range: str, inputs: FieldList
) -> np.ndarray:
    tp = select_param(inputs, config.predictant)
    start, end = map(int, step_range.split("-"))
    date_end = tp[0].time.valid_datetime()
    date_mid = date_end - datetime.timedelta(hours=(end - start) / 2)
    hour = date_mid.hour
    lon = np.ravel(tp[0].geography.longitudes())
    return _local_solar_time(hour, lon)


def wind_speed(
    name: str,
    config: ECPointConfig,
    param: ParamConfig,
    step_range: str,
    inputs: FieldList,
) -> np.ndarray:
    components = {
        "ws": ["u", "v"],
        "10si": ["10u", "10v"],
        "100si": ["100u", "100v"],
        "200si": ["200u", "200v"],
    }
    u, v = components[name]
    return np.sqrt(
        select_param(inputs, u).values ** 2 + select_param(inputs, v).values ** 2
    )


def _ratio(var_num, var_den):
    den_zero = var_den == 0
    ratio_mapped = var_num / np.where(den_zero, -9999, var_den)
    return np.where(den_zero, 0, ratio_mapped)


def cp_ratio(
    config: ECPointConfig, param: ParamConfig, step_range: str, inputs: FieldList
) -> np.ndarray:
    ratio = _ratio(select_param(inputs, "cp").values, select_param(inputs, "tp").values)
    return np.where(ratio > 1, 1, ratio)


def leaf_area_index(
    config: ECPointConfig, param: ParamConfig, step_range: str, inputs: FieldList
) -> np.ndarray:
    lai_h = select_param(inputs, "cvh").values * select_param(inputs, "lai_hv").values
    lai_l = select_param(inputs, "cvl").values * select_param(inputs, "lai_lv").values
    return lai_h + lai_l


PREDICTORS = {
    "local_solar_time": lst,
    "ws": functools.partial(wind_speed, "ws"),
    "10si": functools.partial(wind_speed, "10si"),
    "100si": functools.partial(wind_speed, "100si"),
    "200si": functools.partial(wind_speed, "200si"),
    "cp_ratio": cp_ratio,
    "lai": leaf_area_index,
}


def compute_predictors(
    config: ECPointConfig, param: ParamConfig, step_range: str, inputs: FieldList
):
    pred = []
    expected_shape = select_param(inputs, config.predictant).values.shape
    for predictor in config.predictors:
        if isinstance(predictor, Expression):
            _, output = predictor.apply(
                [x.get(collections="metadata.mars") for x in inputs], inputs.values
            )
            pred_values = output[0]
        else:
            selected = select_param(inputs, predictor)
            if len(selected) != 0:
                pred_values = selected.values
            elif predictor in PREDICTORS:
                pred_values = PREDICTORS[predictor](
                    config, param.dependencies.get(predictor, param), step_range, inputs
                )
            else:
                raise ValueError(
                    f"No data or computation method found for predictor {predictor}"
                )
        if pred_values.shape != expected_shape:
            pred_values = np.broadcast_to(pred_values, expected_shape)
        pred.append(pred_values)
    return np.asarray(pred)
