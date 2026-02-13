import time
from typing import List, Dict


def now_str(time_format="%Y-%m-%d %H:%M:%S"):
    return time.strftime(time_format, time.localtime())


def get_predict_columns_from_schema(predicts: Dict[str, List[str]]) -> List:
    predict_columns = []
    if not isinstance(predicts, dict):
        return predicts
    for k, vals in predicts.items():
        if isinstance(vals, list):
            for v in vals:
                item = f"`{k}`.`{v}`"
                predict_columns.append(item.lower())
    return predict_columns
