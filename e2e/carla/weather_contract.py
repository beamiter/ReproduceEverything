"""Explicit CARLA 0.9.16 complete weather, independent of map defaults."""
import math
from camera_probe import WEATHER_FIELDS


def validate_weather_contract(contract):
    if not isinstance(contract,dict) or set(contract)!={'version','values'} or contract['version']!='complete-v1':raise ValueError('versioned complete-v1 weather contract required')
    values=contract['values']
    if not isinstance(values,dict) or set(values)!=set(WEATHER_FIELDS):raise ValueError('all14installed CARLA weather fields required;no inherited defaults')
    if any(isinstance(x,bool) or not isinstance(x,(int,float)) or not math.isfinite(x) for x in values.values()):raise ValueError('finite numeric weather values required')
    return dict(version='complete-v1',values={k:float(values[k]) for k in WEATHER_FIELDS})


def apply_weather_contract(weather,contract):
    values=validate_weather_contract(contract)['values']
    if any(not hasattr(weather,k) for k in values):raise ValueError('installed weather missing declared property')
    # CARLA's Boost.Python object cannot be deep-copied/pickled. Construct an
    # independent native value and assign every field instead.
    out=type(weather)()
    for key,value in values.items():setattr(out,key,value)
    return out
