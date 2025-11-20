# Author : SsSzZzLl
# -*- coding = utf-8 -*-
# @Time : 2025/11/19 01:19 AM
# @Site :
# @file : preprocess.py
# @Software : PyCharm
# @Description :

# src/preprocess.py
import pandas as pd
import numpy as np

def preprocess_all(dfs):
    """
    dfs: dict of dataframes loaded in data_load.load_all()
    returns cleaned dict
    """
    # shallow copy
    D = {k: v.copy() for k, v in dfs.items()}

    # normalize column names in common tables
    if not D['drivers'].empty:
        # ensure driverId present
        D['drivers']['driverId'] = D['drivers']['driverId'].astype(int)

    # results: cast numeric fields
    if not D['results'].empty:
        for col in ['raceId','driverId','constructorId','grid','position','positionOrder','points','laps','fastestLap','milliseconds']:
            if col in D['results'].columns:
                D['results'][col] = pd.to_numeric(D['results'][col], errors='coerce')

    # lap_times: ensure milliseconds numeric
    if not D['lap_times'].empty:
        if 'milliseconds' in D['lap_times'].columns:
            D['lap_times']['milliseconds'] = pd.to_numeric(D['lap_times']['milliseconds'], errors='coerce')

    # qualifying times: q1/q2/q3 may be time strings, keep as is and also compute a numeric "best_q" (in seconds) if possible
    if not D['qualifying'].empty:
        for q in ['q1','q2','q3']:
            if q in D['qualifying'].columns:
                D['qualifying'][q + "_sec"] = D['qualifying'][q].apply(_time_to_seconds)

        # compute best qualifying time (lowest seconds)
        secs = []
        for col in ['q1_sec','q2_sec','q3_sec']:
            if col in D['qualifying'].columns:
                secs.append(D['qualifying'][col])
        if secs:
            D['qualifying']['best_q_sec'] = pd.concat(secs, axis=1).min(axis=1)

    # results: compute finish_position numeric where possible
    if not D['results'].empty:
        if 'positionOrder' in D['results'].columns:
            D['results']['positionOrder'] = pd.to_numeric(D['results']['positionOrder'], errors='coerce')

    # convert dates in races
    if not D['races'].empty:
        if 'date' in D['races'].columns:
            D['races']['date'] = pd.to_datetime(D['races']['date'], errors='coerce')
            D['races']['year'] = D['races']['date'].dt.year.fillna(D['races'].get('year'))

    return D

def _time_to_seconds(s):
    # s expected like '1:23.456' or '89.456' or NaN
    try:
        if pd.isna(s):
            return None
        if isinstance(s, (int, float)):
            return float(s)
        s = str(s)
        if ':' in s:
            mins, rest = s.split(':')
            return float(mins) * 60.0 + float(rest)
        return float(s)
    except Exception:
        return None



if __name__ == '__main__':
    pass
