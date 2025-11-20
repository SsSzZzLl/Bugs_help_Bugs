# Author : SsSzZzLl
# -*- coding = utf-8 -*-
# @Time : 2025/11/19 01:19 AM
# @Site :
# @file : data_load.py
# @Software : PyCharm
# @Description :

# src/data_load.py
import os
import pandas as pd
import streamlit as st

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")

@st.cache_data(show_spinner=False)
def load_csv(name):
    path = os.path.join(DATA_DIR, name)
    if not os.path.exists(path):
        st.warning(f"Missing data file: {name} (place the CSV under data/)")
        return pd.DataFrame()
    return pd.read_csv(path)

@st.cache_data(show_spinner=True)
def load_all():
    files = {
        "circuits": "circuits.csv",
        "constructor_results": "constructor_results.csv",
        "constructor_standings": "constructor_standings.csv",
        "constructors": "constructors.csv",
        "driver_standings": "driver_standings.csv",
        "drivers": "drivers.csv",
        "lap_times": "lap_times.csv",
        "pit_stops": "pit_stops.csv",
        "qualifying": "qualifying.csv",
        "races": "races.csv",
        "results": "results.csv",
        "seasons": "seasons.csv",
        "sprint_results": "sprint_results.csv",
        "status": "status.csv",
    }
    dfs = {}
    for key, fname in files.items():
        dfs[key] = load_csv(fname)
    return dfs



if __name__ == '__main__':
    pass
