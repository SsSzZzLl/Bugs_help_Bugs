# Author : SsSzZzLl
# -*- coding = utf-8 -*-
# @Time : 2025/11/19 01:19 AM
# @Site : 
# @file : features.py
# @Software : PyCharm
# @Description : 

# src/features.py
import pandas as pd
import numpy as np

def driver_features(dfs, year=None):
    """
    Return aggregated driver features for the specified year (or all years when None).
    Key metrics: pace, execution, consistency, overtaking, reliability, points_efficiency, quali_strength, potential
    """
    results = dfs['results']
    qualifying = dfs['qualifying']
    lap_times = dfs['lap_times']
    drivers = dfs['drivers']
    races = dfs['races']
    status = dfs.get('status', pd.DataFrame())

    if results.empty or drivers.empty:
        return pd.DataFrame()

    df_res = results.copy()
    status_map = {}
    if status is not None and not status.empty and 'statusId' in df_res.columns:
        status_map = status.set_index('statusId')['status'].to_dict()
    if status_map:
        df_res['dnf_flag'] = df_res['statusId'].map(lambda sid: 1 if _is_dnf_status(status_map.get(sid)) else 0)
    else:
        df_res['dnf_flag'] = df_res['positionOrder'].isna().astype(int)
    # filter year if requested via races table
    if year is not None and not races.empty:
        rids = races.loc[races['year'] == int(year), 'raceId'].unique()
        df_res = df_res[df_res['raceId'].isin(rids)]

    # basic aggregations per driver
    agg = df_res.groupby('driverId').agg(
        races_count = ('raceId', 'nunique'),
        avg_finish = ('positionOrder', 'mean'),
        finish_std = ('positionOrder', 'std'),
        total_points = ('points', 'sum'),
        avg_grid = ('grid', 'mean'),
        avg_positionOrder = ('positionOrder', 'mean'),
        dnfs = ('dnf_flag', 'sum'),
        fastest_laps = ('fastestLap', lambda x: (x==1).sum() if 'fastestLap' in df_res.columns else 0)
    ).reset_index().fillna(0)

    # overtakes: grid - finish (positive means gained positions)
    df_res['pos_gain'] = df_res.apply(lambda r: (r.get('grid') or 0) - (r.get('positionOrder') or np.nan), axis=1)
    overt = df_res.groupby('driverId')['pos_gain'].mean().reset_index().rename(columns={'pos_gain':'avg_pos_gain'})

    agg = agg.merge(overt, on='driverId', how='left').fillna(0)

    # qualifying strength: from qualifying table
    if not qualifying.empty:
        q = qualifying.copy()
        if year is not None and not races.empty:
            rids = races.loc[races['year'] == int(year), 'raceId'].unique()
            q = q[q['raceId'].isin(rids)]
        qagg = q.groupby('driverId').agg(
            avg_q_pos = ('position', 'mean'),
            best_q_sec = ('best_q_sec', 'mean')
        ).reset_index().fillna(np.nan)
        agg = agg.merge(qagg, on='driverId', how='left')

    # consistency from lap_times: lower std of milliseconds -> better
    if not lap_times.empty:
        lt = lap_times.copy()
        if year is not None and not races.empty:
            rids = races.loc[races['year'] == int(year), 'raceId'].unique()
            lt = lt[lt['raceId'].isin(rids)]
        cons = lt.groupby('driverId')['milliseconds'].agg(['mean','std']).reset_index().rename(columns={'mean':'lap_mean','std':'lap_std'})
        agg = agg.merge(cons, on='driverId', how='left')

    # reliability score
    agg['reliability_raw'] = 1.0 - (agg['dnfs'] / agg['races_count'].replace(0,1))
    agg['reliability_raw'] = agg['reliability_raw'].clip(lower=0, upper=1)
    agg['reliability'] = agg['reliability_raw']

    # points efficiency
    agg['points_eff'] = agg['total_points'] / agg['races_count'].replace(0,1)

    # execution == avg position gained from grid
    agg['execution'] = agg['avg_pos_gain'].fillna(0)

    # pace: inverse of avg_q_pos if available else inverse of lap_mean
    agg['pace'] = agg.apply(lambda r: (1.0 / r['avg_q_pos']) if (not pd.isna(r.get('avg_q_pos')) and r.get('avg_q_pos')>0) else (1.0 / r['lap_mean'] if r.get('lap_mean') else 0), axis=1)

    # consistency score: inverse of lap std
    agg['consistency'] = agg['lap_std'].apply(lambda x: (1.0/x) if (x and x>0) else 0)

    # quali_strength (normalize 1/avg_q_pos)
    agg['quali_strength'] = agg['avg_q_pos'].apply(lambda x: (1.0/x) if (not pd.isna(x) and x>0) else 0)

    # potential: based on age (if drivers.dob present)
    if not drivers.empty and 'dob' in drivers.columns:
        drivers2 = drivers[['driverId','dob']].copy()
        # ensure numeric driverId
        try:
            drivers2['driverId'] = drivers2['driverId'].astype(int)
        except Exception:
            pass
        drivers2['age'] = pd.to_datetime('today') - pd.to_datetime(drivers2['dob'], errors='coerce')
        drivers2['age'] = drivers2['age'].dt.days / 365.25
        drivers2['potential'] = drivers2['age'].apply(lambda a: (1/(a+0.0001)) if pd.notna(a) else 0)
        agg = agg.merge(drivers2[['driverId','age','potential']], on='driverId', how='left')
    else:
        agg['age'] = np.nan
        agg['potential'] = 0

    # normalize key scores 0-1
    score_cols = ['pace','execution','consistency','reliability','points_eff','quali_strength','potential']
    for c in score_cols:
        col = agg[c].fillna(0).astype(float)
        if col.max() > col.min():
            agg[c+'_norm'] = (col - col.min()) / (col.max() - col.min())
        else:
            agg[c+'_norm'] = 0.0

    # collect features to return
    feat = agg[['driverId','races_count','total_points','age','avg_finish','reliability_raw',
                'pace_norm','execution_norm','consistency_norm','reliability_norm',
                'points_eff_norm','quali_strength_norm','potential_norm']].copy()

    # rename for clarity
    feat = feat.rename(columns={
        'pace_norm':'pace',
        'execution_norm':'execution',
        'consistency_norm':'consistency',
        'reliability_norm':'reliability',
        'points_eff_norm':'points_efficiency',
        'quali_strength_norm':'quali_strength',
        'potential_norm':'potential'
    })

    return feat


def _is_dnf_status(status_text):
    if pd.isna(status_text):
        return True
    s = str(status_text).strip().lower()
    finish_keywords = ['finished', 'lap', 'running', 'classified']
    for kw in finish_keywords:
        if kw in s:
            return False
    return True


def _filter_race_ids_by_year(races_df, year):
    if races_df is None or races_df.empty or year is None:
        return None
    return races_df.loc[races_df['year'] == int(year), 'raceId'].unique()


def driver_season_trend(dfs, driver_id, year=None):
    results = dfs.get('results', pd.DataFrame())
    races = dfs.get('races', pd.DataFrame())
    standings = dfs.get('driver_standings', pd.DataFrame())
    status_df = dfs.get('status', pd.DataFrame())

    if results.empty or races.empty or driver_id is None:
        return pd.DataFrame()

    race_filter = _filter_race_ids_by_year(races, year)
    df = results[results['driverId'] == driver_id].copy()
    if race_filter is not None:
        df = df[df['raceId'].isin(race_filter)]
    if df.empty:
        return pd.DataFrame()

    df = df.merge(races[['raceId', 'name', 'date', 'round', 'year']], on='raceId', how='left')
    df['date'] = pd.to_datetime(df['date'], errors='coerce')
    df = df.sort_values('date')
    df['points'] = pd.to_numeric(df['points'], errors='coerce').fillna(0)
    df['grid'] = pd.to_numeric(df.get('grid'), errors='coerce')
    df['positionOrder'] = pd.to_numeric(df.get('positionOrder'), errors='coerce')
    df['cumulative_points'] = df['points'].cumsum()

    if status_df is not None and not status_df.empty and 'statusId' in df.columns:
        status_map = status_df.set_index('statusId')['status'].to_dict()
        df['status'] = df['statusId'].map(status_map)
    else:
        df['status'] = np.nan

    if standings is not None and not standings.empty:
        st_df = standings[(standings['driverId'] == driver_id) & (standings['raceId'].isin(df['raceId']))].copy()
        if not st_df.empty:
            st_df = st_df[['raceId', 'position', 'points']].rename(
                columns={'position': 'standing_position', 'points': 'standing_points'}
            )
            df = df.merge(st_df, on='raceId', how='left')
            df['cumulative_points'] = df['standing_points'].fillna(df['cumulative_points'])

    df['race_label'] = df.apply(
        lambda r: f"R{int(r['round'])}: {r['name']}" if pd.notna(r.get('round')) else r.get('name', 'Race'),
        axis=1
    )
    df['finish_position'] = df['positionOrder']

    if 'standing_position' not in df.columns:
        df['standing_position'] = np.nan
    if 'status' not in df.columns:
        df['status'] = np.nan

    trend_cols = [
        'raceId', 'race_label', 'date', 'grid', 'finish_position', 'status',
        'points', 'cumulative_points', 'standing_position'
    ]
    return df[trend_cols]


def driver_pit_insights(dfs, driver_id, year=None):
    pit_stops = dfs.get('pit_stops', pd.DataFrame())
    results = dfs.get('results', pd.DataFrame())
    races = dfs.get('races', pd.DataFrame())

    empty_payload = {
        'summary': {},
        'stop_details': pd.DataFrame(),
        'race_summary': pd.DataFrame()
    }

    if pit_stops.empty or results.empty or driver_id is None:
        return empty_payload

    race_filter = _filter_race_ids_by_year(races, year)

    pit = pit_stops[pit_stops['driverId'] == driver_id].copy()
    if race_filter is not None:
        pit = pit[pit['raceId'].isin(race_filter)]
    if pit.empty:
        return empty_payload

    pit['milliseconds'] = pd.to_numeric(pit.get('milliseconds'), errors='coerce')
    pit['lap'] = pd.to_numeric(pit.get('lap'), errors='coerce')
    pit = pit.dropna(subset=['milliseconds'])

    if pit.empty:
        return empty_payload

    stops_with_race = pit.merge(
        races[['raceId', 'name', 'round', 'date']],
        on='raceId',
        how='left'
    )
    stops_with_race['race_label'] = stops_with_race.apply(
        lambda r: f"R{int(r['round'])}" if pd.notna(r.get('round')) else str(r.get('raceId')),
        axis=1
    )

    race_summary = stops_with_race.groupby('raceId').agg(
        stop_count=('stop', 'count'),
        avg_stop_ms=('milliseconds', 'mean'),
        median_stop_ms=('milliseconds', 'median'),
        fastest_stop_ms=('milliseconds', 'min'),
        slowest_stop_ms=('milliseconds', 'max'),
        first_stop_lap=('lap', 'min')
    ).reset_index()

    res = results[(results['driverId'] == driver_id) & (results['raceId'].isin(race_summary['raceId']))].copy()
    if not res.empty:
        for col in ['grid', 'positionOrder', 'points']:
            if col in res.columns:
                res[col] = pd.to_numeric(res[col], errors='coerce')
        res['pos_change'] = res.apply(
            lambda r: (r.get('grid') or 0) - (r.get('positionOrder') if pd.notna(r.get('positionOrder')) else np.nan),
            axis=1
        )
        res = res[['raceId', 'grid', 'positionOrder', 'points', 'pos_change']]
        race_summary = race_summary.merge(res, on='raceId', how='left')

    race_summary = race_summary.merge(
        races[['raceId', 'name', 'round', 'date']],
        on='raceId',
        how='left'
    )
    race_summary['race_label'] = race_summary.apply(
        lambda r: f"R{int(r['round'])}: {r['name']}" if pd.notna(r.get('round')) else r.get('name', 'Race'),
        axis=1
    )

    summary = {
        'races_with_data': int(len(race_summary)),
        'total_stops': int(race_summary['stop_count'].sum()),
        'avg_stop_ms': float(pit['milliseconds'].mean()) if not pit.empty else np.nan,
        'fastest_stop_ms': float(pit['milliseconds'].min()) if not pit.empty else np.nan,
        'slowest_stop_ms': float(pit['milliseconds'].max()) if not pit.empty else np.nan,
        'avg_pos_change': float(race_summary['pos_change'].mean()) if 'pos_change' in race_summary.columns else np.nan
    }

    return {
        'summary': summary,
        'stop_details': stops_with_race,
        'race_summary': race_summary
    }


def driver_quali_vs_race(dfs, driver_id, year=None):
    results = dfs.get('results', pd.DataFrame())
    races = dfs.get('races', pd.DataFrame())

    empty_payload = {'summary': {}, 'by_race': pd.DataFrame()}
    if results.empty or driver_id is None:
        return empty_payload

    df = results[results['driverId'] == driver_id].copy()
    race_filter = _filter_race_ids_by_year(races, year)
    if race_filter is not None:
        df = df[df['raceId'].isin(race_filter)]
    if df.empty:
        return empty_payload

    for col in ['grid', 'positionOrder', 'points']:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    df = df.merge(
        races[['raceId', 'name', 'round', 'date', 'year']],
        on='raceId',
        how='left'
    )
    df['date'] = pd.to_datetime(df['date'], errors='coerce')
    df['race_label'] = df.apply(
        lambda r: f"R{int(r['round'])}: {r['name']}" if pd.notna(r.get('round')) else r.get('name', 'Race'),
        axis=1
    )
    df['pos_delta'] = df.apply(
        lambda r: (r.get('grid') if pd.notna(r.get('grid')) else np.nan) -
                  (r.get('positionOrder') if pd.notna(r.get('positionOrder')) else np.nan),
        axis=1
    )

    summary = {}
    if df['pos_delta'].notna().any():
        summary['avg_delta'] = float(df['pos_delta'].mean())
        best_idx = df['pos_delta'].idxmax()
        worst_idx = df['pos_delta'].idxmin()
        summary['best_gain'] = {
            'race_label': df.loc[best_idx, 'race_label'],
            'value': float(df.loc[best_idx, 'pos_delta'])
        }
        summary['worst_loss'] = {
            'race_label': df.loc[worst_idx, 'race_label'],
            'value': float(df.loc[worst_idx, 'pos_delta'])
        }
        summary['positive_share'] = float((df['pos_delta'] > 0).sum() / len(df))
    else:
        summary['avg_delta'] = np.nan
        summary['positive_share'] = np.nan

    out_cols = ['raceId', 'race_label', 'date', 'grid', 'positionOrder', 'pos_delta', 'points']
    return {'summary': summary, 'by_race': df[out_cols]}


def driver_lap_stability(dfs, driver_id, year=None):
    lap_times = dfs.get('lap_times', pd.DataFrame())
    races = dfs.get('races', pd.DataFrame())
    results = dfs.get('results', pd.DataFrame())

    empty_payload = {'summary': {}, 'per_race': pd.DataFrame()}
    if lap_times.empty or driver_id is None:
        return empty_payload

    lt = lap_times[lap_times['driverId'] == driver_id].copy()
    race_filter = _filter_race_ids_by_year(races, year)
    if race_filter is not None:
        lt = lt[lt['raceId'].isin(race_filter)]
    if lt.empty:
        return empty_payload

    for col in ['lap', 'milliseconds']:
        lt[col] = pd.to_numeric(lt[col], errors='coerce')
    lt = lt.dropna(subset=['milliseconds'])
    if lt.empty:
        return empty_payload

    agg = lt.groupby('raceId').agg(
        laps=('lap', 'max'),
        lap_mean=('milliseconds', 'mean'),
        lap_std=('milliseconds', 'std'),
        lap_min=('milliseconds', 'min'),
        lap_max=('milliseconds', 'max')
    ).reset_index()

    agg = agg.merge(
        races[['raceId', 'name', 'round', 'date']],
        on='raceId',
        how='left'
    )
    agg['race_label'] = agg.apply(
        lambda r: f"R{int(r['round'])}: {r['name']}" if pd.notna(r.get('round')) else r.get('name', 'Race'),
        axis=1
    )
    agg['date'] = pd.to_datetime(agg['date'], errors='coerce')

    if not results.empty:
        res = results[(results['driverId'] == driver_id) & (results['raceId'].isin(agg['raceId']))].copy()
        for col in ['rank', 'fastestLapTime', 'positionOrder', 'points']:
            if col in res.columns:
                res[col] = pd.to_numeric(res[col], errors='coerce')
        res = res[['raceId', 'rank', 'fastestLapTime', 'positionOrder', 'points']]
        agg = agg.merge(res, on='raceId', how='left')

    agg['lap_std_sec'] = agg['lap_std'] / 1000.0
    agg['lap_mean_sec'] = agg['lap_mean'] / 1000.0
    agg['best_lap_sec'] = agg['lap_min'] / 1000.0

    summary = {}
    std_series = agg['lap_std_sec'].dropna()
    if not std_series.empty:
        summary['avg_std_sec'] = float(std_series.mean())
        summary['best_consistency_race'] = agg.loc[std_series.idxmin(), 'race_label']
    if 'rank' in agg.columns:
        fastest_count = int((agg['rank'] == 1).sum())
        summary['fastest_lap_count'] = fastest_count
        summary['fastest_share'] = float(fastest_count / len(agg)) if len(agg) else 0.0

    out_cols = [
        'raceId', 'race_label', 'date', 'laps', 'lap_mean_sec', 'lap_std_sec',
        'best_lap_sec', 'lap_max', 'rank', 'points', 'positionOrder'
    ]
    return {'summary': summary, 'per_race': agg[out_cols]}


def driver_geo_performance(dfs, driver_id, year=None):
    results = dfs.get('results', pd.DataFrame())
    races = dfs.get('races', pd.DataFrame())
    circuits = dfs.get('circuits', pd.DataFrame())

    if results.empty or races.empty or circuits.empty or driver_id is None:
        return pd.DataFrame()

    df = results[results['driverId'] == driver_id].copy()
    race_filter = _filter_race_ids_by_year(races, year)
    if race_filter is not None:
        df = df[df['raceId'].isin(race_filter)]
    if df.empty:
        return pd.DataFrame()

    df = df.merge(
        races[['raceId', 'circuitId', 'name', 'round', 'year', 'date']],
        on='raceId',
        how='left'
    )
    df = df.merge(
        circuits[['circuitId', 'name', 'location', 'country', 'lat', 'lng', 'alt']],
        on='circuitId',
        how='left',
        suffixes=('_race', '_circuit')
    )
    for col in ['lat', 'lng', 'alt', 'points', 'positionOrder']:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    agg = df.groupby(['circuitId', 'name_circuit', 'country', 'location', 'lat', 'lng']).agg(
        races_count=('raceId', 'count'),
        avg_points=('points', 'mean'),
        avg_finish=('positionOrder', 'mean'),
        best_finish=('positionOrder', 'min'),
        podiums=('positionOrder', lambda x: int((x <= 3).sum())),
        wins=('positionOrder', lambda x: int((x == 1).sum())),
        last_year=('year', 'max')
    ).reset_index()

    agg = agg.rename(columns={'name_circuit': 'circuit_name'})
    agg['avg_finish'] = agg['avg_finish'].round(2)
    agg['avg_points'] = agg['avg_points'].round(2)

    return agg




if __name__ == '__main__':
    pass
