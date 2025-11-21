# Author : SsSzZzLl
# -*- coding = utf-8 -*-
# @Time : 2025/11/19 01:19 AM
# @Site : 
# @file : app_streamlit.py
# @Software : PyCharm
# @Description :
import pandas as pd
# src/app_streamlit.py
import streamlit as st
from pathlib import Path
import os
import data_load, preprocess, features, viz

# ensure path resolution when run as script
BASE_DIR = Path(__file__).resolve().parents[1]
ASSETS_DIR = BASE_DIR / "assets"

st.set_page_config(page_title="F1 Manager Dashboard", layout="wide", initial_sidebar_state='expanded')

# inject custom css
def load_css():
    css_path = ASSETS_DIR / "theme.css"
    if css_path.exists():
        st.markdown(f"<style>{css_path.read_text()}</style>", unsafe_allow_html=True)
    else:
        # minimal inline style
        st.markdown("""
        <style>
        .f1-header{background:linear-gradient(90deg,#111,#2b0000);padding:12px;border-radius:8px}
        .f1-card{background:rgba(18,18,18,0.7);padding:10px;border-radius:8px}
        </style>
        """, unsafe_allow_html=True)

load_css()

st.markdown('<div class="f1-header"><h1 style="margin:4px">F1 Manager — Driver Analytics</h1><div style="color:#bbb">Streamlit dashboard · F1 theme · Radar-based driver scoring</div></div>', unsafe_allow_html=True)
st.write(" ")

# load data
dfs = data_load.load_all()
dfs = preprocess.preprocess_all(dfs)

races_df = dfs.get('races', pd.DataFrame())
drivers_df = dfs.get('drivers', pd.DataFrame())

# sidebar
st.sidebar.header("Filters")
years = sorted(races_df['year'].dropna().unique().tolist(), reverse=True) if not races_df.empty else []
years_opts = ['All'] + [str(int(y)) for y in years]
sel_year = st.sidebar.selectbox("Select Year", years_opts, index=0)

# compute features
year_filter = None if sel_year == 'All' else int(sel_year)
feat = features.driver_features(dfs, year=year_filter)
if feat.empty:
    st.error("Data load failed or dataset is empty. Please make sure CSV files exist under data/.")
    st.stop()

# merge driver names
df_names = drivers_df[['driverId','forename','surname']].copy()
feat = feat.merge(df_names, on='driverId', how='left')
feat['name'] = feat['forename'].fillna('') + ' ' + feat['surname'].fillna('')

# driver selector
driver_options = feat['name'].fillna('Unknown').tolist()
sel_driver = st.sidebar.selectbox("Select Driver", driver_options)

# retrieve driver feature row
row = feat[feat['name'] == sel_driver].iloc[0]
# extra driver-level datasets
driver_id = int(row['driverId'])
trend_df = features.driver_season_trend(dfs, driver_id=driver_id, year=year_filter)
pit_data = features.driver_pit_insights(dfs, driver_id=driver_id, year=year_filter)
# display top-row KPIs
col1, col2, col3, col4 = st.columns(4)
col1.metric("Races (selected)", int(row['races_count']))
col2.metric("Total Points", f"{int(row.get('total_points',0))}")
avg_finish_val = row.get('avg_finish')
col3.metric("Avg Finish", f"{avg_finish_val:.2f}" if pd.notna(avg_finish_val) else "N/A")
rel_val = row.get('reliability_raw')
col4.metric("Reliability", f"{rel_val:.2f}" if pd.notna(rel_val) else "N/A")

# main layout: radar + details
left, right = st.columns([1,1.2])
with left:
    st.subheader("Driver Radar")
    radar_fig = viz.radar_for_driver(row, driver_name=sel_driver)
    st.plotly_chart(radar_fig, use_container_width=True)

with right:
    st.subheader("Detailed Stats")
    st.write(f"**Name:** {sel_driver}")
    st.write(f"**Age:** {row.get('age', 'N/A'):.1f} years" if not pd.isna(row.get('age')) else "")
    # show small table of raw numbers
    display_cols = ['pace','execution','consistency','reliability','points_efficiency','quali_strength','potential']
    stats = {c: float(row.get(c,0)) for c in display_cols}
    st.table(pd.DataFrame.from_dict(stats, orient='index', columns=['score']).round(3))


st.markdown("---")
st.subheader("Driver Comparison Matrix")
sel_compare = st.multiselect("Choose up to 4 drivers to compare", driver_options, default=[driver_options[0]])
if sel_compare:
    df_cmp = feat[feat['name'].isin(sel_compare)]
    if not df_cmp.empty:
        compare_cols = ['pace','execution','consistency','reliability','points_efficiency','quali_strength','potential']
        radar_data = []
        import plotly.graph_objects as go
        fig = go.Figure()
        cats = ['Pace','Execution','Consistency','Reliability','PointsEff','Quali','Potential']
        palette = ['#e10600', '#00c2ff', '#f5c518', '#34d399']
        fill_palette = [
            'rgba(225, 6, 0, 0.18)',
            'rgba(0, 194, 255, 0.18)',
            'rgba(245, 197, 24, 0.18)',
            'rgba(52, 211, 153, 0.18)'
        ]
        for idx, r in enumerate(df_cmp.itertuples(index=False)):
            vals = [getattr(r, c) for c in compare_cols]
            vals += vals[:1]
            color = palette[idx % len(palette)]
            fill_color = fill_palette[idx % len(fill_palette)]
            fig.add_trace(go.Scatterpolar(
                r=vals,
                theta=cats + [cats[0]],
                fill='toself',
                fillcolor=fill_color,
                line=dict(color=color, width=3),
                marker=dict(color=color, size=6),
                name=getattr(r, 'name', f'Driver {idx+1}'),
                hovertemplate='%{theta}: %{r:.2f}<extra></extra>'
            ))
        fig.update_layout(
            polar=dict(
                radialaxis=dict(
                    visible=True,
                    range=[0,1],
                    tickfont=dict(color='#141414', size=12, family='Rajdhani,Roboto,Arial'),
                    gridcolor='rgba(0,0,0,0.16)',
                    linecolor='rgba(0,0,0,0.3)'
                ),
                angularaxis=dict(
                    tickfont=dict(color='#1c1c1c', size=13, family='Rajdhani,Roboto,Arial'),
                    gridcolor='rgba(0,0,0,0.12)',
                    linecolor='rgba(0,0,0,0.25)'
                )
            ),
            showlegend=True,
            legend=dict(
                font=dict(color='#fff'),
                bgcolor='rgba(0,0,0,0.3)',
                bordercolor='rgba(255,255,255,0.1)',
                borderwidth=1
            ),
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)'
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No comparison entries found.")

st.markdown("---")
st.subheader("Strategy Execution & Pit Efficiency")
pit_summary = pit_data.get('summary') if pit_data else {}
race_summary = pit_data.get('race_summary') if pit_data else pd.DataFrame()
stop_details = pit_data.get('stop_details') if pit_data else pd.DataFrame()

if pit_summary and not stop_details.empty:
    def _fmt_ms(ms):
        return f"{ms/1000:.2f}s" if pd.notna(ms) else "N/A"

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Avg Pit Stop Time", _fmt_ms(pit_summary.get('avg_stop_ms')))
    c2.metric("Fastest Pit Stop", _fmt_ms(pit_summary.get('fastest_stop_ms')))
    c3.metric("Total Pit Stops", pit_summary.get('total_stops', 0))
    avg_pos_change = pit_summary.get('avg_pos_change')
    c4.metric("Avg Position Delta After Stops", f"{avg_pos_change:.2f}" if pd.notna(avg_pos_change) else "N/A")

    pit_fig = viz.pit_stop_distribution(stop_details)
    st.plotly_chart(pit_fig, use_container_width=True)

    if not race_summary.empty:
        race_table = race_summary[['race_label', 'stop_count', 'avg_stop_ms', 'fastest_stop_ms', 'slowest_stop_ms', 'first_stop_lap', 'grid', 'positionOrder', 'points', 'pos_change']].rename(columns={
            'race_label': 'Race',
            'stop_count': 'Pit Stops',
            'avg_stop_ms': 'Avg Time (ms)',
            'fastest_stop_ms': 'Fastest (ms)',
            'slowest_stop_ms': 'Slowest (ms)',
            'first_stop_lap': 'First Stop Lap',
            'grid': 'Starting Pos',
            'positionOrder': 'Finish Pos',
            'points': 'Points',
            'pos_change': 'Grid-Finish Delta'
        })
        st.dataframe(race_table, use_container_width=True, hide_index=True)
else:
    st.info("No pit stop records for this driver in the selected year.")

# Year / season context
st.markdown("---")
st.subheader("Grid vs Finish Overview")
if trend_df is not None and not trend_df.empty:
    trend_view = trend_df[['race_label', 'grid', 'finish_position']].dropna(subset=['grid', 'finish_position']).copy()
    if not trend_view.empty:
        trend_view['grid'] = pd.to_numeric(trend_view['grid'], errors='coerce')
        trend_view['finish_position'] = pd.to_numeric(trend_view['finish_position'], errors='coerce')
        trend_view = trend_view.dropna(subset=['grid', 'finish_position'])
    if trend_view is not None and not trend_view.empty:
        grid_finish_fig = viz.grid_vs_finish_chart(trend_view)
        st.plotly_chart(grid_finish_fig, use_container_width=True)
        trend_view['delta'] = trend_view['finish_position'] - trend_view['grid']
        st.dataframe(
            trend_view[['race_label', 'grid', 'finish_position', 'delta']].rename(columns={
                'race_label': 'Race',
                'grid': 'Grid',
                'finish_position': 'Finish',
                'delta': 'Finish-Grid'
            }),
            use_container_width=True,
            hide_index=True
        )
    else:
        st.info("No grid/finish records available for this driver.")
else:
    st.info("No season records for this driver in the selected year.")

st.markdown("---")
st.subheader("Driver Season Trend")
if trend_df is not None and not trend_df.empty:
    trend_fig = viz.season_trend_chart(trend_df)
    st.plotly_chart(trend_fig, use_container_width=True)
    trend_table = trend_df[['race_label', 'grid', 'finish_position', 'status', 'points', 'cumulative_points', 'standing_position']].rename(columns={
        'race_label': 'Race',
        'grid': 'Grid',
        'finish_position': 'Finish Pos',
        'status': 'Status',
        'points': 'Points',
        'cumulative_points': 'Cumulative Points',
        'standing_position': 'Championship Rank'
    })
    st.dataframe(trend_table, use_container_width=True, hide_index=True)
else:
    st.info("No season records for this driver in the selected year.")

st.subheader("Qualifying vs Race Conversion")
quali_payload = features.driver_quali_vs_race(dfs, driver_id=driver_id, year=year_filter)
quali_df = quali_payload.get('by_race')
if quali_df is not None and not quali_df.empty:
    q_summary = quali_payload.get('summary', {})
    qc1, qc2, qc3 = st.columns(3)
    avg_delta = q_summary.get('avg_delta')
    qc1.metric("Avg Net Positions", f"{avg_delta:+.2f}" if avg_delta is not None and pd.notna(avg_delta) else "N/A")
    best_gain = q_summary.get('best_gain', {})
    worst_loss = q_summary.get('worst_loss', {})
    best_label = best_gain.get('race_label', '')
    worst_label = worst_loss.get('race_label', '')
    qc2.metric("Best Charge", f"{best_gain.get('value', 0):+.0f}")
    if best_label:
        qc2.caption(best_label)
    qc3.metric("Toughest Race", f"{worst_loss.get('value', 0):+.0f}")
    if worst_label:
        qc3.caption(worst_label)
    q_fig = viz.qualifying_vs_race_chart(quali_df.sort_values('date'))
    st.plotly_chart(q_fig, use_container_width=True)
    st.dataframe(
        quali_df[['race_label', 'grid', 'positionOrder', 'pos_delta', 'points']].rename(columns={
            'race_label': 'Race',
            'grid': 'Grid',
            'positionOrder': 'Finish',
            'pos_delta': 'Net Gain',
            'points': 'Points'
        }),
        use_container_width=True,
        hide_index=True
    )
else:
    st.info("No qualifying vs race data available for this selection.")

st.markdown("---")
st.subheader("Lap Time Consistency & Fastest Laps")
lap_payload = features.driver_lap_stability(dfs, driver_id=driver_id, year=year_filter)
lap_df = lap_payload.get('per_race')
if lap_df is not None and not lap_df.empty:
    l_summary = lap_payload.get('summary', {})
    lc1, lc2, lc3 = st.columns(3)
    avg_std = l_summary.get('avg_std_sec')
    lc1.metric("Avg Lap Std (s)", f"{avg_std:.3f}" if avg_std else "N/A")
    best_consistency_label = l_summary.get('best_consistency_race')
    best_consistency_value = "—"
    if best_consistency_label:
        best_consistency_value = best_consistency_label.split(':')[0].strip() if ':' in best_consistency_label else best_consistency_label
    lc2.metric("Best Consistency", best_consistency_value)
    if best_consistency_label:
        lc2.caption(best_consistency_label)
    fastest_count = l_summary.get('fastest_lap_count')
    fastest_share = l_summary.get('fastest_share')
    fastest_pct_text = f"{fastest_share*100:.1f}%" if fastest_share is not None else ""
    lc3.metric("Fastest Laps", str(fastest_count or 0))
    if fastest_pct_text:
        lc3.caption(f"{fastest_pct_text} of races")
    lap_fig = viz.lap_stability_chart(lap_df.sort_values('date'))
    st.plotly_chart(lap_fig, use_container_width=True)
    rank_fig = viz.fastest_lap_rank_chart(lap_df.sort_values('date'))
    if rank_fig.data:
        st.plotly_chart(rank_fig, use_container_width=True)
else:
    st.info("No lap time records for this driver in the selected range.")

st.write(" ")
st.markdown('<div style="color:#777;font-size:12px">Signature: SsSzZzLl</div>', unsafe_allow_html=True)

if __name__ == '__main__':
    pass
