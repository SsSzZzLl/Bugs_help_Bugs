# Author : SsSzZzLl
# -*- coding = utf-8 -*-
# @Time : 2025/11/19 01:19 AM
# @Site :
# @file : viz.py
# @Software : PyCharm
# @Description :

# src/viz.py
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd

def radar_for_driver(feat_row, driver_name="Driver"):
    """
    feat_row: Series with keys: pace, execution, consistency, reliability, points_efficiency, quali_strength, potential
    returns plotly Figure
    """
    categories = ['Pace','Execution','Consistency','Reliability','PointsEff','Quali','Potential']
    values = [
        float(feat_row.get('pace',0)),
        float(feat_row.get('execution',0)),
        float(feat_row.get('consistency',0)),
        float(feat_row.get('reliability',0)),
        float(feat_row.get('points_efficiency',0)),
        float(feat_row.get('quali_strength',0)),
        float(feat_row.get('potential',0)),
    ]
    # close circle
    values += values[:1]
    fig = go.Figure(
        data=[
            go.Scatterpolar(r=values, theta=categories + [categories[0]], fill='toself', name=driver_name,
                            hovertemplate='%{theta}: %{r:.2f}<extra></extra>')
        ]
    )
    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 1],
                tickfont=dict(color='#171717', size=12, family='Rajdhani,Roboto,Arial'),
                gridcolor='rgba(0,0,0,0.18)',
                linecolor='rgba(0,0,0,0.35)'
            ),
            angularaxis=dict(
                tickfont=dict(color='#202020', size=13, family='Rajdhani,Roboto,Arial'),
                gridcolor='rgba(0,0,0,0.12)',
                linecolor='rgba(0,0,0,0.25)'
            )
        ),
        showlegend=False,
        margin=dict(l=30, r=30, t=30, b=30),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
    )
    return fig

def bar_driver_points(df_feat, drivers_df, top_n=10):
    # df_feat has driverId and total_points maybe; join drivers for labels
    df = df_feat.copy()
    if 'total_points' in df.columns:
        df = df.sort_values('total_points', ascending=False).head(top_n)
    else:
        df = df.sort_values('races_count', ascending=False).head(top_n)
    df = df.merge(drivers_df[['driverId','forename','surname']], on='driverId', how='left')
    df['name'] = df['forename'].fillna('') + ' ' + df['surname'].fillna('')
    fig = px.bar(df, x='name', y='total_points' if 'total_points' in df.columns else 'races_count', title='Top Drivers', labels={'name':'Driver'})
    fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font_color='white', title={'x':0.5})
    return fig


def season_trend_chart(trend_df):
    if trend_df is None or trend_df.empty:
        return go.Figure()

    df = trend_df.sort_values('date').copy()
    df['race_label'] = df['race_label'].fillna('Race')

    fig = make_subplots(specs=[[{"secondary_y": True}]])

    fig.add_trace(
        go.Bar(
            x=df['race_label'],
            y=df['points'],
            name='Race Points',
            marker_color='#e10600',
            hovertemplate='Points: %{y:.1f}<extra></extra>'
        ),
        secondary_y=False
    )

    fig.add_trace(
        go.Scatter(
            x=df['race_label'],
            y=df['cumulative_points'],
            name='Cumulative Points',
            mode='lines+markers',
            line=dict(color='#f5c518', width=3),
            hovertemplate='Cumulative Points: %{y:.1f}<extra></extra>'
        ),
        secondary_y=False
    )

    if 'standing_position' in df.columns and df['standing_position'].notna().any():
        fig.add_trace(
            go.Scatter(
                x=df['race_label'],
                y=df['standing_position'],
                name='Championship Rank',
                mode='lines+markers',
                line=dict(color='#00c2ff', dash='dot'),
                hovertemplate='Rank: %{y}<extra></extra>'
            ),
            secondary_y=True
        )

    fig.update_layout(
        showlegend=True,
        legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1),
        margin=dict(l=30, r=30, t=30, b=40),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)'
    )
    fig.update_xaxes(title_text='Race')
    fig.update_yaxes(title_text='Points', secondary_y=False)
    fig.update_yaxes(title_text='Rank (lower is better)', secondary_y=True, autorange='reversed')

    return fig


def pit_stop_distribution(stop_details):
    if stop_details is None or stop_details.empty:
        return go.Figure()

    df = stop_details.copy()
    df['seconds'] = df['milliseconds'] / 1000.0
    df['race_label'] = df['race_label'].fillna('Race')

    fig = px.box(
        df.sort_values('date'),
        x='race_label',
        y='seconds',
        points='all',
        color_discrete_sequence=['#ff5f1f'],
        labels={'race_label': 'Race', 'seconds': 'Pit Stop Time (s)'},
        title='Pit Stop Time Distribution'
    )
    fig.update_traces(marker=dict(size=6, opacity=0.6))
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font_color='white',
        showlegend=False,
        margin=dict(l=30, r=30, t=40, b=40)
    )
    return fig


def qualifying_vs_race_chart(df):
    if df is None or df.empty:
        return go.Figure()
    colors = ['#16a34a' if v > 0 else '#dc2626' if v < 0 else '#9ca3af' for v in df['pos_delta'].fillna(0)]
    labels = df['race_label'].tolist()
    abbrev = []
    round_counter = {}
    for label in labels:
        short = label.split(':')[0] if ':' in label else label
        if short in round_counter:
            round_counter[short] += 1
            short_display = f"{short}#{round_counter[short]}"
        else:
            round_counter[short] = 1
            short_display = short
        abbrev.append(short_display.strip())

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=abbrev,
            y=df['pos_delta'],
            marker_color=colors,
            text=[f"{v:+.1f}" if pd.notna(v) else '' for v in df['pos_delta']],
            textposition='outside',
            name='Grid → Finish delta'
        )
    )
    fig.add_hline(y=0, line_color='rgba(255,255,255,0.4)', line_width=1)
    fig.update_layout(
        margin=dict(l=30, r=30, t=30, b=40),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        showlegend=False,
        yaxis_title='Positions gained (+) / lost (-)',
        xaxis=dict(
            tickangle=0,
            tickfont=dict(size=11),
            ticks=''
        )
    )
    return fig


def lap_stability_chart(df):
    if df is None or df.empty:
        return go.Figure()
    labels = df['race_label'].tolist()
    abbrev = []
    round_counter = {}
    for label in labels:
        short = label.split(':')[0] if ':' in label else label
        if short in round_counter:
            round_counter[short] += 1
            short_display = f"{short}#{round_counter[short]}"
        else:
            round_counter[short] = 1
            short_display = short
        abbrev.append(short_display.strip())

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=abbrev,
            y=df['lap_std_sec'],
            mode='lines+markers',
            line=dict(color='#00c2ff', width=3),
            marker=dict(size=8, color='#00c2ff'),
            name='Lap Std Dev (s)',
            hovertemplate='%{x}<br>Std: %{y:.3f}s<extra></extra>'
        )
    )
    fig.update_layout(
        margin=dict(l=30, r=30, t=30, b=40),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        yaxis_title='Lap time std (s)',
        xaxis=dict(
            tickangle=0,
            tickfont=dict(size=11),
            ticks=''
        )
    )
    return fig


def fastest_lap_rank_chart(df):
    if df is None or df.empty or 'rank' not in df.columns:
        return go.Figure()

    labels = df['race_label'].tolist()
    abbrev = []
    round_counter = {}
    for label in labels:
        short = label.split(':')[0] if ':' in label else label
        if short in round_counter:
            round_counter[short] += 1
            short_display = f"{short}#{round_counter[short]}"
        else:
            round_counter[short] = 1
            short_display = short
        abbrev.append(short_display.strip())

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=abbrev,
            y=df['rank'],
            mode='markers+lines',
            line=dict(color='#f5c518', dash='dot'),
            marker=dict(size=9, color='#f5c518'),
            name='Fastest Lap Rank',
            hovertemplate='%{x}<br>Rank: %{y}<extra></extra>'
        )
    )
    fig.update_layout(
        yaxis=dict(autorange='reversed', title='Fastest lap rank (1 = best)'),
        margin=dict(l=30, r=30, t=30, b=40),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        xaxis=dict(
            tickangle=0,
            tickfont=dict(size=11),
            ticks=''
        )
    )
    return fig


def grid_vs_finish_chart(df):
    if df is None or df.empty:
        return go.Figure()
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df['race_label'],
            y=df['grid'],
            mode='lines+markers',
            line=dict(color='#ff6b6b', width=3),
            marker=dict(size=8, color='#ff6b6b'),
            name='Grid',
            hovertemplate='%{x}<br>Grid: %{y}<extra></extra>'
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df['race_label'],
            y=df['finish_position'],
            mode='lines+markers',
            line=dict(color='#4ade80', width=3),
            marker=dict(size=8, color='#4ade80'),
            name='Finish',
            hovertemplate='%{x}<br>Finish: %{y}<extra></extra>'
        )
    )
    fig.update_layout(
        margin=dict(l=30, r=30, t=30, b=80),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        yaxis=dict(title='Position (lower is better)', autorange='reversed'),
        xaxis_tickangle=-35,
        legend=dict(
            bgcolor='rgba(0,0,0,0.3)',
            bordercolor='rgba(255,255,255,0.1)',
            borderwidth=1
        )
    )
    return fig


def driver_geo_map(df, selected_circuit_id=None):
    if df is None or df.empty:
        return go.Figure()
    fig = px.scatter_geo(
        df,
        lat='lat',
        lon='lng',
        color='avg_points',
        size='races_count',
        hover_name='circuit_name',
        hover_data={
            'country': True,
            'avg_finish': ':.2f',
            'avg_points': ':.2f',
            'podiums': True,
            'wins': True,
            'last_year': True
        },
        color_continuous_scale=['#222222', '#e10600', '#ffd166'],
        projection='natural earth',
        custom_data=['circuitId', 'circuit_name']
    )
    fig.update_layout(
        margin=dict(l=0, r=0, t=0, b=0),
        paper_bgcolor='rgba(0,0,0,0)',
        geo=dict(
            bgcolor='rgba(0,0,0,0)',
            showland=True,
            landcolor='rgba(20,20,20,0.8)',
            lakecolor='rgba(0,0,0,0)',
            coastlinecolor='rgba(255,255,255,0.2)'
        ),
        coloraxis_colorbar=dict(title='Avg Points')
    )
    if selected_circuit_id is not None and 'circuitId' in df.columns:
        highlight = df[df['circuitId'] == selected_circuit_id]
        if not highlight.empty:
            fig.add_trace(
                go.Scattergeo(
                    lat=highlight['lat'],
                    lon=highlight['lng'],
                    mode='markers',
                    marker=dict(
                        size=[max(12, s * 0.6 + 8) for s in highlight['races_count']],
                        color='rgba(0,0,0,0)',
                        line=dict(color='#ffffff', width=3)
                    ),
                    hoverinfo='skip',
                    showlegend=False
                )
            )
    return fig


if __name__ == '__main__':
    pass
