import random
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

st.set_page_config(
    page_title="UEIP — Urban Emotional Intelligence Platform",
    page_icon="🏙️",
    layout="wide",
)

API_BASE = "http://localhost:8000"


def add_now_marker(fig, x_value, label):
    x_dt = pd.Timestamp(x_value).to_pydatetime()
    fig.add_shape(
        type="line",
        x0=x_dt,
        x1=x_dt,
        y0=0,
        y1=1,
        xref="x",
        yref="paper",
        line=dict(color="gray", width=1, dash="solid"),
    )
    fig.add_annotation(
        x=x_dt,
        xref="x",
        y=1,
        yref="paper",
        text=label,
        showarrow=False,
        xanchor="left",
        yanchor="bottom",
        font=dict(color="gray"),
    )


def safe_get(url):
    try:
        r = requests.get(url, timeout=5)
        if r.status_code == 200:
            return r.json()
    except Exception:
        return None
    return None


st.title("🏙️ Urban Emotional Intelligence Platform")
st.caption("Jakarta, Indonesia · Real-time City Mood Intelligence · Powered by IndoBERT + TFT")

mood_data = safe_get(f"{API_BASE}/mood/current")
with st.sidebar:
    st.markdown("## UEIP Demo")
    st.caption("Urban Emotional Intelligence Platform • Jakarta Monitoring")
    st.divider()
    time_range = st.radio("Time range", ["Last 24h", "Last 7d", "Last 30d"], index=1)
    granularity = st.selectbox("Granularity", ["Hourly", "Daily"], index=0)
    if st.button("Refresh data", type="primary", use_container_width=True):
        st.rerun()
    st.divider()
    st.markdown("### Quick links")
    c1, c2 = st.columns(2)
    with c1:
        st.link_button("API Docs", "http://localhost:8000/docs", use_container_width=True)
        st.link_button("MLflow", "http://localhost:5001", use_container_width=True)
    with c2:
        st.link_button("Airflow", "http://localhost:8080", use_container_width=True)
        st.link_button("Grafana", "http://localhost:3000", use_container_width=True)
    st.caption("Tip: Use fullscreen for clean screenshots.")

hours_history = 24 if time_range == "Last 24h" else 168 if time_range == "Last 7d" else 720
history_data = safe_get(f"{API_BASE}/mood/history?hours={hours_history}")
spatial_data = safe_get(f"{API_BASE}/mood/spatial")
topics_data = safe_get(f"{API_BASE}/mood/topics")
pred_data = safe_get(f"{API_BASE}/prediction/latest")

if not mood_data:
    st.warning("API not reachable — showing demo data")
    mood_data = {
        "overall_score": 38.5,
        "stress_level": "high_stress",
        "dominant_emotion": "frustration",
        "tweet_volume": 4823,
        "dominant_topic_label": "Kemacetan Lalu Lintas",
        "data_freshness_minutes": 8,
        "narrative": "Kota Jakarta sedang mengalami tekanan tinggi. Kemacetan parah di koridor Sudirman-Thamrin menjadi pemicu utama. Gangguan KRL Commuter Line memperburuk situasi, diikuti cuaca panas ekstrem 34°C dengan AQI tidak sehat.",
        "emotion_scores": {"anxiety": 64.2, "joy": 34.8, "frustration": 74.1, "fatigue": 58.3, "anger": 48.7},
        "signal_contributions": [
            {"source": "Social Media", "magnitude_pct": 35.2, "direction": "negative"},
            {"source": "Traffic", "magnitude_pct": 25.8, "direction": "negative"},
            {"source": "Weather", "magnitude_pct": 15.3, "direction": "negative"},
            {"source": "News", "magnitude_pct": 14.7, "direction": "negative"},
            {"source": "Events", "magnitude_pct": 9.0, "direction": "neutral"},
        ],
        "contributing_factors": [
            {"factor_name": "Kemacetan Parah Sudirman", "factor_type": "traffic", "direction": "negative", "magnitude": 0.88, "detail": "Indeks kemacetan 88%"},
            {"factor_name": "Suhu 34°C AQI 142", "factor_type": "weather", "direction": "negative", "magnitude": 0.71, "detail": "Cuaca panas ekstrem"},
            {"factor_name": "Trending: Keluhan KRL", "factor_type": "social", "direction": "negative", "magnitude": 0.68, "detail": "4,823 tweet frustasi"},
        ],
    }

if not history_data:
    hours = 168
    base = datetime.now().replace(minute=0, second=0, microsecond=0)
    pts = []
    prev = 44.0
    for i in range(hours, 0, -1):
        t = base - timedelta(hours=i)
        h = t.hour
        target = random.uniform(28, 40) if h in [7, 8, 17, 18] else random.uniform(42, 60)
        score = round(prev * 0.65 + target * 0.35, 2)
        prev = score
        pts.append(
            {
                "scored_at": t.isoformat(),
                "overall_score": score,
                "anxiety_score": min(95, score * 1.4 + 10),
                "frustration_score": min(95, score * 1.3 + 15 if h in [7, 8, 17, 18] else score * 0.8),
                "joy_score": max(10, 85 - score),
            }
        )
    history_data = {"data_points": pts}

score = float(mood_data["overall_score"])
stress = str(mood_data["stress_level"]).replace("_", " ").title()
tweets = int(mood_data.get("tweet_volume", 0))
freshness = int(mood_data.get("data_freshness_minutes", 0))

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("🎯 City Mood Score", f"{score:.1f}/100", delta=f"{random.uniform(-3, 3):.1f} vs last hour")
c2.metric("⚡ Stress Level", stress)
c3.metric("🐦 Tweet Volume/hr", f"{tweets:,}")
c4.metric("🕐 Data Freshness", f"{freshness} min ago")
c5.metric("📊 Dominant Emotion", str(mood_data.get("dominant_emotion", "neutral")).title())

st.divider()

col_left, col_right = st.columns([1, 2])

with col_left:
    fig_gauge = go.Figure(
        go.Indicator(
            mode="gauge+number+delta",
            value=score,
            delta={"reference": 50, "valueformat": ".1f"},
            title={"text": "City Mood Score<br><span style='font-size:13px;color:gray'>0=Crisis · 50=Neutral · 100=Joyful</span>"},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1},
                "bar": {"color": "#1D9E75" if score > 55 else "#EF9F27" if score > 40 else "#E24B4A"},
                "steps": [
                    {"range": [0, 25], "color": "#FCEBEB"},
                    {"range": [25, 40], "color": "#FAEEDA"},
                    {"range": [40, 55], "color": "#F1EFE8"},
                    {"range": [55, 70], "color": "#EAF3DE"},
                    {"range": [70, 100], "color": "#E1F5EE"},
                ],
                "threshold": {"line": {"color": "red", "width": 3}, "thickness": 0.8, "value": 35},
            },
        )
    )
    fig_gauge.update_layout(height=280, margin=dict(l=20, r=20, t=60, b=20))
    st.plotly_chart(fig_gauge, use_container_width=True)

    emotions = dict(mood_data.get("emotion_scores", {}))
    labels = list(emotions.keys())
    values = [float(emotions[k]) for k in labels] if labels else [62.0, 38.0, 71.0, 58.0, 45.0]
    values_closed = values + [values[0]]
    labels_closed = labels + [labels[0]] if labels else ["anxiety", "joy", "frustration", "fatigue", "anger", "anxiety"]
    fig_radar = go.Figure(
        go.Scatterpolar(
            r=values_closed,
            theta=labels_closed,
            fill="toself",
            fillcolor="rgba(232,89,60,0.2)",
            line=dict(color="#E8593C", width=2),
            name="Current",
        )
    )
    fig_radar.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
        title="Emotion Breakdown",
        height=300,
        margin=dict(l=40, r=40, t=50, b=20),
    )
    st.plotly_chart(fig_radar, use_container_width=True)

with col_right:
    pts = history_data["data_points"]
    df = pd.DataFrame(pts)
    df["scored_at"] = pd.to_datetime(df["scored_at"])
    df = df.sort_values("scored_at")

    fig_timeline = go.Figure()
    fig_timeline.add_hrect(y0=0, y1=35, fillcolor="rgba(226,75,74,0.07)", line_width=0)
    fig_timeline.add_hrect(y0=35, y1=50, fillcolor="rgba(239,159,39,0.05)", line_width=0)
    fig_timeline.add_hrect(y0=65, y1=100, fillcolor="rgba(29,158,117,0.06)", line_width=0)
    for y, label, color in [(35, "Crisis Threshold", "#E24B4A"), (50, "Neutral", "#888"), (65, "Positive", "#1D9E75")]:
        fig_timeline.add_hline(y=y, line_dash="dash", line_color=color, opacity=0.5, annotation_text=label, annotation_position="right")
    fig_timeline.add_trace(
        go.Scatter(
            x=df["scored_at"],
            y=df["overall_score"],
            mode="lines",
            name="City Mood Score",
            line=dict(color="#1D9E75", width=2.5),
            fill="tozeroy",
            fillcolor="rgba(29,158,117,0.08)",
        )
    )
    if "frustration_score" in df.columns:
        fig_timeline.add_trace(
            go.Scatter(
                x=df["scored_at"],
                y=df["frustration_score"],
                mode="lines",
                name="Frustration",
                line=dict(color="#E8593C", width=1.5, dash="dot"),
                opacity=0.7,
            )
        )
    if "anxiety_score" in df.columns:
        fig_timeline.add_trace(
            go.Scatter(
                x=df["scored_at"],
                y=df["anxiety_score"],
                mode="lines",
                name="Anxiety",
                line=dict(color="#EF9F27", width=1.5, dash="dot"),
                opacity=0.7,
            )
        )
    add_now_marker(fig_timeline, df["scored_at"].max(), "NOW")
    fig_timeline.update_layout(
        title=f"City Mood Score — {time_range} with Emotion Overlays",
        xaxis_title="Waktu (WIB)",
        yaxis_title="Score (0-100)",
        yaxis=dict(range=[0, 100]),
        height=600,
        legend=dict(orientation="h", y=-0.15),
        margin=dict(l=20, r=80, t=50, b=20),
        hovermode="x unified",
    )
    st.plotly_chart(fig_timeline, use_container_width=True)

st.divider()

c1, c2, c3 = st.columns([1, 1, 1])

with c1:
    st.subheader("📡 Signal Contributions")
    contribs = list(mood_data.get("signal_contributions", []))
    if contribs:
        labels = [c["source"] for c in contribs]
        values = [float(c["magnitude_pct"]) for c in contribs]
        colors = [
            "#E24B4A" if c.get("direction") == "negative" else "#1D9E75" if c.get("direction") == "positive" else "#888"
            for c in contribs
        ]
        fig_bar = go.Figure(
            go.Bar(
                x=values,
                y=labels,
                orientation="h",
                marker_color=colors,
                text=[f"{v:.1f}%" for v in values],
                textposition="inside",
            )
        )
        fig_bar.update_layout(title="Apa yang Mempengaruhi Mood?", xaxis_title="Kontribusi (%)", height=300, margin=dict(l=10, r=10, t=40, b=20))
        st.plotly_chart(fig_bar, use_container_width=True)

with c2:
    st.subheader("⚠️ Faktor Utama Hari Ini")
    factors = list(mood_data.get("contributing_factors", []))
    for f in factors[:5]:
        icon = "🚗" if f.get("factor_type") == "traffic" else "🌤️" if f.get("factor_type") == "weather" else "🐦" if f.get("factor_type") == "social" else "📰" if f.get("factor_type") == "news" else "📅"
        st.markdown(f"{icon} **{f.get('factor_name','')}**")
        st.progress(float(f.get("magnitude", 0.0)), text=f"Magnitude: {float(f.get('magnitude', 0.0)):.0%}")
        st.caption(str(f.get("detail", "")))

with c3:
    st.subheader("💬 Analisis Naratif")
    narrative = str(mood_data.get("narrative", ""))
    st.info(f"🤖 **AI Attribution Report**\n\n{narrative}")
    st.caption(f"📍 Topik dominan: **{mood_data.get('dominant_topic_label','N/A')}**")
    st.caption(f"⏰ Data diperbarui: {freshness} menit lalu")
    st.caption(f"🔧 Model version: {mood_data.get('model_version','fusion-v1.2')}")

st.divider()

st.subheader("🗺️ Peta Kondisi Kemacetan Jakarta")

if spatial_data and spatial_data.get("districts"):
    districts = spatial_data["districts"]
    df_map = pd.DataFrame(districts)
    df_map["size"] = df_map["congestion_index"] * 20 + 5
    df_map["status"] = df_map["congestion_index"].apply(lambda x: "🔴 Macet Total" if x > 0.8 else "🟠 Padat" if x > 0.6 else "🟡 Sedang" if x > 0.4 else "🟢 Lancar")
    fig_map = px.scatter_mapbox(
        df_map,
        lat="lat",
        lon="lon",
        size="size",
        color="congestion_index",
        color_continuous_scale=["#1D9E75", "#F0C040", "#E24B4A"],
        range_color=[0, 1],
        hover_name="district_name",
        hover_data={"congestion_index": ":.0%", "status": True, "size": False, "lat": False, "lon": False},
        zoom=10.5,
        center={"lat": -6.2088, "lon": 106.8456},
        mapbox_style="carto-positron",
        size_max=25,
    )
    fig_map.update_layout(height=500, margin=dict(l=0, r=0, t=0, b=0), coloraxis_colorbar=dict(title="Kemacetan", tickformat=".0%"))
    st.plotly_chart(fig_map, use_container_width=True)
    worst = spatial_data.get("worst_districts", ["N/A"])
    best = spatial_data.get("best_districts", ["N/A"])
    mc1, mc2 = st.columns(2)
    mc1.error(f"🔴 Paling Macet: **{', '.join(worst[:3])}**")
    mc2.success(f"🟢 Paling Lancar: **{', '.join(best[:3])}**")
else:
    st.warning("Spatial data not available")

st.divider()

st.subheader("📈 Prediksi Mood 72 Jam ke Depan")

if pred_data and pred_data.get("predictions"):
    preds = pred_data["predictions"]
    df_pred = pd.DataFrame(preds)
    df_pred["target_hour"] = pd.to_datetime(df_pred["target_hour"])

    fig_pred = go.Figure()
    df_hist = pd.DataFrame(history_data["data_points"])
    df_hist["scored_at"] = pd.to_datetime(df_hist["scored_at"])
    df_hist_24 = df_hist.tail(24)
    fig_pred.add_trace(go.Scatter(x=df_hist_24["scored_at"], y=df_hist_24["overall_score"], mode="lines", name="Historical", line=dict(color="#1D9E75", width=2.5)))
    fig_pred.add_trace(
        go.Scatter(
            x=df_pred["target_hour"].tolist() + df_pred["target_hour"].tolist()[::-1],
            y=df_pred["confidence_upper_80"].tolist() + df_pred["confidence_lower_80"].tolist()[::-1],
            fill="toself",
            fillcolor="rgba(83,74,183,0.15)",
            line=dict(color="rgba(255,255,255,0)"),
            name="80% Confidence Interval",
        )
    )
    fig_pred.add_trace(go.Scatter(x=df_pred["target_hour"], y=df_pred["point_estimate"], mode="lines", name="Prediction (TFT)", line=dict(color="#534AB7", width=2.5, dash="dash")))
    add_now_marker(fig_pred, df_pred["target_hour"].min(), "NOW")
    for y, label, color in [(35, "Crisis", "#E24B4A"), (50, "Neutral", "#888"), (65, "Positive", "#1D9E75")]:
        fig_pred.add_hline(y=y, line_dash="dash", line_color=color, opacity=0.4, annotation_text=label, annotation_position="right")
    fig_pred.update_layout(
        title="72-Hour City Mood Forecast with Confidence Intervals",
        xaxis_title="Waktu",
        yaxis_title="Predicted Mood Score",
        yaxis=dict(range=[0, 100]),
        height=450,
        legend=dict(orientation="h", y=-0.2),
        margin=dict(l=20, r=80, t=50, b=20),
        hovermode="x unified",
    )
    st.plotly_chart(fig_pred, use_container_width=True)

    if pred_data.get("feature_importance"):
        fi = pred_data["feature_importance"]
        fi_df = pd.DataFrame(list(fi.items()), columns=["feature", "importance"]).sort_values("importance", ascending=True).tail(8)
        fig_fi = px.bar(fi_df, x="importance", y="feature", orientation="h", title="Top Features Driving This Prediction (SHAP)", color="importance", color_continuous_scale="teal")
        fig_fi.update_layout(height=350, margin=dict(l=20, r=20, t=50, b=20))
        st.plotly_chart(fig_fi, use_container_width=True)

st.divider()

st.subheader("💬 Topik yang Sedang Dibicarakan Warga Jakarta")
if topics_data:
    topic_cols = st.columns(min(len(topics_data), 5))
    for i, topic in enumerate(topics_data[:5]):
        with topic_cols[i]:
            sentiment = topic.get("sentiment_tendency", "neutral")
            emoji = "😤" if sentiment == "negative" else "😊" if sentiment == "positive" else "😐"
            st.metric(label=f"{emoji} {topic.get('topic_label','Topic')}", value=f"{topic.get('frequency_pct', 0):.1f}%")
            st.caption(topic.get("mood_impact", ""))

st.divider()
st.caption(
    "🏙️ Urban Emotional Intelligence Platform · Jakarta, Indonesia · "
    "Powered by IndoBERT + BERTopic + Temporal Fusion Transformer · "
    "Built with FastAPI + Streamlit + Apache Kafka + MLflow · "
    f"Last updated: {datetime.now().strftime('%H:%M WIB')}"
)

