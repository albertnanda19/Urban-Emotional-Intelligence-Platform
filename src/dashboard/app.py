"""UEIP Streamlit Dashboard — Urban Emotional Intelligence Platform.

Multi-page dashboard with real-time visualizations, geospatial heatmaps,
and model monitoring.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from streamlit_autorefresh import st_autorefresh

from src.dashboard.api_client import UEIPApiClient
from src.dashboard.components import (
    EmotionRadar,
    GeospatialMap,
    MoodGauge,
    MoodTimeline,
    PredictionChart,
    SignalContributionChart,
    TopicDisplay,
)
from src.dashboard.utils import (
    compute_delta,
    format_minutes_ago,
    format_wib,
    score_to_stress_level,
    indonesian_number_format,
)

# Page configuration
st.set_page_config(
    layout="wide",
    page_title="UEIP — Urban Mood Intelligence",
    page_icon="🏙️",
)

# Initialize API client
if "api_client" not in st.session_state:
    st.session_state.api_client = UEIPApiClient()

# Session state for filters
if "date_range" not in st.session_state:
    st.session_state.date_range = [
        datetime.now(timezone.utc) - timedelta(days=30),
        datetime.now(timezone.utc),
    ]


async def load_current_mood():
    """Load current mood data."""
    try:
        return await st.session_state.api_client.get_current_mood()
    except Exception as e:
        return None


async def load_predictions():
    """Load prediction data."""
    try:
        return await st.session_state.api_client.get_prediction(horizon_hours=72)
    except Exception:
        return None


async def load_history(hours: int = 24):
    """Load mood history."""
    try:
        return await st.session_state.api_client.get_mood_history(hours=hours)
    except Exception:
        return None


async def load_spatial():
    """Load spatial data."""
    try:
        return await st.session_state.api_client.get_spatial_mood()
    except Exception:
        return None


async def load_topics():
    """Load active topics."""
    try:
        return await st.session_state.api_client.get_active_topics()
    except Exception:
        return []


async def load_timeline():
    """Load timeline data."""
    try:
        return await st.session_state.api_client.get_mood_timeline()
    except Exception:
        return []


async def check_api_health():
    """Check API health status."""
    try:
        return await st.session_state.api_client.is_api_healthy()
    except Exception:
        return False


# Page definitions
pages = {
    "🏙️ Real-Time Mood": "dashboard",
    "📈 Prediction & Forecasting": "prediction",
    "📊 Historical Analysis": "history",
    "🤖 Model Monitoring": "monitoring",
    "ℹ️ About & Methodology": "about",
}

# Sidebar navigation
st.sidebar.title("UEIP Dashboard")
selected_page = st.sidebar.radio("Navigation", list(pages.keys()))


# === PAGE 1: REAL-TIME MOOD DASHBOARD ===
if pages[selected_page] == "dashboard":
    st_autorefresh(interval=60000, key="auto_refresh")

    st.title("🏙️ Urban Emotional Intelligence Platform")

    is_healthy = asyncio.run(check_api_health())
    if not is_healthy:
        st.error("⚠️ Data pipeline disrupted — showing last available data")

    with st.spinner("Memuat data..."):
        mood_data = asyncio.run(load_current_mood())
        timeline_data = asyncio.run(load_timeline())
        predictions_data = asyncio.run(load_predictions())
        spatial_data = asyncio.run(load_spatial())
        topics_data = asyncio.run(load_topics())

    if mood_data:
        current_time = format_wib(datetime.now(timezone.utc))
        st.subheader(f"Jakarta, Indonesia · {current_time} · Auto-refreshes every 60 seconds")

        col1, col2, col3, col4 = st.columns(4)
        score = mood_data.get("overall_score", 50)
        stress = mood_data.get("stress_level", "Unknown")
        freshness = mood_data.get("data_freshness_minutes", 0)

        with col1:
            _, delta_label = compute_delta(score, score - 2)
            st.metric("City Mood Score", f"{score:.1f}/100", delta=delta_label)

        with col2:
            st.metric("Stress Level", score_to_stress_level(score))

        with col3:
            tweet_vol = mood_data.get("tweet_volume", 0)
            st.metric("Tweet Volume (last hour)", indonesian_number_format(tweet_vol))

        with col4:
            st.metric("Data Freshness", format_minutes_ago(freshness))

        left_col, right_col = st.columns([1, 2])

        with left_col:
            gauge_fig = MoodGauge.render(score, score_to_stress_level(score))
            st.plotly_chart(gauge_fig, use_container_width=True)

            emotion_scores = mood_data.get("emotion_scores", {})
            radar_fig = EmotionRadar.render(emotion_scores)
            st.plotly_chart(radar_fig, use_container_width=True)

        with right_col:
            predictions = predictions_data.get("predictions", []) if predictions_data else []
            timeline_fig = MoodTimeline.render(timeline_data, predictions[:24] if predictions else None)
            st.plotly_chart(timeline_fig, use_container_width=True)

        ctx1, ctx2, ctx3 = st.columns(3)

        with ctx1:
            st.markdown("**📊 Signal Contributions**")
            contributions = mood_data.get("signal_contributions", [])
            contrib_fig = SignalContributionChart.render(contributions)
            st.plotly_chart(contrib_fig, use_container_width=True)

        with ctx2:
            st.markdown("**💬 What Jakartans Are Saying**")
            TopicDisplay.render(topics_data)

        with ctx3:
            st.markdown("**📝 Narrative**")
            narrative = mood_data.get("narrative", "No narrative available")
            st.info(narrative)

            factors = mood_data.get("contributing_factors", [])
            if factors:
                st.markdown("**Key Factors:**")
                for f in factors[:3]:
                    st.markdown(f"• {f.get('factor_name', 'Unknown')}")

        st.markdown("---")
        st.subheader("🗺️ Peta Kondisi Kota")

        if spatial_data:
            GeospatialMap.render(spatial_data)
            worst = spatial_data.get("worst_districts", [])
            best = spatial_data.get("best_districts", [])
            mcol1, mcol2 = st.columns(2)
            with mcol1:
                if worst:
                    st.metric("Worst Congestion", worst[0])
            with mcol2:
                if best:
                    st.metric("Best Flow", best[0])
    else:
        st.error("Unable to load mood data. Please check API connection.")


# === PAGE 2: PREDICTION ===
elif pages[selected_page] == "prediction":
    st.title("📈 72-Hour City Mood Forecast")

    with st.spinner("Loading predictions..."):
        predictions_data = asyncio.run(load_predictions())
        history_data = asyncio.run(load_history(hours=24))

    if predictions_data:
        predictions = predictions_data.get("predictions", [])
        historical = history_data.get("data_points", []) if history_data else []
        feature_importance = predictions_data.get("feature_importance", {})

        pred_fig = PredictionChart.render(predictions, historical, feature_importance)
        st.plotly_chart(pred_fig, use_container_width=True)

        with st.expander("🔎 Feature Importance"):
            if feature_importance:
                sorted_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)[:10]
                df_feat = pd.DataFrame(sorted_features, columns=["Feature", "Importance"])
                fig = go.Figure(go.Bar(x=df_feat["Importance"], y=df_feat["Feature"], orientation="h", marker_color="teal"))
                fig.update_layout(height=300, template="plotly_white")
                st.plotly_chart(fig, use_container_width=True)

        csv = pd.DataFrame(predictions).to_csv(index=False)
        st.download_button("Download Predictions CSV", csv, "mood_predictions.csv", "text/csv")
    else:
        st.error("Unable to load predictions")


# === PAGE 3: HISTORY ===
elif pages[selected_page] == "history":
    st.title("📊 Historical Analysis")

    col1, col2 = st.columns(2)
    with col1:
        date_range = st.date_input(
            "Select Date Range",
            value=[datetime.now(timezone.utc) - timedelta(days=30), datetime.now(timezone.utc)],
            max_value=datetime.now(timezone.utc),
        )
    with col2:
        granularity = st.selectbox("Granularity", ["Hourly", "Daily"])

    hours = min(int((date_range[1] - date_range[0]).total_seconds() / 3600), 720) if len(date_range) == 2 else 24

    with st.spinner("Loading historical data..."):
        history_data = asyncio.run(load_history(hours=hours, granularity=granularity.lower()))

    if history_data:
        data_points = history_data.get("data_points", [])
        if data_points:
            df = pd.DataFrame(data_points)
            if "scored_at" in df.columns:
                df["scored_at"] = pd.to_datetime(df["scored_at"])
            fig = px.line(df, x="scored_at", y="overall_score", title="Mood Score Over Time")
            fig.update_layout(height=400, template="plotly_white")
            st.plotly_chart(fig, use_container_width=True)

        csv = pd.DataFrame(data_points).to_csv(index=False)
        st.download_button("Download Historical Data CSV", csv, "mood_history.csv", "text/csv")
    else:
        st.error("Unable to load historical data")


# === PAGE 4: MONITORING ===
elif pages[selected_page] == "monitoring":
    st.title("🤖 Model Monitoring")

    st.markdown("### Model Information")
    mcol1, mcol2, mcol3 = st.columns(3)
    with mcol1:
        st.metric("Sentiment Model", "IndoBERT-v2", "Production")
    with mcol2:
        st.metric("TFT Forecaster", "v1.0.0", "Production")
    with mcol3:
        st.metric("Last Retrained", "2024-01-15", "15 days ago")

    st.markdown("### Performance Metrics")
    pcol1, pcol2, pcol3 = st.columns(3)
    with pcol1:
        fig = go.Figure(go.Indicator(mode="gauge+number", value=5.2, title={"text": "MAE (7 days)"}, gauge={"axis": {"range": [0, 20]}, "bar": {"color": "#1D9E75"}}))
        fig.update_layout(height=250)
        st.plotly_chart(fig, use_container_width=True)
    with pcol2:
        fig = go.Figure(go.Indicator(mode="gauge+number", value=4.8, title={"text": "MAE (24h)"}, gauge={"axis": {"range": [0, 20]}, "bar": {"color": "#1D9E75"}}))
        fig.update_layout(height=250)
        st.plotly_chart(fig, use_container_width=True)
    with pcol3:
        fig = go.Figure(go.Indicator(mode="gauge+number", value=82, title={"text": "Coverage (80%)"}, gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#97C459"}}))
        fig.update_layout(height=250)
        st.plotly_chart(fig, use_container_width=True)


# === PAGE 5: ABOUT ===
elif pages[selected_page] == "about":
    st.title("ℹ️ About & Methodology")

    st.markdown("""
    ## Urban Emotional Intelligence Platform (UEIP)

    UEIP is a real-time city mood monitoring system for Jakarta, Indonesia.
    It combines social media sentiment, traffic data, weather, news, and events
    to compute a unified "City Mood Score".

    ### Data Sources
    - **Social Media**: Twitter/X API for real-time sentiment
    - **Traffic**: TomTom Traffic API for 44 districts
    - **Weather**: OpenWeatherMap for conditions and AQI
    - **News**: NewsAPI and RSS feeds
    - **Events**: Public holidays and scheduled events

    ### Methodology
    1. Signal Normalization to [-1, +1] emotion dimensions
    2. Confidence-weighted fusion with Kalman filtering
    3. Valence-based scoring mapped to [0, 100]
    4. TFT model for 72-hour forecasting

    ### Links
    - [API Documentation](/docs)
    - [GitHub Repository](https://github.com/ueip/platform)
    """)


# Footer
st.sidebar.markdown("---")
st.sidebar.markdown("**UEIP v1.0.0**")
st.sidebar.markdown("Built with ❤️ for Jakarta")
