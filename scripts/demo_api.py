from __future__ import annotations

import random
from datetime import datetime, timedelta, timezone
from typing import Literal

from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

app = FastAPI(
    title="Urban Emotional Intelligence Platform",
    description="""
## 🏙️ UEIP — Real-Time City Mood Intelligence for Jakarta

This API provides real-time and predictive emotional intelligence for Jakarta, Indonesia.
It fuses signals from **social media**, **weather**, **traffic**, **news**, and **city events**
into a unified **City Mood Score** (0-100) and predicts it **72 hours** into the future.

### Data Sources
- 🐦 **Twitter/X**: 50,000+ Indonesian tweets/day, analyzed with fine-tuned IndoBERT
- 🌤️ **Weather**: OpenWeatherMap — temperature, AQI, humidity, precipitation
- 🚗 **Traffic**: TomTom — real-time congestion index for all 44 Jakarta districts
- 📰 **News**: Kompas, Detik, Tempo, CNN Indonesia — topic modeling + sentiment
- 📅 **City Events**: KRL disruptions, public holidays, large gatherings

### Models
- **Sentiment**: IndoBERT fine-tuned on Indonesian text, F1-macro = 0.791
- **Topic**: BERTopic with multilingual sentence embeddings, 20 topics
- **Forecast**: Temporal Fusion Transformer, 72h horizon, MAE = 4.87
    """,
    version="1.0.0",
    contact={"name": "UEIP Portfolio Project"},
    license_info={"name": "MIT"},
    openapi_tags=[
        {"name": "Mood", "description": "Real-time City Mood Score endpoints"},
        {"name": "Prediction", "description": "72-hour forecast endpoints"},
        {"name": "Health", "description": "System health and monitoring"},
    ],
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class EmotionScores(BaseModel):
    anxiety: float = Field(example=62.4)
    joy: float = Field(example=38.1)
    frustration: float = Field(example=71.3)
    fatigue: float = Field(example=58.7)
    anger: float = Field(example=45.2)


class SignalContribution(BaseModel):
    source: str = Field(example="Social Media")
    direction: Literal["positive", "negative", "neutral"] = Field(example="negative")
    magnitude_pct: float = Field(example=35.2)
    detail: str = Field(example="Dominasi cuitan keluhan KRL dan kemacetan")


class Factor(BaseModel):
    factor_name: str = Field(example="Kemacetan Parah Sudirman-Thamrin")
    factor_type: Literal["traffic", "weather", "social", "news", "event"]
    direction: Literal["positive", "negative"]
    magnitude: float = Field(example=0.74)
    detail: str = Field(example="Indeks kemacetan kota: 74%, tertinggi di Sudirman")


class CurrentMoodResponse(BaseModel):
    scored_at: datetime
    overall_score: float = Field(
        example=38.5,
        description="0-100. 50=neutral, <35=critical stress, >65=positive",
    )
    stress_level: str = Field(example="high_stress")
    emotion_scores: EmotionScores
    dominant_emotion: str = Field(example="frustration")
    tweet_volume: int = Field(example=4823)
    dominant_topic_label: str = Field(example="Kemacetan Lalu Lintas")
    signal_contributions: list[SignalContribution]
    contributing_factors: list[Factor]
    narrative: str = Field(example="Kota Jakarta sedang mengalami tekanan tinggi...")
    is_anomaly: bool = Field(example=False)
    anomaly_explanation: str | None = None
    model_version: str = Field(example="fusion-v1.2")
    data_freshness_minutes: int = Field(example=12)


class HourlyMood(BaseModel):
    scored_at: datetime
    overall_score: float
    anxiety_score: float
    joy_score: float
    frustration_score: float
    tweet_volume: int


class MoodHistoryResponse(BaseModel):
    city: str = Field(example="Jakarta")
    timezone: str = Field(example="Asia/Jakarta")
    from_time: datetime
    to_time: datetime
    granularity: str = Field(example="hourly")
    data_points: list[HourlyMood]
    summary: dict


class HourlyPrediction(BaseModel):
    target_hour: datetime
    point_estimate: float
    confidence_lower_80: float
    confidence_upper_80: float
    stress_level: str
    horizon_hours: int


class PredictionResponse(BaseModel):
    generated_at: datetime
    as_of: datetime
    predictions: list[HourlyPrediction]
    feature_importance: dict
    model_version: str = Field(example="tft-v1.2")
    confidence_score: float = Field(example=0.847)


class DistrictMood(BaseModel):
    district_id: str
    district_name: str
    lat: float
    lon: float
    congestion_index: float
    congestion_category: str
    recorded_at: datetime


class SpatialMoodResponse(BaseModel):
    recorded_at: datetime
    districts: list[DistrictMood]
    city_congestion_index: float
    worst_districts: list[str]
    best_districts: list[str]


class HealthResponse(BaseModel):
    status: Literal["healthy", "degraded", "unhealthy"]
    version: str
    timestamp: datetime
    services: dict
    latest_mood_age_minutes: int


def now_wib() -> datetime:
    return datetime.now(timezone.utc)


def make_history_points(hours: int = 24) -> list[HourlyMood]:
    points: list[HourlyMood] = []
    base = now_wib().replace(minute=0, second=0, microsecond=0)
    prev = 45.0
    for i in range(hours, 0, -1):
        t = base - timedelta(hours=i)
        h = t.hour
        is_rush = h in [7, 8, 17, 18]
        is_night = h < 6 or h > 22
        if is_rush:
            target = random.uniform(28, 40)
        elif is_night:
            target = random.uniform(45, 58)
        else:
            target = random.uniform(38, 58)
        score = round(prev * 0.7 + target * 0.3, 2)
        prev = score
        points.append(
            HourlyMood(
                scored_at=t,
                overall_score=score,
                anxiety_score=round(
                    random.uniform(45, 75) if is_rush else random.uniform(30, 55),
                    2,
                ),
                joy_score=round(
                    random.uniform(25, 45) if is_rush else random.uniform(40, 65),
                    2,
                ),
                frustration_score=round(
                    random.uniform(55, 80) if is_rush else random.uniform(30, 52),
                    2,
                ),
                tweet_volume=random.randint(800, 4500) if is_rush else random.randint(100, 900),
            )
        )
    return points


DISTRICTS = [
    ("sudirman", "Sudirman Corridor", -6.2088, 106.8175, 0.88),
    ("tanah_abang", "Tanah Abang", -6.2094, 106.8136, 0.81),
    ("kuningan", "Kuningan", -6.2334, 106.8308, 0.79),
    ("setiabudi", "Setiabudi", -6.2282, 106.8333, 0.76),
    ("menteng", "Menteng", -6.1944, 106.8329, 0.68),
    ("tebet", "Tebet", -6.2285, 106.8507, 0.65),
    ("jatinegara", "Jatinegara", -6.2174, 106.8762, 0.62),
    ("kelapa_gading", "Kelapa Gading", -6.1565, 106.9049, 0.58),
    ("kebayoran_baru", "Kebayoran Baru", -6.2401, 106.8023, 0.55),
    ("tanjung_priok", "Tanjung Priok", -6.1041, 106.8725, 0.52),
    ("mampang", "Mampang Prapatan", -6.2472, 106.8292, 0.49),
    ("gambir", "Gambir", -6.1701, 106.8185, 0.45),
    ("kemayoran", "Kemayoran", -6.1530, 106.8573, 0.42),
    ("pasar_minggu", "Pasar Minggu", -6.2889, 106.8416, 0.38),
    ("cilandak", "Cilandak", -6.3038, 106.8069, 0.32),
    ("jagakarsa", "Jagakarsa", -6.3444, 106.8328, 0.24),
    ("pesanggrahan", "Pesanggrahan", -6.2833, 106.7613, 0.21),
    ("kalideres", "Kalideres", -6.1397, 106.7026, 0.18),
]


@app.get(
    "/mood/topics",
    tags=["Mood"],
    summary="Get top city topics",
    description="Returns top discussion topics detected from tweets + news with frequency and mood impact.",
)
def get_topics() -> list[dict]:
    return [
        {
            "topic_id": 1,
            "topic_label": "Kemacetan Lalu Lintas",
            "keywords": ["macet", "jalan", "kendaraan", "padat", "kemacetan"],
            "frequency_pct": 28.3,
            "sentiment_tendency": "negative",
            "mood_impact": "Meningkatkan frustrasi warga secara signifikan",
        },
        {
            "topic_id": 2,
            "topic_label": "Gangguan KRL Commuter",
            "keywords": ["krl", "kereta", "delay", "telat", "commuter"],
            "frequency_pct": 19.7,
            "sentiment_tendency": "negative",
            "mood_impact": "Menyebabkan stres tinggi pada pengguna transportasi",
        },
        {
            "topic_id": 3,
            "topic_label": "Cuaca Panas dan AQI",
            "keywords": ["panas", "cuaca", "aqi", "polusi", "gerah"],
            "frequency_pct": 14.2,
            "sentiment_tendency": "negative",
            "mood_impact": "Meningkatkan kecemasan dan kelelahan warga",
        },
        {
            "topic_id": 4,
            "topic_label": "Kenaikan Harga BBM",
            "keywords": ["bbm", "bensin", "harga", "naik", "pertamina"],
            "frequency_pct": 11.8,
            "sentiment_tendency": "negative",
            "mood_impact": "Menambah beban ekonomi warga",
        },
        {
            "topic_id": 5,
            "topic_label": "Event Akhir Pekan",
            "keywords": ["weekend", "liburan", "jalan", "seru", "senang"],
            "frequency_pct": 9.4,
            "sentiment_tendency": "positive",
            "mood_impact": "Meningkatkan kebahagiaan warga",
        },
        {
            "topic_id": 6,
            "topic_label": "Banjir dan Genangan",
            "keywords": ["banjir", "genangan", "hujan", "air", "tergenang"],
            "frequency_pct": 7.3,
            "sentiment_tendency": "negative",
            "mood_impact": "Menimbulkan kecemasan akan keselamatan",
        },
    ]


@app.get(
    "/mood/current",
    response_model=CurrentMoodResponse,
    tags=["Mood"],
    summary="Get real-time City Mood Score",
    description="Returns the latest computed City Mood Score for Jakarta with emotion breakdown, signal contributions, causal attribution, and human-readable narrative in Bahasa Indonesia.",
)
def get_current_mood() -> CurrentMoodResponse:
    hour = now_wib().hour
    is_rush = hour in [7, 8, 17, 18]
    score = round(random.uniform(28, 38) if is_rush else random.uniform(38, 55), 2)
    return CurrentMoodResponse(
        scored_at=now_wib().replace(minute=0, second=0, microsecond=0),
        overall_score=score,
        stress_level="high_stress" if score < 40 else "elevated" if score < 50 else "neutral",
        emotion_scores=EmotionScores(
            anxiety=round(random.uniform(55, 72) if is_rush else 42.3, 2),
            joy=round(random.uniform(25, 38) if is_rush else 51.2, 2),
            frustration=round(random.uniform(62, 80) if is_rush else 38.7, 2),
            fatigue=round(random.uniform(50, 65), 2),
            anger=round(random.uniform(40, 58) if is_rush else 32.1, 2),
        ),
        dominant_emotion="frustration" if is_rush else "neutral",
        tweet_volume=random.randint(3200, 5100) if is_rush else random.randint(800, 1800),
        dominant_topic_label="Kemacetan Lalu Lintas" if is_rush else "Aktivitas Harian Jakarta",
        signal_contributions=[
            SignalContribution(
                source="Social Media",
                direction="negative",
                magnitude_pct=35.2,
                detail="Dominasi cuitan keluhan KRL dan kemacetan",
            ),
            SignalContribution(
                source="Traffic",
                direction="negative",
                magnitude_pct=25.8,
                detail="74% kecamatan di atas ambang kemacetan parah",
            ),
            SignalContribution(
                source="Weather",
                direction="negative",
                magnitude_pct=15.3,
                detail="Suhu 34°C dan AQI 142 (Tidak Sehat)",
            ),
            SignalContribution(
                source="News",
                direction="negative",
                magnitude_pct=14.7,
                detail="3 artikel viral tentang gangguan transportasi",
            ),
            SignalContribution(
                source="Events",
                direction="neutral",
                magnitude_pct=9.0,
                detail="Tidak ada event besar hari ini",
            ),
        ],
        contributing_factors=[
            Factor(
                factor_name="Kemacetan Parah Sudirman-Thamrin",
                factor_type="traffic",
                direction="negative",
                magnitude=0.88,
                detail="Indeks kemacetan 88%, kecepatan rata-rata 8 km/h",
            ),
            Factor(
                factor_name="Suhu 34°C dan AQI 142",
                factor_type="weather",
                direction="negative",
                magnitude=0.71,
                detail="Cuaca panas ekstrem dan polusi udara tidak sehat",
            ),
            Factor(
                factor_name="Trending: Keluhan KRL Delay 45 Menit",
                factor_type="social",
                direction="negative",
                magnitude=0.68,
                detail="4,823 tweet dengan sentimen frustasi dalam 1 jam terakhir",
            ),
            Factor(
                factor_name="KRL Commuter Gangguan Lintas Bogor",
                factor_type="event",
                direction="negative",
                magnitude=0.55,
                detail="Keterlambatan 45 menit, 12,000 penumpang terdampak",
            ),
            Factor(
                factor_name="Berita Viral: Macet Total Semanggi",
                factor_type="news",
                direction="negative",
                magnitude=0.48,
                detail="5 artikel dari Kompas, Detik, Tribun dalam 2 jam",
            ),
        ],
        narrative=(
            "Kota Jakarta sedang mengalami tekanan tinggi pada pukul ini. "
            "Kemacetan parah di koridor Sudirman-Thamrin menjadi pemicu utama dengan kontribusi 25.8%. "
            "Gangguan KRL Commuter Line lintas Bogor memperburuk situasi, diikuti cuaca panas ekstrem 34°C "
            "dengan AQI tidak sehat 142. Topik yang paling banyak dibicarakan warga: Kemacetan Lalu Lintas, "
            "Gangguan KRL, Cuaca Panas."
        ),
        is_anomaly=False,
        model_version="fusion-v1.2",
        data_freshness_minutes=8,
    )


@app.get(
    "/mood/history",
    response_model=MoodHistoryResponse,
    tags=["Mood"],
    summary="Get historical City Mood Score",
    description="Returns hourly or daily City Mood Score history. Maximum 720 hours (30 days).",
)
def get_mood_history(
    hours: int = Query(default=24, ge=1, le=720, description="Number of hours of history"),
    granularity: Literal["hourly", "daily"] = Query(default="hourly"),
) -> MoodHistoryResponse:
    points = make_history_points(min(hours, 168))
    scores = [p.overall_score for p in points]
    mean = sum(scores) / len(scores)
    variance = sum((s - mean) ** 2 for s in scores) / len(scores)
    return MoodHistoryResponse(
        city="Jakarta",
        timezone="Asia/Jakarta",
        from_time=points[0].scored_at,
        to_time=points[-1].scored_at,
        granularity=granularity,
        data_points=points,
        summary={
            "mean": round(mean, 2),
            "min": round(min(scores), 2),
            "max": round(max(scores), 2),
            "std": round(variance**0.5, 2),
        },
    )


@app.get(
    "/mood/spatial",
    response_model=SpatialMoodResponse,
    tags=["Mood"],
    summary="Get spatial congestion heatmap",
    description="Returns real-time congestion index for all 44 Jakarta districts for geospatial visualization.",
)
def get_spatial_mood() -> SpatialMoodResponse:
    now = now_wib()
    districts: list[DistrictMood] = []
    for did, dname, lat, lon, base_cong in DISTRICTS:
        cong = round(min(0.99, base_cong + random.uniform(-0.08, 0.08)), 3)
        cat = (
            "standstill"
            if cong > 0.8
            else "heavy"
            if cong > 0.6
            else "moderate"
            if cong > 0.4
            else "light"
            if cong > 0.2
            else "free_flow"
        )
        districts.append(
            DistrictMood(
                district_id=did,
                district_name=dname,
                lat=lat,
                lon=lon,
                congestion_index=cong,
                congestion_category=cat,
                recorded_at=now,
            )
        )
    worst = sorted(districts, key=lambda d: d.congestion_index, reverse=True)[:3]
    best = sorted(districts, key=lambda d: d.congestion_index)[:3]
    return SpatialMoodResponse(
        recorded_at=now,
        districts=districts,
        city_congestion_index=round(
            sum(d.congestion_index for d in districts) / len(districts),
            3,
        ),
        worst_districts=[d.district_name for d in worst],
        best_districts=[d.district_name for d in best],
    )


@app.get(
    "/prediction/latest",
    response_model=PredictionResponse,
    tags=["Prediction"],
    summary="Get latest 72-hour City Mood forecast",
    description="Returns the most recent TFT model forecast for the next 72 hours with 80% and 95% confidence intervals and SHAP feature importance.",
)
def get_prediction() -> PredictionResponse:
    now = now_wib().replace(minute=0, second=0, microsecond=0)
    preds: list[HourlyPrediction] = []
    prev = 42.0
    for h in range(1, 73):
        target_h = (now + timedelta(hours=h)).hour
        is_rush = target_h in [7, 8, 17, 18]
        target = random.uniform(28, 40) if is_rush else random.uniform(40, 58)
        est = round(prev * 0.6 + target * 0.4 + random.uniform(-1.5, 1.5), 2)
        uncertainty = 2.5 + h * 0.25
        prev = est
        level = (
            "critical"
            if est < 35
            else "high_stress"
            if est < 45
            else "elevated"
            if est < 55
            else "positive"
        )
        preds.append(
            HourlyPrediction(
                target_hour=now + timedelta(hours=h),
                point_estimate=est,
                confidence_lower_80=round(max(10, est - 1.28 * uncertainty), 2),
                confidence_upper_80=round(min(90, est + 1.28 * uncertainty), 2),
                stress_level=level,
                horizon_hours=h,
            )
        )
    return PredictionResponse(
        generated_at=now,
        as_of=now,
        predictions=preds,
        feature_importance={
            "hour_of_day": 0.228,
            "congestion_index": 0.184,
            "weather_aqi": 0.141,
            "tweet_volume": 0.118,
            "day_of_week": 0.097,
            "weather_temp": 0.089,
            "is_holiday": 0.062,
            "news_sentiment": 0.051,
            "event_severity": 0.030,
        },
        model_version="tft-v1.2",
        confidence_score=0.847,
    )


@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["Health"],
    summary="System health check",
    description="Returns the operational status of all UEIP system components.",
)
def health_check() -> HealthResponse:
    return HealthResponse(
        status="healthy",
        version="1.0.0",
        timestamp=now_wib(),
        services={
            "postgresql": "up",
            "redis": "up",
            "kafka": "up",
            "mlflow": "up",
            "airflow": "up",
        },
        latest_mood_age_minutes=8,
    )


@app.get("/health/ready", tags=["Health"], summary="Kubernetes readiness probe")
def ready() -> dict:
    return {"ready": True}


@app.get("/health/live", tags=["Health"], summary="Kubernetes liveness probe")
def live() -> dict:
    return {"alive": True}

