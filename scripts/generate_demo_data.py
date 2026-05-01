#!/usr/bin/env python3
"""
UEIP Demo Data Generator
Generates 90 days of realistic synthetic data for Jakarta's City Mood Platform.
"""

import os
import sys
import json
import random
import hashlib
import uuid
from datetime import datetime, timedelta, timezone, date
from decimal import Decimal
import numpy as np
import pandas as pd
import psycopg2
from psycopg2.extras import execute_values
from loguru import logger

from dotenv import load_dotenv
load_dotenv()

# Configuration
DAYS_OF_DATA = 90
END_DATE = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
START_DATE = END_DATE - timedelta(days=DAYS_OF_DATA)
RANDOM_SEED = 42

np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)

JAKARTA_DISTRICTS = [
    ("menteng", "Menteng", -6.1944, 106.8329, 2.0),
    ("gambir", "Gambir", -6.1701, 106.8185, 1.5),
    ("sawah_besar", "Sawah Besar", -6.1489, 106.8351, 1.3),
    ("kemayoran", "Kemayoran", -6.1530, 106.8573, 1.4),
    ("senen", "Senen", -6.1774, 106.8451, 1.5),
    ("cempaka_putih", "Cempaka Putih", -6.1756, 106.8673, 1.3),
    ("johar_baru", "Johar Baru", -6.1892, 106.8603, 1.2),
    ("tanah_abang", "Tanah Abang", -6.2094, 106.8136, 2.5),
    ("penjaringan", "Penjaringan", -6.1175, 106.7922, 1.8),
    ("pademangan", "Pademangan", -6.1296, 106.8395, 1.4),
    ("tanjung_priok", "Tanjung Priok", -6.1041, 106.8725, 1.6),
    ("koja", "Koja", -6.1255, 106.9005, 1.3),
    ("kelapa_gading", "Kelapa Gading", -6.1565, 106.9049, 2.0),
    ("cilincing", "Cilincing", -6.0916, 106.9209, 1.2),
    ("grogol_petamburan", "Grogol Petamburan", -6.1676, 106.7895, 1.5),
    ("tambora", "Tambora", -6.1500, 106.7989, 1.3),
    ("taman_sari", "Taman Sari", -6.1456, 106.8139, 1.4),
    ("kembangan", "Kembangan", -6.1948, 106.7376, 1.2),
    ("kebon_jeruk", "Kebon Jeruk", -6.2003, 106.7652, 1.5),
    ("kalideres", "Kalideres", -6.1397, 106.7026, 1.3),
    ("cengkareng", "Cengkareng", -6.1493, 106.7358, 1.4),
    ("palmerah", "Palmerah", -6.2012, 106.7961, 1.6),
    ("tebet", "Tebet", -6.2285, 106.8507, 1.8),
    ("setiabudi", "Setiabudi", -6.2282, 106.8333, 2.5),
    ("mampang_prapatan", "Mampang Prapatan", -6.2472, 106.8292, 1.7),
    ("pasar_minggu", "Pasar Minggu", -6.2889, 106.8416, 1.5),
    ("kebayoran_lama", "Kebayoran Lama", -6.2530, 106.7849, 1.6),
    ("kebayoran_baru", "Kebayoran Baru", -6.2401, 106.8023, 2.2),
    ("pesanggrahan", "Pesanggrahan", -6.2833, 106.7613, 1.3),
    ("cilandak", "Cilandak", -6.3038, 106.8069, 1.8),
    ("jagakarsa", "Jagakarsa", -6.3444, 106.8328, 1.4),
    ("matraman", "Matraman", -6.2128, 106.8650, 1.5),
    ("jatinegara", "Jatinegara", -6.2174, 106.8762, 1.7),
    ("kramat_jati", "Kramat Jati", -6.2722, 106.8780, 1.4),
    ("pasar_rebo", "Pasar Rebo", -6.3165, 106.8787, 1.3),
    ("cipayung", "Cipayung", -6.3253, 106.9001, 1.2),
    ("ciracas", "Ciracas", -6.3142, 106.8952, 1.2),
    ("duren_sawit", "Duren Sawit", -6.2254, 106.9068, 1.4),
    ("makassar", "Makassar", -6.2516, 106.8942, 1.3),
    ("pulogadung", "Pulogadung", -6.1865, 106.9037, 1.5),
    ("cakung", "Cakung", -6.1780, 106.9398, 1.4),
    ("sudirman", "Sudirman Corridor", -6.2088, 106.8175, 3.0),
    ("kuningan", "Kuningan", -6.2334, 106.8308, 2.8),
]

INDONESIAN_TWEET_TEMPLATES = {
    "frustration_traffic": [
        "Macet parah banget di {} dari tadi ga gerak sama sekali 😤",
        "Udah 1 jam di {} masih ga kemana-mana, ini macetnya gila banget",
        "Jakarta {} lagi macet total, mau ke kantor aja susah banget",
    ],
    "frustration_krl": [
        "KRL delay lagi hari ini, udah telat masuk kantor gara-gara ini 😤",
        "Penumpang KRL hari ini overload banget, berdesak-desakan di dalam",
    ],
    "anxiety_weather": [
        "Cuaca Jakarta hari ini panas banget, sampe {} derajat rasanya 😓",
        "Gerimis deras banget di Jakarta, takut banjir lagi seperti kemarin",
    ],
    "joy_positive": [
        "Jakarta hari ini langitnya cantik banget, cuaca enak untuk jalan-jalan 😊",
        "Weekend di Jakarta menyenangkan, jalanan sepi dan udaranya segar",
    ],
    "neutral_daily": [
        "Hari ini di Jakarta biasa aja, rutinitas normal seperti biasanya",
        "Commute ke kantor hari ini lumayan lancar, berangkat lebih pagi",
    ],
    "anger_infrastructure": [
        "Bosen banget infrastruktur Jakarta yang ga pernah benah-benah 😠",
        "Listrik mati lagi di {}, PLN tolong dong benerin yang bener",
    ],
    "fatigue_burnout": [
        "Capek banget kerja di Jakarta, work life balance ga ada sama sekali",
        "Burnout parah, kerja terus dari pagi sampai malam tiap hari",
    ],
}

JAKARTA_LOCATIONS = [
    "Sudirman", "Thamrin", "Kuningan", "Gatot Subroto", "Semanggi",
    "Kebayoran", "Kemang", "Blok M", "Senayan", "Tanah Abang",
]

NEWS_TEMPLATES = [
    {"title": "Kemacetan Parah di {} Akibat Proyek Pembangunan", "category": "transportation", "emotion": "frustration", "source": "kompas"},
    {"title": "BMKG Keluarkan Peringatan Cuaca Ekstrem untuk Jakarta", "category": "weather", "emotion": "anxiety", "source": "detik"},
    {"title": "KRL Commuter Line Alami Gangguan Operasional", "category": "transportation", "emotion": "anger", "source": "tribun"},
    {"title": "Festival Kuliner Jakarta 2024 Dibuka", "category": "social", "emotion": "joy", "source": "kompas"},
]

INDONESIAN_PUBLIC_HOLIDAYS_2024 = [
    (date(2024, 1, 1), "Tahun Baru 2024"),
    (date(2024, 2, 10), "Tahun Baru Imlek"),
    (date(2024, 4, 10), "Idul Fitri 1445 H (Hari 1)"),
    (date(2024, 4, 11), "Idul Fitri 1445 H (Hari 2)"),
    (date(2024, 5, 1), "Hari Buruh Internasional"),
    (date(2024, 6, 1), "Hari Lahir Pancasila"),
    (date(2024, 8, 17), "Hari Kemerdekaan RI"),
    (date(2024, 12, 25), "Hari Raya Natal"),
]

def get_db_connection():
    """Get PostgreSQL connection with retry logic."""
    max_retries = 5
    for attempt in range(max_retries):
        try:
            conn = psycopg2.connect(
                host=os.getenv('POSTGRES_HOST', 'localhost'),
                port=int(os.getenv('POSTGRES_PORT', '5432')),
                database=os.getenv('POSTGRES_DB', 'ueip_db'),
                user=os.getenv('POSTGRES_USER', 'ueip_user'),
                password=os.getenv('POSTGRES_PASSWORD', 'UeipDevPass2024!')
            )
            logger.info("Database connection established ✓")
            return conn
        except Exception as e:
            logger.warning(f"DB connection attempt {attempt+1} failed: {e}")
            if attempt == max_retries - 1:
                raise
            import time; time.sleep(3)

def generate_mood_pattern(hour: int, day_of_week: int, is_holiday: bool,
                          base_mood: float, weather_factor: float,
                          traffic_factor: float) -> dict:
    """Generate realistic mood scores based on Jakarta patterns."""
    hour_patterns = {
        0: {"joy": 45, "anxiety": 35, "frustration": 30, "fatigue": 60, "anger": 25},
        6: {"joy": 48, "anxiety": 45, "frustration": 38, "fatigue": 45, "anger": 28},
        7: {"joy": 42, "anxiety": 62, "frustration": 68, "fatigue": 48, "anger": 42},
        8: {"joy": 38, "anxiety": 68, "frustration": 74, "fatigue": 52, "anger": 48},
        9: {"joy": 44, "anxiety": 55, "frustration": 58, "fatigue": 45, "anger": 38},
        17: {"joy": 40, "anxiety": 60, "frustration": 70, "fatigue": 65, "anger": 50},
        18: {"joy": 38, "anxiety": 58, "frustration": 72, "fatigue": 68, "anger": 52},
    }
    # Use closest hour
    closest_hour = min(hour_patterns.keys(), key=lambda x: abs(x - hour))
    base = hour_patterns.get(closest_hour, hour_patterns[0]).copy()
    
    # Day of week adjustments
    day_adjustment = {
        0: {"joy": -5, "anxiety": 8, "frustration": 5, "fatigue": 2, "anger": 3},
        4: {"joy": 8, "anxiety": -5, "frustration": -5, "fatigue": 5, "anger": -5},
        5: {"joy": 15, "anxiety": -15, "frustration": -18, "fatigue": -5, "anger": -12},
        6: {"joy": 12, "anxiety": -10, "frustration": -12, "fatigue": -3, "anger": -10},
    }
    adj = day_adjustment.get(day_of_week, {})
    for emotion in base:
        base[emotion] += adj.get(emotion, 0)
    
    # Holiday effect
    if is_holiday:
        base["joy"] += 20
        base["anxiety"] -= 25
        base["frustration"] -= 25
        base["anger"] -= 20
        base["fatigue"] -= 10
    
    # Weather effect
    base["anxiety"] += weather_factor * 15
    base["frustration"] += weather_factor * 10
    base["joy"] -= weather_factor * 8
    
    # Traffic effect
    traffic_amplifier = 1.5 if hour in [7, 8, 17, 18] else 1.0
    base["frustration"] += traffic_factor * 20 * traffic_amplifier
    base["anger"] += traffic_factor * 12 * traffic_amplifier
    base["anxiety"] += traffic_factor * 8
    
    # Add noise and clamp
    noise = lambda: np.random.normal(0, 3)
    for emotion in base:
        base[emotion] = max(5, min(95, base[emotion] + (base_mood - 50) * 0.3 + noise()))
    
    # Compute overall score
    valence = (base["joy"] - (base["anxiety"] + base["frustration"] + base["fatigue"] + base["anger"]) / 4) / 2
    overall = max(10, min(90, (valence + 50) + np.random.normal(0, 2)))
    
    return {
        "overall_score": float(round(overall, 2)),
        "anxiety_score": float(round(base["anxiety"], 2)),
        "joy_score": float(round(base["joy"], 2)),
        "frustration_score": float(round(base["frustration"], 2)),
        "fatigue_score": float(round(base["fatigue"], 2)),
        "anger_score": float(round(base["anger"], 2)),
    }

def generate_weather_data(conn):
    """Generate 90 days of realistic Jakarta weather readings."""
    logger.info("Generating weather data...")
    cur = conn.cursor()
    weather_records = []
    current_time = START_DATE
    
    while current_time <= END_DATE:
        hour = current_time.hour
        month = current_time.month
        
        # Temperature: 26-34°C
        base_temp = 28 + 3 * np.sin(np.pi * (hour - 5) / 12) if 5 <= hour <= 17 else 26
        if month in [11, 12, 1, 2, 3]:
            base_temp -= 1.5
        
        temp = round(base_temp + np.random.normal(0, 1.5), 1)
        feels_like = round(temp + 2 + np.random.normal(0, 1), 1)
        base_humidity = 80 if month in [11, 12, 1, 2, 3] else 75
        humidity = round(min(98, max(60, base_humidity + np.random.normal(0, 8))), 1)
        
        base_aqi = 120 if month in [6, 7, 8, 9, 10] else 85
        if hour in [7, 8, 17, 18, 19]:
            base_aqi += 20
        aqi = int(max(30, min(250, base_aqi + np.random.normal(0, 25))))
        
        if aqi < 50: aqi_cat = "Good"
        elif aqi < 100: aqi_cat = "Moderate"
        elif aqi < 150: aqi_cat = "Unhealthy_Sensitive"
        elif aqi < 200: aqi_cat = "Unhealthy"
        else: aqi_cat = "Very_Unhealthy"
        
        precip = 0.0
        if month in [11, 12, 1, 2, 3] and hour in [13, 14, 15, 16]:
            if random.random() < 0.4:
                precip = round(random.uniform(5, 40), 1)
        elif random.random() < 0.05:
            precip = round(random.uniform(0.5, 10), 1)
        
        wind_speed = round(max(0.5, np.random.normal(2.5, 1.2)), 1)
        uv_index = round(max(0, min(12, 8 * np.sin(np.pi * max(0, hour - 6) / 12) + np.random.normal(0, 0.5))), 1) if 6 <= hour <= 18 else 0
        pressure = round(np.random.normal(1010, 3), 1)
        visibility = int(max(1000, min(10000, np.random.normal(7000, 2000))))
        
        weather_records.append((
            str(uuid.uuid4()), current_time, float(temp), float(feels_like), float(humidity), float(wind_speed),
            int(np.random.uniform(0, 360)), float(pressure), int(visibility), int(aqi), aqi_cat, float(uv_index),
            int(np.random.choice([800, 801, 802, 500, 501])), "Partly cloudy" if aqi < 150 else "Hazy", float(precip),
            json.dumps({"raw": "synthetic"})
        ))
        
        current_time += timedelta(hours=1)
    
    execute_values(cur, """
        INSERT INTO weather_readings
        (id, recorded_at, temp_celsius, feels_like_celsius, humidity_pct,
         wind_speed_ms, wind_direction_deg, pressure_hpa, visibility_m, aqi, aqi_category,
         uv_index, condition_code, condition_description, precipitation_mm, raw_json)
        VALUES %s ON CONFLICT DO NOTHING
    """, weather_records)
    conn.commit()
    logger.success(f"Generated {len(weather_records)} weather records")
    return weather_records

def generate_traffic_data(conn):
    """Generate 90 days of realistic per-district traffic data."""
    logger.info("Generating traffic data...")
    cur = conn.cursor()
    all_records = []
    current_time = START_DATE
    
    while current_time <= END_DATE:
        hour = current_time.hour
        day = current_time.weekday()
        is_weekend = day >= 5
        
        for dist_id, dist_name, lat, lon, weight in JAKARTA_DISTRICTS:
            if is_weekend:
                base_congestion = 0.15 + 0.1 * np.sin(np.pi * max(0, hour - 10) / 8) if 10 <= hour <= 22 else 0.10
            else:
                if hour in [7, 8]:
                    base_congestion = 0.65 + 0.15 * weight / 3.0
                elif hour == 9:
                    base_congestion = 0.55
                elif hour in [17, 18]:
                    base_congestion = 0.70 + 0.15 * weight / 3.0
                elif hour == 19:
                    base_congestion = 0.55
                elif 10 <= hour <= 16:
                    base_congestion = 0.35 + 0.10 * weight / 3.0
                elif hour < 6 or hour > 21:
                    base_congestion = 0.08
                else:
                    base_congestion = 0.25
            
            congestion = float(np.clip(base_congestion + np.random.normal(0, 0.08), 0.02, 0.98))
            free_flow_speed = 60.0
            avg_speed = free_flow_speed * (1 - congestion * 0.85)
            jam_factor = congestion * 10
            
            all_records.append((
                str(uuid.uuid4()), current_time, dist_id, dist_name,
                round(congestion, 4), round(avg_speed, 2), round(free_flow_speed, 2),
                round(jam_factor, 2), random.randint(0, 3) if congestion > 0.6 else 0,
                lat, lon, json.dumps({"synthetic": True})
            ))
        
        if len(all_records) >= 44 * 4:
            execute_values(cur, """
                INSERT INTO traffic_readings
                (id, recorded_at, district_id, district_name, congestion_index, avg_speed_kmh,
                 free_flow_speed_kmh, jam_factor, incident_count, lat, lon, raw_json)
                VALUES %s ON CONFLICT DO NOTHING
            """, all_records)
            conn.commit()
            all_records = []
        
        current_time += timedelta(minutes=15)
    
    if all_records:
        execute_values(cur, """
            INSERT INTO traffic_readings (id, recorded_at, district_id, district_name, congestion_index,
             avg_speed_kmh, free_flow_speed_kmh, jam_factor, incident_count, lat, lon, raw_json)
            VALUES %s ON CONFLICT DO NOTHING
        """, all_records)
        conn.commit()
    
    logger.success("Generated traffic data for all districts")

def generate_tweets_and_sentiment(conn):
    """Generate realistic tweets with pre-computed sentiment."""
    logger.info("Generating tweets and sentiment data...")
    cur = conn.cursor()
    tweet_records = []
    sentiment_records = []
    current_time = START_DATE
    tweet_counter = 10_000_000_000
    
    emotion_to_label_map = {
        "frustration_traffic": "frustration", "frustration_krl": "frustration",
        "anxiety_weather": "anxiety", "joy_positive": "joy",
        "neutral_daily": "neutral", "anger_infrastructure": "anger",
        "fatigue_burnout": "fatigue",
    }
    
    while current_time <= END_DATE:
        hour = current_time.hour
        day = current_time.weekday()
        is_weekend = day >= 5
        
        if hour in [7, 8, 17, 18] and not is_weekend:
            volume = random.randint(80, 150)
        elif hour in [9, 10, 11, 12, 13, 19, 20, 21]:
            volume = random.randint(40, 80) if not is_weekend else random.randint(15, 40)
        elif 0 <= hour <= 5:
            volume = random.randint(5, 20)
        else:
            volume = random.randint(20, 50)
        
        if hour in [7, 8, 17, 18] and not is_weekend:
            emotion_weights = {"frustration_traffic": 0.30, "frustration_krl": 0.25, "anxiety_weather": 0.15}
        elif is_weekend:
            emotion_weights = {"joy_positive": 0.35, "neutral_daily": 0.30, "anxiety_weather": 0.10}
        else:
            emotion_weights = {"neutral_daily": 0.25, "frustration_traffic": 0.20, "anxiety_weather": 0.15}
        
        for _ in range(volume):
            tweet_time = current_time + timedelta(minutes=random.randint(0, 59))
            emotion_type = random.choices(list(emotion_weights.keys()), weights=list(emotion_weights.values()))[0]
            
            template = random.choice(INDONESIAN_TWEET_TEMPLATES[emotion_type])
            location = random.choice(JAKARTA_LOCATIONS)
            text = template.format(location) if "{}" in template else template
            
            tweet_id = str(tweet_counter)
            tweet_counter += random.randint(1, 100)
            record_id = str(uuid.uuid4())
            
            tweet_records.append((
                record_id, tweet_id, text, text, f"user_{random.randint(100000, 999999)}",
                "Jakarta, Indonesia", round(random.uniform(-6.35, -6.05), 7),
                round(random.uniform(106.70, 106.95), 7), "id",
                random.randint(0, 5), random.randint(0, 10), random.randint(0, 3),
                tweet_time, tweet_time, ["jakarta"], json.dumps({"synthetic": True})
            ))
            
            label = emotion_to_label_map[emotion_type]
            main_score = round(random.uniform(0.65, 0.95), 5)
            all_scores = {e: round(random.uniform(0.01, 0.15), 5) for e in ["joy", "sadness", "anger", "fear", "frustration", "anxiety", "neutral"]}
            all_scores[label] = main_score
            total = sum(all_scores.values())
            all_scores = {k: round(v/total, 5) for k, v in all_scores.items()}
            
            sentiment_records.append((
                str(uuid.uuid4()), "tweet", record_id, tweet_time, label, main_score,
                json.dumps(all_scores), "indobert-sentiment-v1-synthetic", random.randint(45, 200)
            ))
        
        if len(tweet_records) >= 500:
            execute_values(cur, """
                INSERT INTO raw_tweets (id, tweet_id, text, cleaned_text, author_id, author_location,
                 lat, lon, language, retweet_count, like_count, reply_count, collected_at, created_at,
                 keywords_matched, raw_json)
                VALUES %s ON CONFLICT (tweet_id, collected_at) DO NOTHING
            """, tweet_records)
            execute_values(cur, """
                INSERT INTO sentiment_results (id, source_type, source_id, analyzed_at, emotion_label,
                 emotion_score, all_scores, model_version, processing_time_ms)
                VALUES %s ON CONFLICT DO NOTHING
            """, sentiment_records)
            conn.commit()
            tweet_records = []
            sentiment_records = []
        
        current_time += timedelta(hours=1)
    
    if tweet_records:
        execute_values(cur, """
            INSERT INTO raw_tweets (id, tweet_id, text, cleaned_text, author_id, author_location,
             lat, lon, language, retweet_count, like_count, reply_count, collected_at, created_at,
             keywords_matched, raw_json)
            VALUES %s ON CONFLICT (tweet_id, collected_at) DO NOTHING
        """, tweet_records)
        execute_values(cur, """
            INSERT INTO sentiment_results (id, source_type, source_id, analyzed_at, emotion_label,
             emotion_score, all_scores, model_version, processing_time_ms)
            VALUES %s ON CONFLICT DO NOTHING
        """, sentiment_records)
        conn.commit()
    
    logger.success("Generated tweets and sentiment records")

def generate_news_data(conn):
    """Generate realistic news articles with sentiment."""
    logger.info("Generating news articles...")
    cur = conn.cursor()
    news_records = []
    sentiment_records = []
    current_time = START_DATE
    
    while current_time <= END_DATE:
        if 6 <= current_time.hour <= 22:
            n_articles = random.randint(3, 10)
        else:
            n_articles = random.randint(0, 2)
        
        for _ in range(n_articles):
            template = random.choice(NEWS_TEMPLATES)
            location = random.choice(JAKARTA_LOCATIONS)
            title = template["title"].format(location) if "{}" in template["title"] else template["title"]
            article_id = hashlib.md5(f"{title}{current_time}".encode()).hexdigest()
            
            pub_time = current_time + timedelta(minutes=random.randint(0, 59))
            article_uuid = str(uuid.uuid4())
            
            news_records.append((
                article_uuid, article_id, title,
                f"Laporan terkini mengenai {title.lower()}",
                f"Artikel lengkap mengenai {title}.",
                f"https://www.{template['source']}.com/berita/{article_id}",
                template["source"].capitalize(), f"{template['source']}.com", "Redaksi",
                pub_time, pub_time + timedelta(minutes=5),
                template["category"], ["jakarta", "berita"], json.dumps({"synthetic": True})
            ))
            
            label = template["emotion"]
            score = round(random.uniform(0.60, 0.90), 5)
            all_scores = {e: round(random.uniform(0.01, 0.15), 5)
                          for e in ["joy", "frustration", "anxiety", "anger", "neutral"]}
            all_scores[label] = score
            total = sum(all_scores.values())
            all_scores = {k: round(v/total, 5) for k, v in all_scores.items()}
            
            sentiment_records.append((
                str(uuid.uuid4()), "news", article_uuid, pub_time, label, score,
                json.dumps(all_scores), "indobert-sentiment-v1-synthetic", random.randint(80, 300)
            ))
        
        current_time += timedelta(hours=1)
    
    if news_records:
        execute_values(cur, """
            INSERT INTO news_articles (id, article_id, title, description, content, url, source_name,
             source_domain, author, published_at, collected_at, category, keywords, raw_json)
            VALUES %s ON CONFLICT (article_id, published_at) DO NOTHING
        """, news_records)
        execute_values(cur, """
            INSERT INTO sentiment_results (id, source_type, source_id, analyzed_at, emotion_label,
             emotion_score, all_scores, model_version, processing_time_ms)
            VALUES %s ON CONFLICT DO NOTHING
        """, sentiment_records)
        conn.commit()
    
    logger.success(f"Generated {len(news_records)} news articles")

def generate_city_events(conn):
    """Generate public holidays and major city events."""
    logger.info("Generating city events...")
    cur = conn.cursor()
    event_records = []
    
    for holiday_date, holiday_name in INDONESIAN_PUBLIC_HOLIDAYS_2024:
        if START_DATE.date() <= holiday_date <= END_DATE.date():
            event_records.append((
                str(uuid.uuid4()),
                hashlib.md5(f"holiday_{holiday_date}".encode()).hexdigest(),
                holiday_name, f"Hari libur nasional: {holiday_name}",
                "public_holiday", "high",
                datetime.combine(holiday_date, datetime.min.time()).replace(tzinfo=timezone.utc),
                datetime.combine(holiday_date, datetime.max.time()).replace(tzinfo=timezone.utc),
                "Seluruh Indonesia", -6.2088, 106.8456, None, "kemendikbud"
            ))
    
    current = START_DATE
    while current <= END_DATE:
        if random.random() < 0.35:
            disruption_hour = random.choice([7, 8, 9, 17, 18])
            disruption_time = current.replace(hour=disruption_hour, minute=0)
            event_records.append((
                str(uuid.uuid4()),
                hashlib.md5(f"transit_{disruption_time}".encode()).hexdigest(),
                f"Gangguan KRL Lintas {random.choice(['Bogor', 'Bekasi', 'Tangerang'])}",
                "Keterlambatan kereta akibat gangguan teknis",
                "transit_disruption", "medium",
                disruption_time, disruption_time + timedelta(hours=random.randint(1, 3)),
                "Stasiun Jakarta Kota", -6.1370, 106.8134, None, "krl_commuter"
            ))
        current += timedelta(days=1)
    
    if event_records:
        execute_values(cur, """
            INSERT INTO city_events (id, event_id, title, description, event_type, severity,
             start_time, end_time, location_name, lat, lon, expected_attendance, source)
            VALUES %s ON CONFLICT (event_id) DO NOTHING
        """, event_records)
        conn.commit()
    
    logger.success(f"Generated {len(event_records)} city events")

def generate_mood_scores(conn):
    """Generate the core mood scores."""
    logger.info("Generating mood scores...")
    cur = conn.cursor()
    mood_records = []
    current_time = START_DATE
    holiday_dates = {h[0] for h in INDONESIAN_PUBLIC_HOLIDAYS_2024}
    prev_score = 50.0
    
    while current_time <= END_DATE:
        hour = current_time.hour
        day_of_week = current_time.weekday()
        is_holiday = current_time.date() in holiday_dates
        
        # Get weather factor
        cur.execute("""
            SELECT aqi, temp_celsius FROM weather_readings
            WHERE recorded_at = %s LIMIT 1
        """, (current_time,))
        weather_row = cur.fetchone()
        if weather_row:
            aqi, temp = weather_row
            weather_factor = min(1.0, max(0, (float(aqi) - 50) / 150 * 0.4 + (float(temp) - 28) / 10 * 0.4))
        else:
            weather_factor = 0.3
        
        # Get traffic factor
        cur.execute("""
            SELECT AVG(congestion_index) FROM traffic_readings
            WHERE recorded_at >= %s AND recorded_at < %s
        """, (current_time, current_time + timedelta(hours=1)))
        traffic_row = cur.fetchone()
        traffic_factor = float(traffic_row[0]) if traffic_row and traffic_row[0] else 0.3
        
        # Base mood with sinusoidal cycle
        day_num = (current_time - START_DATE).days
        base_mood = 48 + 8 * np.sin(2 * np.pi * day_num / 30) + np.random.normal(0, 2)
        
        raw_scores = generate_mood_pattern(hour, day_of_week, is_holiday, base_mood, weather_factor, traffic_factor)
        
        # Smooth with previous score
        alpha = 0.3
        smoothed_overall = alpha * raw_scores["overall_score"] + (1 - alpha) * prev_score
        prev_score = smoothed_overall
        
        cur.execute("""
            SELECT COUNT(*) FROM raw_tweets
            WHERE collected_at >= %s AND collected_at < %s
        """, (current_time, current_time + timedelta(hours=1)))
        tweet_vol = cur.fetchone()[0] or 0
        
        social_contrib = round(random.uniform(28, 42), 1)
        traffic_contrib = round(random.uniform(18, 32), 1)
        weather_contrib = round(random.uniform(10, 20), 1)
        news_contrib = round(random.uniform(10, 18), 1)
        events_contrib = round(100 - social_contrib - traffic_contrib - weather_contrib - news_contrib, 1)
        
        contributing_factors = [
            {"factor_name": f"Kemacetan {random.choice(JAKARTA_LOCATIONS)}", "factor_type": "traffic",
             "direction": "negative" if traffic_factor > 0.4 else "neutral", "magnitude": round(traffic_factor, 3),
             "detail": f"Indeks kemacetan: {traffic_factor:.1%}"},
            {"factor_name": f"Suhu {int(weather_factor * 10 + 28)}C", "factor_type": "weather",
             "direction": "negative" if weather_factor > 0.5 else "neutral", "magnitude": round(weather_factor, 3),
             "detail": "Cuaca panas dan polusi"},
            {"factor_name": f"{tweet_vol} Cuitan", "factor_type": "social",
             "direction": "negative" if raw_scores["frustration_score"] > 55 else "positive",
             "magnitude": round(min(1.0, tweet_vol / 100), 3),
             "detail": f"Sentimen: {'frustasi' if raw_scores['frustration_score'] > 55 else 'positif'}"}
        ]
        
        mood_records.append((
            str(uuid.uuid4()), current_time, "hourly", round(smoothed_overall, 2),
            round(raw_scores["anxiety_score"], 2), round(raw_scores["joy_score"], 2),
            round(raw_scores["frustration_score"], 2), round(raw_scores["fatigue_score"], 2),
            round(raw_scores["anger_score"], 2), tweet_vol, 1, "Kemacetan Lalu Lintas",
            round(weather_contrib, 2), round(traffic_contrib, 2), round(social_contrib, 2),
            round(news_contrib, 2), round(events_contrib, 2), json.dumps(contributing_factors), "fusion-v1-synthetic"
        ))
        
        if len(mood_records) >= 24:
            execute_values(cur, """
                INSERT INTO mood_scores (id, scored_at, score_type, overall_score,
                 anxiety_score, joy_score, frustration_score, fatigue_score, anger_score,
                 tweet_volume, dominant_topic_id, dominant_topic_label, weather_contribution,
                 traffic_contribution, social_contribution, news_contribution, events_contribution,
                 contributing_factors, model_version)
                VALUES %s ON CONFLICT DO NOTHING
            """, mood_records)
            conn.commit()
            mood_records = []
        
        current_time += timedelta(hours=1)
    
    if mood_records:
        execute_values(cur, """
            INSERT INTO mood_scores (id, scored_at, score_type, overall_score,
             anxiety_score, joy_score, frustration_score, fatigue_score, anger_score,
             tweet_volume, dominant_topic_id, dominant_topic_label, weather_contribution,
             traffic_contribution, social_contribution, news_contribution, events_contribution,
             contributing_factors, model_version)
            VALUES %s ON CONFLICT DO NOTHING
        """, mood_records)
        conn.commit()
    
    logger.success("Generated mood scores")

def generate_predictions(conn):
    """Generate realistic 72h predictions."""
    logger.info("Generating predictions...")
    cur = conn.cursor()
    pred_records = []
    pred_start = END_DATE - timedelta(days=30)
    current_pred_time = pred_start
    
    while current_pred_time <= END_DATE - timedelta(hours=72):
        for horizon in range(1, 73):
            target_hour = current_pred_time + timedelta(hours=horizon)
            
            cur.execute("SELECT overall_score FROM mood_scores WHERE scored_at = %s LIMIT 1", (target_hour,))
            actual_row = cur.fetchone()
            actual_score = float(actual_row[0]) if actual_row else None
            
            if actual_score:
                prediction = actual_score + np.random.normal(0, 2 + horizon/10)
                lower = prediction - (3 + horizon/15)
                upper = prediction + (3 + horizon/15)
                mae = abs(prediction - actual_score)
            else:
                prediction = 50 + np.random.normal(0, 5)
                lower = prediction - 5
                upper = prediction + 5
                mae = None
            
            pred_records.append((
                str(uuid.uuid4()), current_pred_time, target_hour, horizon,
                float(round(prediction, 2)), float(round(lower, 2)), float(round(upper, 2)),
                float(round(lower, 2)), float(round(upper, 2)),
                float(actual_score) if actual_score else None,
                float(mae) if mae else None,
                "tft-v1-synthetic", json.dumps({"confidence": 0.8})
            ))
        
        if len(pred_records) >= 1000:
            execute_values(cur, """
                INSERT INTO mood_predictions (id, prediction_made_at, target_hour, horizon_hours,
                 predicted_overall_score, confidence_lower, confidence_upper, confidence_q10,
                 confidence_q90, actual_score, mae, model_version, feature_importance)
                VALUES %s ON CONFLICT DO NOTHING
            """, pred_records)
            conn.commit()
            pred_records = []
        
        current_pred_time += timedelta(hours=24)
    
    if pred_records:
        execute_values(cur, """
            INSERT INTO mood_predictions (id, prediction_made_at, target_hour, horizon_hours,
             predicted_overall_score, confidence_lower, confidence_upper, confidence_q10,
             confidence_q90, actual_score, mae, model_version, feature_importance)
            VALUES %s ON CONFLICT DO NOTHING
        """, pred_records)
        conn.commit()
    
    logger.success("Generated predictions")

def verify_data(conn):
    """Verify generated data quality."""
    logger.info("Verifying data quality...")
    cur = conn.cursor()
    checks = [
        ("raw_tweets", "SELECT COUNT(*) FROM raw_tweets"),
        ("weather_readings", "SELECT COUNT(*) FROM weather_readings"),
        ("traffic_readings", "SELECT COUNT(*) FROM traffic_readings"),
        ("news_articles", "SELECT COUNT(*) FROM news_articles"),
        ("city_events", "SELECT COUNT(*) FROM city_events"),
        ("sentiment_results", "SELECT COUNT(*) FROM sentiment_results"),
        ("mood_scores", "SELECT COUNT(*), AVG(overall_score), MIN(overall_score), MAX(overall_score) FROM mood_scores"),
        ("mood_predictions", "SELECT COUNT(*) FROM mood_predictions"),
    ]
    
    all_passed = True
    for table, query in checks:
        cur.execute(query)
        result = cur.fetchone()
        count = result[0]
        if count == 0:
            logger.error(f"  {table}: 0 records - FAILED")
            all_passed = False
        else:
            logger.success(f"  {table}: {count:,} records")
            if len(result) > 1 and result[1]:
                logger.info(f"    Mood avg/min/max: {result[1]:.1f}/{result[2]:.1f}/{result[3]:.1f}")
    
    return all_passed

if __name__ == "__main__":
    logger.info("Starting UEIP Demo Data Generation for Jakarta...")
    logger.info(f"Date range: {START_DATE.date()} -> {END_DATE.date()} ({DAYS_OF_DATA} days)")
    
    conn = get_db_connection()
    try:
        generate_weather_data(conn)
        generate_traffic_data(conn)
        generate_tweets_and_sentiment(conn)
        generate_news_data(conn)
        generate_city_events(conn)
        generate_mood_scores(conn)
        generate_predictions(conn)
        success = verify_data(conn)
        if success:
            logger.success("Demo data generation COMPLETE - Dashboard is ready!")
        else:
            logger.error("Some tables are empty - check errors above")
            sys.exit(1)
    except Exception as e:
        logger.exception(f"Data generation failed: {e}")
        conn.rollback()
        sys.exit(1)
    finally:
        conn.close()
