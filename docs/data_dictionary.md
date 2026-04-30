# UEIP Data Dictionary

## Database Tables

### raw_tweets
Stores raw tweets collected from Twitter API.

| Column | Type | Description | Example |
|--------|------|-------------|---------|
| id | SERIAL | Primary key | 1 |
| tweet_id | VARCHAR(50) | Twitter's unique tweet ID | "1234567890123456789" |
| user_id | VARCHAR(50) | Twitter user ID | "9876543210987654321" |
| username | VARCHAR(100) | Twitter handle | @jakarta_user |
| text | TEXT | Tweet content | "Macet parah di tol jagorawi 😤" |
| collected_at | TIMESTAMPTZ | When collected | 2024-01-15 14:30:00+00 |
| lang | VARCHAR(10) | Language code | "in" (Indonesian) |
| retweet_count | INTEGER | Number of retweets | 5 |
| like_count | INTEGER | Number of likes | 12 |

### sentiment_results
NLP sentiment analysis results.

| Column | Type | Description | Example |
|--------|------|-------------|---------|
| id | SERIAL | Primary key | 1 |
| tweet_id | INTEGER | FK to raw_tweets | 1 |
| anxiety_score | FLOAT | 0-100 anxiety level | 65.5 |
| joy_score | FLOAT | 0-100 joy level | 25.3 |
| frustration_score | FLOAT | 0-100 frustration level | 72.1 |
| fatigue_score | FLOAT | 0-100 fatigue level | 45.0 |
| anger_score | FLOAT | 0-100 anger level | 68.2 |
| raw_prediction | JSONB | Full model output | {...} |
| confidence | FLOAT | Model confidence 0-1 | 0.87 |
| computed_at | TIMESTAMPTZ | When analyzed | 2024-01-15 14:31:00+00 |
| model_version | VARCHAR(50) | IndoBERT version | "v2.0" |

### mood_scores
Aggregated city mood scores.

| Column | Type | Description | Example |
|--------|------|-------------|---------|
| id | SERIAL | Primary key | 1 |
| computed_at | TIMESTAMPTZ | Hour for which mood is computed | 2024-01-15 14:00:00+00 |
| overall_score | FLOAT | **Primary metric: City Mood Score 0-100** | 52.5 |
| anxiety_score | FLOAT | Weighted anxiety 0-100 | 45.0 |
| joy_score | FLOAT | Weighted joy 0-100 | 55.0 |
| frustration_score | FLOAT | Weighted frustration 0-100 | 48.0 |
| fatigue_score | FLOAT | Weighted fatigue 0-100 | 50.0 |
| anger_score | FLOAT | Weighted anger 0-100 | 47.0 |
| raw_weights | JSONB | Source contributions | {"social": 0.3, ...} |
| contributing_factors | JSONB | Top factors | [{"factor": "traffic", ...}] |
| data_sources | JSONB | Which sources contributed | ["twitter", "traffic"] |

**Mood Score Interpretation (0-100 scale):**
- 0-35: **Critical Stress** — City-wide crisis indicators
- 35-45: **High Stress** — Elevated tension, potential incidents
- 45-55: **Neutral** — Normal baseline
- 55-65: **Positive** — Good mood, low tension
- 65-100: **Very Positive** — Exceptional well-being

### weather_readings
Weather data from OpenWeatherMap.

| Column | Type | Description | Example |
|--------|------|-------------|---------|
| id | SERIAL | Primary key | 1 |
| recorded_at | TIMESTAMPTZ | Timestamp | 2024-01-15 14:00:00+00 |
| temperature | FLOAT | Celsius | 28.5 |
| humidity | FLOAT | Percentage | 75.0 |
| aqi | INTEGER | Air Quality Index 1-5 | 3 |
| rain_mm | FLOAT | Rainfall in last hour | 0.0 |
| heat_index | FLOAT | Perceived temperature | 31.2 |

### traffic_readings
Traffic congestion per district.

| Column | Type | Description | Example |
|--------|------|-------------|---------|
| id | SERIAL | Primary key | 1 |
| district_id | VARCHAR(50) | District code | "JAK001" |
| district_name | VARCHAR(100) | Human-readable name | "Tanah Abang" |
| latitude | FLOAT | GPS latitude | -6.1865 |
| longitude | FLOAT | GPS longitude | 106.8340 |
| recorded_at | TIMESTAMPTZ | Timestamp | 2024-01-15 14:00:00+00 |
| congestion_index | FLOAT | 0-1 congestion level | 0.65 |
| average_speed | FLOAT | km/h average | 12.5 |
| free_flow_speed | FLOAT | km/h without traffic | 40.0 |

### mood_predictions
TFT model predictions.

| Column | Type | Description | Example |
|--------|------|-------------|---------|
| id | SERIAL | Primary key | 1 |
| prediction_made_at | TIMESTAMPTZ | When prediction was made | 2024-01-15 14:00:00+00 |
| target_hour | TIMESTAMPTZ | Predicted hour | 2024-01-16 08:00:00+00 |
| predicted_score | FLOAT | Median prediction | 55.2 |
| confidence_lower | FLOAT | q10 prediction | 48.5 |
| confidence_upper | FLOAT | q90 prediction | 62.0 |
| horizon_hours | INTEGER | Hours ahead | 18 |
| actual_score | FLOAT | Ground truth (if known) | 53.8 |
| mae | FLOAT | Absolute error | 1.4 |
| model_version | VARCHAR(50) | TFT version | "v1.2" |
| feature_importance | JSONB | SHAP values | {"traffic": 0.35, ...} |

### pipeline_runs
Airflow pipeline execution tracking.

| Column | Type | Description | Example |
|--------|------|-------------|---------|
| id | SERIAL | Primary key | 1 |
| pipeline_name | VARCHAR(100) | DAG name | "ueip_sentiment_ingestion" |
| run_id | VARCHAR(100) | Airflow run ID | "manual__2024-01-15" |
| status | VARCHAR(20) | success/failed/running | "success" |
| started_at | TIMESTAMPTZ | Start time | 2024-01-15 14:00:00+00 |
| ended_at | TIMESTAMPTZ | End time | 2024-01-15 14:05:00+00 |
| records_processed | INTEGER | Number of records | 1250 |
| error_message | TEXT | Error if failed | NULL |
| alert_count | INTEGER | Drift alerts triggered | 2 |

## Data Retention

- **raw_tweets**: 90 days (then archived)
- **sentiment_results**: 1 year
- **mood_scores**: Permanent
- **mood_predictions**: 1 year (with actuals for model evaluation)
- **weather/traffic**: 30 days
- **pipeline_runs**: 1 year

## Privacy Notes

- No individual user data is stored permanently
- tweet_id is used only for deduplication, not tracking
- All mood scores are city-level aggregates
