# Model Card: Temporal Fusion Transformer (TFT) Forecaster

## Model Details

**Organization:** UEIP (Urban Emotional Intelligence Platform)
**Model Version:** v1.2
**Release Date:** 2024-01-15
**Framework:** PyTorch + PyTorch Forecasting

### Model Description

Temporal Fusion Transformer for multi-horizon time series forecasting of city mood scores. Predicts mood scores 1-72 hours ahead with uncertainty quantification via quantile regression.

**Architecture:**
- Hidden size: 64
- LSTM layers: 2
- Attention heads: 4
- Dropout: 0.15
- Output: 7 quantiles [0.02, 0.1, 0.25, 0.5, 0.75, 0.9, 0.98]

## Intended Use

### Primary Use
- Predict Jakarta city mood scores 24-72 hours ahead
- Provide uncertainty intervals for decision making
- Enable proactive city management responses

### Out-of-Scope Use
- Predictions beyond 72 hours (accuracy degrades significantly)
- Other cities without retraining (model trained on Jakarta patterns)
- Individual-level predictions (city-wide aggregates only)
- Emergency response decisions without human oversight

## Training Data

### Source
- Historical mood_scores: January 2022 - December 2023
- Feature sources: weather, traffic, social media, news, events
- 21,888 hourly observations (3 years × 365 days × 24 hours)

### Features

**Static (time-invariant):**
- city_id: "jakarta"
- day_type: "weekday" or "weekend"

**Time-varying known (known future):**
- hour_of_day, day_of_week
- is_weekend, is_rush_hour, is_public_holiday
- scheduled_events_count, max_event_severity
- weather_forecast_temp, weather_forecast_rain_mm, weather_forecast_aqi

**Time-varying unknown (observed past only):**
- mood dimensions: anxiety, joy, frustration, fatigue, anger
- tweet_volume_log, news_sentiment_score
- city_congestion_index
- weather_temp_actual, weather_humidity, weather_aqi_actual
- dominant_topic_id

### Preprocessing
- Missing values: forward fill (max 3 hours), then mean imputation
- Outliers: Winsorize at 1% and 99%
- Normalization: GroupNormalizer per city

## Performance

### Overall Metrics

| Metric | Value |
|--------|-------|
| MAE (72h) | 5.8 |
| RMSE (72h) | 7.2 |
| MAPE (72h) | 11.2% |
| Coverage (80% CI) | 82% |
| Coverage (95% CI) | 94% |

### Per-Horizon MAE

| Horizon | MAE | Expected Accuracy |
|---------|-----|-------------------|
| 1h | 3.2 | High |
| 6h | 4.1 | High |
| 12h | 4.8 | Good |
| 24h | 5.8 | Good |
| 48h | 7.1 | Moderate |
| 72h | 8.5 | Moderate |

### Evaluation Method
- Temporal split: Train (70%), Validation (15%), Test (15%)
- No random shuffling (prevents data leakage)
- Test set: November-December 2023
- Walk-forward validation for hyperparameter tuning

## Limitations

### Geographic
- Trained exclusively on Jakarta data
- Weather patterns specific to tropical climate
- Traffic patterns specific to Jakarta's road network
- Requires 30+ days of data for new city adaptation

### Temporal
- Cannot predict unprecedented events (pandemics, natural disasters)
- Holiday patterns learned from 2022-2023; new holidays may cause errors
- Model degrades during Ramadan (different activity patterns)

### Data
- Minimum 168 hours (7 days) of recent data required
- Missing data for >6 hours significantly degrades performance
- Social media volume <100 tweets/hour reduces accuracy

### Accuracy
- MAE >10 points considered degraded (triggers retraining)
- Uncertainty intervals widen with horizon (expected)
- Quantile predictions may not be perfectly monotonic (enforced post-hoc)

## Feature Importance

Top 5 most important features (from SHAP analysis):

1. **overall_score (t-1)** — Recent mood is strongest predictor
2. **hour_of_day** — Daily seasonality
3. **city_congestion_index** — Traffic impact
4. **weather_temp_actual** — Heat effects
5. **is_weekend** — Day type patterns

## Maintenance

### Monitoring
- Drift detection runs daily at 6am
- MAE tracked on rolling 7-day window
- Coverage metrics tracked for calibration

### Retraining Triggers
- MAE_7d > 15.0 (threshold)
- Dataset drift detected
- Manual trigger available

### Validation
- New models require MAE < 10.0 on validation set
- Coverage must be 75-85% for 80% CI
- 24-hour shadow deployment before promotion

## Known Issues

### Underperformance Scenarios
1. **Severe weather events** (flooding, extreme heat): MAE increases to 12+
2. **Major holidays** (Lebaran, New Year): Unusual patterns
3. **Political events**: Social media volume spikes break volume-based features
4. **Data outages**: Missing >2 hours of any source degrades predictions

### Mitigation
- Confidence intervals widen appropriately
- Fallback to naive baseline when data quality low
- Manual override capability for known events

## Ethical Considerations

### Transparency
- Uncertainty intervals provided with all predictions
- Model limitations documented for stakeholders
- Regular accuracy reports published

### Accountability
- Human oversight required for high-stakes decisions
- Predictions labeled with confidence scores
- Audit trail of all predictions saved

### Bias
- Model may underperform in districts with lower social media penetration
- Traffic data may not capture non-motorized transport
- Weather data from limited station coverage

## Maintenance

### Contact
For technical questions: ml-team@ueip.local
For data issues: data-team@ueip.local
