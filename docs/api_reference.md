# UEIP API Reference

Base URL: `http://api.ueip.local` (production) or `http://localhost:8000` (local)

## Authentication

API key authentication is optional. If `API_KEY` is configured in the environment:

```bash
curl -H "X-API-Key: your_api_key" http://localhost:8000/mood/current
```

## Rate Limiting

- **Mood endpoints**: 60 requests/minute
- **Prediction endpoints**: 10 requests/minute
- **Default**: 100 requests/minute

Rate limit headers are included in responses:
```
X-RateLimit-Limit: 60
X-RateLimit-Remaining: 45
X-RateLimit-Reset: 1705312800
```

## Endpoints

### GET /mood/current

Get current city mood with full attribution.

**Response:**
```json
{
  "scored_at": "2024-01-15T14:00:00Z",
  "overall_score": 52.5,
  "stress_level": "neutral",
  "emotion_scores": {
    "anxiety": 45.0,
    "joy": 55.0,
    "frustration": 48.0,
    "fatigue": 50.0,
    "anger": 47.0
  },
  "dominant_emotion": "joy",
  "tweet_volume": 1250,
  "signal_contributions": [
    {"source": "social", "direction": "positive", "magnitude_pct": 30}
  ],
  "narrative": "Suasana kota stabil dengan tingkat kebahagiaan sedikit di atas rata-rata.",
  "model_version": "1.0.0",
  "data_freshness_minutes": 5
}
```

**Error Codes:**
- `404`: No mood data available yet
- `503`: Database unavailable

### GET /mood/history

Get mood history with configurable time range.

**Parameters:**
- `hours` (int, 1-720): Hours of history (default: 24)
- `granularity` (string): "hourly" or "daily" (default: hourly)

**Example:**
```bash
curl "http://localhost:8000/mood/history?hours=72&granularity=hourly"
```

**Response:**
```json
{
  "city": "jakarta",
  "from_time": "2024-01-15T14:00:00Z",
  "to_time": "2024-01-18T14:00:00Z",
  "granularity": "hourly",
  "data_points": [...],
  "summary": {"mean": 52.5, "min": 45.0, "max": 60.0, "std": 3.2}
}
```

### GET /mood/spatial

Get spatial mood/congestion data for all districts.

**Response:**
```json
{
  "recorded_at": "2024-01-15T14:00:00Z",
  "districts": [
    {
      "district_id": "JAK001",
      "district_name": "Tanah Abang",
      "lat": -6.1865,
      "lon": 106.8340,
      "congestion_index": 0.65,
      "congestion_category": "heavy"
    }
  ],
  "city_congestion_index": 0.58,
  "worst_districts": ["Kebayoran Lama", "Pancoran"],
  "best_districts": ["Kepulauan Seribu", "Menteng"]
}
```

### POST /prediction/generate

Generate 72-hour mood forecast.

**Request Body:**
```json
{
  "horizon_hours": 72,
  "include_confidence": true,
  "include_feature_importance": false
}
```

**Response:**
```json
{
  "generated_at": "2024-01-15T14:00:00Z",
  "as_of": "2024-01-15T14:00:00Z",
  "predictions": [
    {
      "target_hour": "2024-01-15T15:00:00Z",
      "point_estimate": 53.2,
      "confidence_lower_80": 48.5,
      "confidence_upper_80": 58.0,
      "stress_level": "neutral",
      "horizon_hours": 1
    }
  ],
  "model_version": "v1.2",
  "confidence_score": 0.85
}
```

**Business Logic:**
- Returns cached prediction if < 1 hour old
- Otherwise triggers new prediction synchronously
- Includes warning if model performance degraded

### GET /health

Get system health status.

**Response:**
```json
{
  "status": "healthy",
  "version": "1.0.0",
  "timestamp": "2024-01-15T14:00:00Z",
  "services": {
    "postgres": "up",
    "redis": "up",
    "kafka": "up",
    "mlflow": "up"
  },
  "latest_mood_age_minutes": 5
}
```

**Status Codes:**
- `200`: Healthy or degraded
- `503`: Critical services down

### GET /health/ready

Kubernetes readiness probe.

Returns `200` only if:
- PostgreSQL is accessible
- Redis is accessible
- At least one mood score exists

### GET /health/live

Kubernetes liveness probe. Always returns `200` if process is alive.

### GET /metrics

Prometheus metrics endpoint.

Returns metrics in Prometheus format:
```
# HELP ueip_http_requests_total Total HTTP requests
# TYPE ueip_http_requests_total counter
ueip_http_requests_total{method="GET",path="/mood/current",status_code="200"} 150
```

## Error Codes

| Code | Meaning | When It Occurs |
|------|---------|----------------|
| 400 | Bad Request | Invalid parameters |
| 401 | Unauthorized | Invalid API key |
| 404 | Not Found | No data available |
| 422 | Validation Error | Schema validation failed |
| 429 | Too Many Requests | Rate limit exceeded |
| 500 | Internal Server Error | Unexpected server error |
| 503 | Service Unavailable | Database or cache down |

## Caching

- **Current mood**: 5-minute cache in Redis
- **History/timeline**: 5-minute cache, `Cache-Control: max-age=300` header
- **Predictions**: 1-hour cache
- **Spatial data**: 15-minute cache
- **Topics**: 1-hour cache

## Pagination

Not currently implemented. All endpoints return complete datasets.
Recommended client-side filtering for large datasets.
