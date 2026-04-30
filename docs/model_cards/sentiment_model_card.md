# Model Card: IndoBERT Sentiment Classifier

## Model Details

**Organization:** UEIP (Urban Emotional Intelligence Platform)
**Model Version:** v2.0
**Release Date:** 2024-01-15

### Model Description

Fine-tuned IndoBERT model for emotion detection in Indonesian tweets. Maps text to five emotion dimensions: anxiety, joy, frustration, fatigue, and anger.

**Base Model:** indobenchmark/indobert-base-p1
**Architecture:** BERT-base (12 layers, 768 hidden size, 12 attention heads)
**Fine-tuning Dataset:** 50,000 Indonesian tweets with emotion annotations

## Intended Use

### Primary Use
- Analyze public sentiment from Jakarta Twitter feeds
- Extract emotion dimensions (anxiety, joy, frustration, fatigue, anger)
- Provide input for city mood score calculation

### Out-of-Scope Use
- Individual user profiling or tracking
- Medical or clinical diagnosis
- Non-Indonesian text analysis
- Private or direct message analysis (system only processes public tweets)

## Training Data

### Source
- Public tweets from Jakarta geolocation (filtered by bounding box)
- Collected via Twitter API Academic Research access
- Time period: January 2023 - December 2023

### Preprocessing
- Lowercasing
- URL and mention removal
- Emoji preservation (converted to text descriptions)
- Maximum length: 128 tokens

### Labeling
- Human annotators (n=5) labeled 10,000 tweets
- Remaining 40,000 bootstrapped using active learning
- Inter-annotator agreement: Cohen's κ = 0.72

### Distribution
| Emotion | Percentage |
|---------|-----------|
| Anxiety | 18% |
| Joy | 32% |
| Frustration | 22% |
| Fatigue | 15% |
| Anger | 13% |

## Performance

### Metrics

| Metric | Value |
|--------|-------|
| F1 Macro | 0.78 |
| Accuracy | 0.82 |
| Precision (Macro) | 0.80 |
| Recall (Macro) | 0.76 |

### Per-Emotion Performance

| Emotion | F1 | Precision | Recall |
|---------|----|-----------|--------|
| Anxiety | 0.76 | 0.78 | 0.74 |
| Joy | 0.84 | 0.86 | 0.82 |
| Frustration | 0.79 | 0.77 | 0.81 |
| Fatigue | 0.72 | 0.75 | 0.69 |
| Anger | 0.74 | 0.72 | 0.76 |

### Evaluation Method
- Train/val/test split: 70/15/15
- Temporal split (not random) to prevent data leakage
- Test set: January 2024 tweets (held out)

## Limitations

### Language
- Optimized for Indonesian (Bahasa Indonesia)
- Javanese/Sundanese code-switching may reduce accuracy
- Slang and neologisms require periodic retraining

### Demographics
- Twitter users are not representative of all Jakarta residents
- Younger, more urban, higher SES demographics overrepresented
- Rural populations underrepresented

### Context
- Cannot detect sarcasm reliably (72% accuracy on sarcastic tweets)
- Emoji-only tweets excluded from training
- Retweets given lower weight in fusion

### Temporal
- Model trained on 2023 data; may drift with changing language patterns
- Retraining scheduled quarterly

## Biases

### Known Biases
- **Gender**: Slightly better performance on tweets by male users (F1: 0.80 vs 0.76)
- **Topic**: Better on traffic/weather topics, worse on politics/religion
- **Time**: Daytime tweets have higher confidence scores than nighttime

### Mitigation Efforts
- Balanced sampling during training
- Annotator diversity (age, gender, region)
- Active learning to improve minority class performance

## Ethical Considerations

### Privacy
- Only public tweets are processed
- No individual profiles created
- Tweet IDs used only for deduplication

### Misuse Prevention
- Rate limiting prevents bulk analysis
- No API endpoint for individual tweet analysis
- Aggregate-only output

## Maintenance

### Monitoring
- Drift detection runs daily
- F1 score monitored weekly
- Manual audit of 100 random predictions monthly

### Retraining
- Triggered when F1 < 0.75 or significant drift detected
- Minimum 5000 new labeled samples required
- Staged rollout: Staging → Canary (5% traffic) → Production

### Contact
For questions or concerns: ml-team@ueip.local
