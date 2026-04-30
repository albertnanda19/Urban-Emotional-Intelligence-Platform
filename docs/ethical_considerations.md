# Ethical Considerations for UEIP

## Data Privacy

### Principles
1. **Aggregation First**: All mood scores are city-level aggregates. No individual tracking.
2. **Minimal Retention**: Raw tweets retained for 90 days maximum, then anonymized or deleted.
3. **No PII**: Personal identifiable information is never stored permanently.
4. **Public Data Only**: System only processes publicly available tweets.

### Implementation
- tweet_id used only for deduplication, not for user tracking
- User IDs are hashed before storage
- Usernames not stored in database (only present temporarily in Kafka)
- Geolocation fuzzed to district level (not exact coordinates)

## Potential Misuse

### What This System Should NOT Be Used For

1. **Individual Surveillance**
   - ❌ Tracking specific users or groups
   - ❌ Identifying "troublemakers"
   - ❌ Predicting individual behavior

2. **Law Enforcement**
   - ❌ Predicting crime or civil unrest
   - ❌ Preemptive policing
   - ❌ Protest prediction

3. **Political Manipulation**
   - ❌ Optimizing messaging timing based on mood
   - ❌ Manipulating public sentiment
   - ❌ Astroturfing detection (out of scope)

4. **Commercial Exploitation**
   - ❌ Targeting ads based on city mood
   - ❌ Dynamic pricing based on stress levels
   - ❌ Insurance risk scoring

### Appropriate Use Cases

1. **City Planning**
   - ✅ Optimizing public transport schedules
   - ✅ Planning events during positive mood periods
   - ✅ Resource allocation for city services

2. **Emergency Response**
   - ✅ Identifying city-wide stress during natural disasters
   - ✅ Coordinating relief efforts
   - ⚠️ Always with human oversight

3. **Public Health**
   - ✅ Aggregate sentiment tracking (not clinical diagnosis)
   - ✅ Understanding population-level stress patterns
   - ⚠️ Never for individual health decisions

## Bias Acknowledgment

### Known Biases

1. **Demographic Bias**
   - Twitter users skew younger, urban, higher SES
   - Rural Jakarta underrepresented
   - Non-Indonesian speakers excluded
   - Non-smartphone users not captured

2. **Temporal Bias**
   - Daytime activity overrepresented
   - Workday patterns don't reflect weekends
   - Ramadan patterns different but not fully learned

3. **Geographic Bias**
   - Traffic data covers only major roads
   - Weather stations limited to central Jakarta
   - District-level aggregation masks neighborhood differences

4. **Topic Bias**
   - Traffic/weather well-represented
   - Cultural events underrepresented
   - Political sentiment may be self-censored

### Mitigation Efforts

1. **Data Collection**
   - Multi-source fusion reduces single-source bias
   - Weighting by source reliability
   - Active learning for underrepresented groups

2. **Model Training**
   - Balanced sampling during training
   - Diverse annotator pool
   - Regular bias audits

3. **Output**
   - Confidence intervals reflect uncertainty
   - Separate tracking by district when possible
   - Regular accuracy reports by demographic segment

## Limitations

### What the Mood Score Is
- A **proxy indicator** based on social media, traffic, and weather
- An **aggregate measure** that doesn't represent every individual
- A **short-term snapshot** (hourly) not a long-term trend
- **Correlative, not causal**: High traffic correlates with stress but doesn't cause it directly

### What the Mood Score Is NOT
- A measure of actual mental health
- A diagnostic tool for clinical conditions
- A predictor of individual behavior
- A measure of happiness or life satisfaction
- Representative of all Jakarta residents

### Appropriate Interpretation
- Changes of 5-10 points: Normal variation
- Changes of 15+ points: Significant event detected
- Absolute values: Reference only, not absolute truth
- Predictions: Uncertainty intervals must be considered

## Responsible Disclosure

### Security Issues
If you discover a security vulnerability:
1. Email: security@ueip.local
2. Do not disclose publicly until fixed
3. Allow 30 days for remediation
4. Credit will be given in security advisories

### Data Issues
If you believe your data was improperly included:
1. Email: privacy@ueip.local
2. Provide tweet_id or approximate timestamp
3. We will verify and remove if valid
4. Process takes 5-7 business days

### Bias Reports
If you identify systematic bias:
1. Email: ethics@ueip.local
2. Include specific examples and impact
3. We will investigate and publish findings
4. Mitigation plan shared publicly

## Governance

### Ethics Board
- Quarterly review of system usage
- Approval required for new data sources
- Veto power over proposed features
- External members from civil society

### Transparency
- Monthly accuracy reports published
- Annual bias audit results public
- Model cards updated with each release
- API documentation includes limitations

### Accountability
- Clear data lineage tracking
- Audit logs for all predictions
- Human oversight for high-stakes decisions
- Regular stakeholder feedback sessions

## Version History

- **v1.0** (2024-01-15): Initial ethical guidelines
- **v1.1** (2024-02-01): Added misuse scenarios section
- **v1.2** (2024-03-01): Updated bias acknowledgment based on audit

## Contact

- General questions: ethics@ueip.local
- Security issues: security@ueip.local
- Privacy concerns: privacy@ueip.local
- Bias reports: bias@ueip.local
