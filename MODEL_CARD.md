# Model card: late-delivery risk (logistic regression, C=0.1)

**Intended use:** rank parcels at origin departure for priority handling. **Not for:** staff performance evaluation, customer penalties, or real operations without retraining on real data.

## Data
- 1,506,000 scan rows, 300,000 shipments, 12 hubs, Jan 2025 to Jun 2026; 7.8% late.
- Removed 6,000 duplicate scans; converted IST and UTC scans to UTC; mapped four renamed hubs; ordered by event time, not arrival.
- Prediction at origin departure with 24 features. Later scans are excluded; history uses only already delivered shipments.
- Train 2025 (196,524), validation Jan-Mar 2026 (49,609), test Apr-Jun 2026 (49,945), with outcome embargo.
- Missing values: median imputation plus missing flags. High-cardinality IDs: smoothed past-only late rates.

## Performance
- Recall at 60% precision: validation 41.2%, test 44.5%
- Test at threshold 0.372: precision 58.8%, recall 45.7%, 7.3% of parcels alerted

## Limitations
- All data is synthetic, so the results show the method works and say nothing about a real courier network.
- Test recall is 8.1% higher than validation, outside the 5% band. The test quarter includes June monsoon and has a higher late rate (9.4% against 7.1%), which is the likely reason.
- Precision at the validation threshold is 58.8% on test, slightly under the 60% target; review the threshold monthly.
- Gradient boosting has a higher test PR-AUC, but the model was chosen on validation recall, so the test set was not used to switch.

## Maintenance
Retrain quarterly; check precision, calibration and regional recall monthly. Load with `joblib.load` (same scikit-learn version).
