# Solar irradiance forecasting

Forecasts hourly solar irradiance (GHI) for five Saudi cities, and predicts 3 hours ahead when that forecast is likely to be wrong, for example before a dust event.

- Layer 1: Random Forest per city, weather features → GHI
- Layer 2: LightGBM meta-model, atmospheric trends + recent residuals → "error > 100 W/m² at T+3h"

## Results

Test year 2024 (train 2019–2022, validation 2023).

| City   | RMSE (W/m²) | R²    | Alert recall | Alert precision |
|--------|-------------|-------|--------------|-----------------|
| Riyadh | 51.7        | 0.975 | 67.1%        | 35.0%           |
| Jeddah | 49.5        | 0.977 | 49.2%        | 28.2%           |
| Abha   | 67.7        | 0.956 | 77.8%        | 31.5%           |
| Dammam | 49.2        | 0.976 | 52.6%        | 37.4%           |
| Qassim | 47.3        | 0.979 | 59.7%        | 29.7%           |

High-error hours are rare (1.8% to 4.9% of training hours and 5.2% to 11.7% of the 2024 test year, depending on the city), so Layer 2 uses SMOTE, class weights and a per-city threshold. Recall is favoured over precision: a false alarm costs a manual check, a missed one costs reserves.

<p align="center">
  <img src="colab_all_figures/figures/fig3_performance_comparison.png" width="48%">
  <img src="colab_all_figures/figures/fig10_alert_heatmap.png" width="48%">
</p>

## Data

Hourly weather from the [Open-Meteo](https://open-meteo.com/) historical API (CC BY 4.0), 2019–2024 (six years), for Riyadh, Jeddah, Abha, Dammam and Qassim. Engineered features include a dust proxy (wind speed × dryness), sin/cos wind direction, 1h/3h trends and lagged Layer 1 residuals.

## Usage

```bash
pip install -r requirements.txt
```

Run the notebooks in order: `01_data_collection` → `02_preprocessing` → `03_baseline_model` → `04_meta_model`. Data and trained models are committed, so any step can be run on its own.

```python
import joblib
rf = joblib.load("models/riyadh_baseline_rf.pkl")
meta = joblib.load("models/meta_improved/riyadh_improved_lgbm.pkl")
```

## Credits

Marwa Hanini, Reda Jelfa. Extends Aldossary & Alameen (2026), *Bridging accuracy and interpretability in solar forecasting*, Energy Reports.
