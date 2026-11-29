# CareOptima AI
## Healthcare intelligence and SDG 12

A complementary Streamlit application for the CareOptima AI Power BI Predictive Intelligence Edition. It uses the supplied synthetic dataset and the actual saved Random Forest estimator from the project.

### Quick start (Windows)

1. Extract the entire ZIP. Keep all folders together.
2. Ensure **Python 3.12 (64-bit)** is installed. Open the folder and double-click `run_app.bat`.
3. The first run creates an isolated environment and installs the pinned dependencies. An internet connection is needed for this installation.
4. Open the browser address shown, normally **http://localhost:8501**. No account, API key or retraining is required.

### Manual start (Windows PowerShell / macOS / Linux)

Create and activate a Python 3.12 virtual environment, then install dependencies from the project directory:

```bash
python -m venv .venv
# On Windows: .venv\Scripts\activate
# On macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The app is local unless you deliberately deploy it to a hosting service. To stop it, press Ctrl+C in the terminal. The package includes a pinned `requirements.txt` and a Streamlit theme configuration for deployment. If deploying using Streamlit Community Cloud, select app.py as the entry point and use Python 3.12.

### Five sections

| Section | Purpose |
|---|---|
| Command Center | Historical performance, recovery, capacity strain, spending and filters |
| AI Forecast | Country-level Q1 2025 projection, 2024 backtest, error comparison and export |
| Scenario Lab | Real Random Forest inference with country/region selection and six adjustable predictors |
| SDG 12 Impact | Illustrative capacity calculator, reusable bed-days, additional admissions and impact indicators |
| Model Validation | Model selection scores, held-out metrics, feature importance and notebook/code downloads |

### Project assets

- `app.py`: Streamlit UI
- `analytics.py`: data, feature preparation, inference and impact arithmetic
- `SourceData/`: original five supplied synthetic CSVs and dictionary
- `model/`: trained estimator, original backtest/forecast CSVs, evaluation metrics and metadata
- `train.py`: original training workflow
- `CareOptima AI - Machine Learning.ipynb`: executed notebook containing the same ML workflow
- `test_app.py`: model verification and interactive Streamlit smoke test
- `assets/style.css` and `.streamlit/config.toml`: custom visual identity
- `run_app.bat`: Windows launcher

### Model reproduction and testing

The model is a Random Forest Regression trained on simulated regional performance, with validation in 2023 and held-out test in 2024. The trained estimator is included. To intentionally retrain using the bundled data and overwrite the model assets:

```bash
python train.py --data SourceData --output model
```

Run the verification test:

```bash
python test_app.py
```

The 2024 country-quarter MAE is 0.575 weeks for Random Forest versus 0.595 for persistence; R² is 0.945. Validation selection and test evaluation are temporally separated. Regional inference at unchanged inputs reproduces all 212 archived Q1 2025 region predictions to CSV precision. The estimator is loaded only from the included, trusted model artifact; never load untrusted joblib files.

### Interpretation and limitations

All performance, staffing and resource data are synthetic and are not real country performance estimates. Q1 2025 is a historical projection from Q4 2024, not a current forecast. Scenario Lab modifies observed inputs to explore model outputs; it does not estimate causal intervention effects, and some scenarios may be outside the training-origin ranges. The bed-day calculator is an illustrative arithmetic scenario with quality safeguards. Inventory, stock-outs, actual waste, energy and water consumption were not provided; actual SDG 12 savings cannot be claimed. Do not use this prototype for medical or operational decisions without external validation.

The five original Power BI tables are unchanged; this is a separate companion application rather than a replacement for the Power BI dashboard.
