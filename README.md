# ⚡ Power Outage Recovery Intelligence

An end-to-end Python machine learning web app that predicts **Estimated Time to Restoration (ETR)** for power outages and benchmarks historical grid resilience across NERC regions.

**Live Dashboard:** [https://poweroutagerecoveryintelligence-aghhgmfexbdxewigyhaqdf.streamlit.app/](https://poweroutagerecoveryintelligence-aghhgmfexbdxewigyhaqdf.streamlit.app/)

## Features
* **Interactive Restoration Predictor:** Simulate outage incidents by selecting the NERC Grid Region, primary outage cause, affected customer count, demand loss (MW), month, hour of day, and weekend flag.
* **Historical Benchmarking:** Compares each prediction against the historical median recovery time for the same region and cause.
* **Regional Visual Analytics:** Displays median recovery hours by region for the selected cause alongside recent historical incident logs.

## Project Workflow
1. **Data Cleaning & Feature Engineering:** Processed the raw Kaggle power outage dataset (`Grid_Disruption_00_14_standardized.csv`) by removing `"Unknown"` restoration records, parsing messy numeric strings with regex, and computing exact `recovery_hours` (**1,497 valid records** saved in `Dataset/cleaned_outages.csv`).
2. **Modeling Pipeline:** Built a `scikit-learn` pipeline combining `OneHotEncoder`, `StandardScaler`, and a `RandomForestRegressor` trained on log-transformed recovery hours (`np.log1p`) to handle extreme storm outliers.
3. **Deployment:** Deployed as an interactive Streamlit Community Cloud app that trains the cached pipeline directly from `Dataset/cleaned_outages.csv` on startup for seamless cross-version compatibility.

## Repository Structure
* `Dashboard.py` — Streamlit web application and live prediction pipeline
* `Dataset/cleaned_outages.csv` — Cleaned outage dataset used for training and analytics
* `recovery_model.joblib` — Locally trained model artifact
* `requirements.txt` — Python dependencies (`streamlit`, `pandas`, `numpy`, `scikit-learn`, `joblib`)

## Running Locally
```bash
pip install -r requirements.txt
streamlit run Dashboard.py
