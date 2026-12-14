# Content Monetization Modeler
GUVI/HCL capstone implementation: estimate YouTube advertising revenue per video-day using five regressors and Streamlit. The official dataset is synthetic; this repository ships a separate 3,000-row generated demonstration (plus duplicates), not the official data. Demo scores must not be submitted as official results.

## Windows / VS Code
Install Python 3.12 (recommended), Git and VS Code with Python extension. Open this folder in VS Code. In PowerShell:
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```
Open http://localhost:8501. The bundled demo model is trusted only if obtained from this project package. Retrain if library versions differ. Do not load untrusted joblib files.

## Official data and training
Download CSV from https://drive.google.com/drive/folders/1ybhXuva11b6zm20j35vXC33E75FS0sHN?usp=sharing and save as `data/youtube.csv`. If the folder contains multiple CSVs, inspect schema and combine only compatible partitions, not alternative versions.
```powershell
.\.venv\Scripts\python.exe train.py --data data/youtube.csv --source official
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m streamlit run app.py
```
To generate a full-size independent demo instead: `python generate_demo.py` then `python train.py --data data/demo.csv --source demo` (use venv interpreter). Default generates 120,000 rows plus 2% duplicates. Training full data can take several minutes or longer. Stop/restart app after retraining to clear cache.

## Workflow and interpretation
`train.py` validates schema, removes exact duplicates and invalid targets, audits missingness and IQR outliers, exports descriptive statistics, correlation and revenue plots. Valid high-value outliers are retained because viral videos are meaningful. Missing predictors are imputed inside each training fold (median numeric, Unknown categorical). Negative numeric values are treated as missing. `features.py` calculates engagement rate and average watch minutes, guarding zero views. One-hot encoding handles unseen categories; standardization helps linear models. Video ID is used for grouped splitting to prevent the same video appearing in training and test. Date is retained for analysis but not used as a predictor because the brief does not distinguish upload/report date. This evaluates unseen videos, not chronological forecasting. For future-date forecasting use a time-based holdout and features known before prediction.

Five models: Linear Regression, Ridge, Decision Tree, Random Forest, Gradient Boosting. Grouped 3-fold CV tunes small parameter grids and selects lowest validation RMSE. A separate 20% group holdout measures R² (higher better), RMSE and MAE (lower better, USD). Permutation importance measures how much test RMSE increases after shuffling each raw feature. Correlations and importance are associations, not causal effects. `artifacts/cleaned.csv` preserves missing predictors for leakage-safe imputation in the model. `artifacts/metrics.csv`, `importance.csv`, `predictions.csv`, `audit.json`, `summary.csv`, `category.csv`, `correlation.csv` and plots document the run. App shows nonnegative estimates; evaluation uses raw predictions. Inputs are observed or assumed performance metrics, not guaranteed future values. No real YouTube payout claim is supported.

## Deployment: Streamlit Community Cloud (chosen hosting option)
The brief specifies Streamlit and GitHub but no hosting vendor. After training official data, commit code and generated model/analytics artifacts (excluding raw and cleaned CSVs), subject to dataset sharing permissions. Ensure model file is below GitHub file limits. Create a GitHub repository and run:
```bash
git init
git add .
git commit -m "Build content monetization modeler"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/content-monetization.git
git push -u origin main
```
Sign into https://share.streamlit.io/ with GitHub, create an app, choose repository, main branch, app.py, Python 3.12 if available, and deploy. Dependencies install from requirements.txt. Verify prediction, analytics, and evaluation tabs. Do not commit secrets. No live cloud deployment has been performed here.

## Evaluation checklist
Show dataset, audit, EDA, feature formulas, five-model comparison, validation selection, test metrics, feature importance and live prediction. Explain why grouped splitting and pipeline imputation avoid leakage. The demo generator and training pipeline were executed on 3,000 base rows in Python 3.13; Streamlit was unavailable in the build environment, so browser functionality and the recommended Python 3.12 environment need local verification. Official dataset training remains pending.
