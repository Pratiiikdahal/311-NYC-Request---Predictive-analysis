# NYC 311 Resolution Time Estimator

A Streamlit app that estimates how long an NYC 311 request may take to resolve.
It uses the tuned Random Forest selected from the regression results in
`main/NYC311_EDA_ML_READABLE_PYSPARK_ONLY_FIXED.ipynb`.

## Setup on Windows

The project uses the existing model-ready data at
`Dataset/nyc_311_model_ready.csv`. Install Java 17 or newer and Python 3.10+
before creating the environment.

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-streamlit.txt
streamlit run streamlit_app.py
```

The first app load fits the selected Random Forest using the notebook's feature
preparation and best settings (40 trees, depth 8). Training takes a short while
on the 100,000-row dataset; the app caches the fitted model for its lifetime.

## Model and interpretation

The notebook's tuned Random Forest scored RMSE 1.057, MAE 0.706, and R² 0.821
on its held-out test set; RMSE and MAE are measured on the `log(1 + hours)`
target. The notebook's median absolute error after converting predictions
back to hours was 5.03 hours. These are evaluation results, not guarantees for
an individual request.

The app estimates a point value, not a prediction interval. Actual resolution
times vary substantially, and the historical data may not represent every
request or future operating conditions.
