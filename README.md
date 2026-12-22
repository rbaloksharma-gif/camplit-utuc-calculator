# CAMP-Lit recurrence risk calculator

Research tool for the UTUC CAMP-Lit model. It estimates the risk of recurrence outside the bladder
12, 24 and 36 months after radical nephroureterectomy, with death as a competing event.

## Files

- `app.py`: the Streamlit web app.
- `camplit_risk_grid.csv.gz`: predicted risks for every combination of the ten predictors
  (age 30 to 95 in 1-year steps). The app only looks up this table, so it needs no model code.
- `build_grid.py`: remakes the table from the final model. Run it inside the v8 analysis notebook
  after the final model is fitted: `exec(open("build_grid.py").read())`.

## Run on your computer

```
pip install streamlit pandas numpy altair
streamlit run app.py
```

The calculator opens in your browser at http://localhost:8501.

## Put it online (optional)

1. Make a GitHub repository with `app.py`, `camplit_risk_grid.csv.gz` and a `requirements.txt`
   that lists `streamlit`, `pandas`, `numpy` and `altair` (included).
2. Sign in at share.streamlit.io, choose the repository and `app.py`, and deploy.

## Notes

- Unknown ureteral involvement or sessile architecture is averaged over its development-cohort
  prevalence (51.7% and 9.2%), the same rule used in the external validation.
- At the external hospital the model under-predicted risk (O/E 1.28 at 24 months).
  Recalibrate to local data before any clinical use.
