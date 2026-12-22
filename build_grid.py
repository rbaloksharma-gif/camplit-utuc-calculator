"""
Build the CAMP-Lit risk grid used by the calculator app.

Run this AFTER the v8 analysis notebook (UTUC_v8_final.ipynb) has been run up to the
cell that fits the final model, so that `pred_final`, `LIT_FEATS` and `EXT_H` exist.
In the notebook:   exec(open("build_grid.py").read())

It predicts the 12-, 24-, 36- and 60-month risk of recurrence outside the bladder
for every combination of the ten predictors (age 30 to 95 in 1-year steps). Unknown ureteral
involvement or sessile architecture is averaged over its CMU prevalence, exactly as
in the external validation. Output: camplit_risk_grid.csv.gz (risks in %, compressed).
"""
import itertools
import numpy as np
import pandas as pd

AGES = list(range(30, 96))                    # every year from 30 to 95
LEVELS = {
    "pT_ordinal": [0, 1, 2, 3, 4],            # 0 = pTa/Tis/T0, 1-4 = pT1-pT4
    "pN_pos": [0.0, 1.0, np.nan],             # nan = pNx (no lymph node dissection)
    "high_grade": [0, 1],
    "lvi": [0, 1],
    "margin_positive": [0, 1],
    "multifocal": [0, 1],
    "ureter_involved": [0.0, 1.0, np.nan],    # nan = unknown
    "cis": [0, 1],
    "sessile_architecture": [0.0, 1.0, np.nan],  # nan = unknown / not recorded
}

keys = list(LEVELS)
rows = [dict(age=a, **dict(zip(keys, combo)))
        for a in AGES for combo in itertools.product(*(LEVELS[k] for k in keys))]
grid = pd.DataFrame(rows)[LIT_FEATS]
print("profiles:", len(grid))

out = []
for start in range(0, len(grid), 5000):            # chunks keep memory low
    out.append(pred_final(grid.iloc[start:start + 5000].to_numpy(float)))
P = np.vstack(out)

res = grid.copy()
for j, h in enumerate(EXT_H):
    res[f"risk_{h}m"] = np.round(100 * P[:, j], 2)
# store unknown levels as the code -1 so the CSV has no blank cells
for c in ["pN_pos", "ureter_involved", "sessile_architecture"]:
    res[c] = res[c].fillna(-1).astype(int)
res.to_csv("camplit_risk_grid.csv.gz", index=False)
print("saved camplit_risk_grid.csv.gz", res.shape)
