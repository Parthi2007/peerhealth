import sys
import json
import numpy as np
import joblib
import os
from datetime import datetime
import pandas as pd

BASE = os.path.dirname(__file__)

# load lightweight objects (no TF here)
xgb = joblib.load(os.path.join(BASE, "xgb_model.pkl"))
scaler = joblib.load(os.path.join(BASE, "xgb_scaler.pkl"))
meta = joblib.load(os.path.join(BASE, "xgb_meta.pkl"))

MONTH_TEMP = {
    "jan": 20.4,
    "feb": 20.4,
    "mar": 27.4,
    "apr": 27.4,
    "may": 27.4,
    "jun": 27.8,
    "jul": 27.8,
    "aug": 27.8,
    "sep": 27.8,
    "oct": 22.9,
    "nov": 22.9,
    "dec": 22.9
}

def classify_percent(percent):
    if percent < 50:
        return "LOW"
    if percent <= 80:
        return "MODERATE"
    return "HIGH"

def get_month_key(input_data):
    if "date" in input_data and input_data["date"]:
        try:
            parsed = datetime.fromisoformat(str(input_data["date"]))
            return parsed.strftime("%b").lower()
        except ValueError:
            pass
    if "month" in input_data and input_data["month"]:
        return str(input_data["month"]).lower()[:3]
    return None

# read input from stdin
raw = sys.stdin.read()
input_data = json.loads(raw or "{}")

month = get_month_key(input_data)

if "temp" in input_data and input_data["temp"] not in (None, ""):
    temp = float(input_data["temp"])
elif month and month in MONTH_TEMP:
    temp = MONTH_TEMP[month]
else:
    temp = MONTH_TEMP["feb"]

# build feature frame for each virus
viruses = meta.get('viruses', [])
feature_cols = meta.get('feature_columns', [])
rows = []
for v in viruses:
    row = {c: 0 for c in feature_cols}
    # temperature and month_idx
    if 'temperature' in feature_cols:
        row['temperature'] = temp
    if 'month_idx' in feature_cols:
        # map month to index 0-11 if present
        if month:
            import calendar
            try:
                row['month_idx'] = list(calendar.month_abbr).index(month.capitalize()) - 1
            except ValueError:
                row['month_idx'] = 0
        else:
            row['month_idx'] = 0
    # virus one-hot columns are named like 'virus_<name>' in training
    for vc in feature_cols:
        if vc.startswith('virus_'):
            name = vc[len('virus_'):]
            row[vc] = 1 if name == v else 0
    row['__virus_name'] = v
    rows.append(row)

X = pd.DataFrame(rows)[[c for c in feature_cols if c in pd.DataFrame(rows).columns]]

raw_preds = xgb.predict(X)
# scale raw predictions to 0-100 using saved scaler
scaled = scaler.transform(raw_preds.reshape(-1, 1)).reshape(-1)
all_results = {row['__virus_name']: float(round(val, 2)) for row, val in zip(rows, scaled)}

highest_disease = max(all_results, key=all_results.get)
highest_percent = all_results[highest_disease]

result = {
    "month": month,
    "temperature_used": round(temp, 2),
    "predicted_disease": highest_disease,
    "predicted_risk_percent": round(highest_percent, 2),
    "predicted_risk": classify_percent(highest_percent),
    "highest_disease": highest_disease,
    "highest_risk_percent": round(highest_percent, 2),
    "highest_risk": classify_percent(highest_percent),
    "all_disease_risk_percent": all_results
}

print(json.dumps(result))
