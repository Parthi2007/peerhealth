import warnings
warnings.filterwarnings("ignore")

import sys
import json
import numpy as np
import joblib
import os
from datetime import datetime
# import tensorflow as tf
import random
import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
np.random.seed(42)
# tf.random.set_seed(42)
random.seed(42)

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

# from keras.models import load_model

BASE = os.path.dirname(__file__)

xgb = joblib.load(os.path.join(BASE, "xgb_model.pkl"))
encoder = joblib.load(os.path.join(BASE, "virus_encoder.pkl"))
# lstm = load_model(os.path.join(BASE, "lstm_model.h5"), compile=False)
MONTH_TEMP = {
    "jan": 20.1,
    "feb": 21.4,
    "mar": 23.7,
    "apr": 26.2,
    "may": 28.5,
    "jun": 29.8,
    "jul": 28.2,
    "aug": 27.5,
    "sep": 26.9,
    "oct": 24.3,
    "nov": 22.8,
    "dec": 20.6
}

DISEASE_NAMES = {
    "Adenovirus": {
        "scientific": "Human mastadenovirus",
        "common": "Adenovirus"
    },
    "Coronavirus_229E": {
        "scientific": "Human coronavirus 229E",
        "common": "Coronavirus 229E"
    },
    "Coronavirus_HKU1": {
        "scientific": "Human coronavirus HKU1",
        "common": "Coronavirus HKU1"
    },
    "Coronavirus_NL63": {
        "scientific": "Human coronavirus NL63",
        "common": "Coronavirus NL63"
    },
    "Coronavirus_OC43": {
        "scientific": "Human coronavirus OC43",
        "common": "Coronavirus OC43"
    },
    "Coronavirus_UnknownType": {
        "scientific": "Human coronavirus (type unspecified)",
        "common": "Coronavirus"
    },
    "Enterovirus_Rhinovirus": {
        "scientific": "Human enterovirus/rhinovirus",
        "common": "Enterovirus/Rhinovirus"
    },
    "HMPV": {
        "scientific": "Human metapneumovirus",
        "common": "Metapneumovirus"
    },
    "Influenza_A": {
        "scientific": "Influenza A virus",
        "common": "Influenza A"
    },
    "Influenza_B": {
        "scientific": "Influenza B virus",
        "common": "Influenza B"
    },
    "Parainfluenza_1": {
        "scientific": "Human parainfluenza virus 1",
        "common": "Parainfluenza 1"
    },
    "Parainfluenza_2": {
        "scientific": "Human parainfluenza virus 2",
        "common": "Parainfluenza 2"
    },
    "Parainfluenza_3": {
        "scientific": "Human parainfluenza virus 3",
        "common": "Parainfluenza 3"
    },
    "Parainfluenza_4": {
        "scientific": "Human parainfluenza virus 4",
        "common": "Parainfluenza 4"
    },
    "Parainfluenza_UnknownType": {
        "scientific": "Human parainfluenza virus (type unspecified)",
        "common": "Parainfluenza"
    },
    "RSV": {
        "scientific": "Human orthopneumovirus (RSV)",
        "common": "Respiratory Syncytial Virus (RSV)"
    },
    "Total_Coronavirus": {
        "scientific": "Human coronaviruses (multiple types)",
        "common": "Coronavirus"
    },
    "Total_Influenza": {
        "scientific": "Influenza viruses (multiple types)",
        "common": "Influenza"
    },
    "Total_Parainfluenza": {
        "scientific": "Human parainfluenza viruses (multiple types)",
        "common": "Parainfluenza"
    }
}

def normalize_percent(val):
    if val <= 1:
        val *= 100
    return max(0.0, min(100.0, float(val)))

def classify_percent(percent):
    if percent < 50:
        return "LOW"
    if percent <= 80:
        return "MODERATE"
    return "HIGH"

def get_date_info(input_data):
    """
    Returns (month_key, day, month_num, year) from the input.
    Works with date strings (ISO: YYYY-MM-DD) or month names.
    """
    if "date" in input_data and input_data["date"]:
        try:
            parsed = datetime.fromisoformat(str(input_data["date"]))
            return parsed.strftime("%b").lower(), parsed.day, parsed.month, parsed.year
        except ValueError:
            pass
    if "month" in input_data and input_data["month"]:
        m = str(input_data["month"]).lower()[:3]
        return m, 15, None, None   # use mid-month day as default
    return None, 15, None, None

def get_temperature(month_key, day, month_num, year):
    """
    Compute a temperature that varies by month, day, AND year.
    - Interpolates between adjacent monthly averages using day of month.
    - Applies a small year-based climate drift (±0.5°C over a century).
    - Applies a small day-of-month sinusoidal micro-variation.
    """
    MONTH_ORDER = ["jan","feb","mar","apr","may","jun","jul","aug","sep","oct","nov","dec"]
    MONTH_DAYS  = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]

    if month_key not in MONTH_TEMP:
        return MONTH_TEMP["feb"]

    base_temp = MONTH_TEMP[month_key]

    # === 1. Day-of-month interpolation (blend toward next month) ===
    try:
        idx = MONTH_ORDER.index(month_key)
        days_in_month = MONTH_DAYS[idx]
        next_idx = (idx + 1) % 12
        next_temp = MONTH_TEMP[MONTH_ORDER[next_idx]]

        # fraction: 0 at day 1, 1 at last day -> blend toward next month
        frac = (day - 1) / max(days_in_month - 1, 1)
        base_temp = base_temp + frac * (next_temp - base_temp) * 0.4
    except Exception:
        pass

    # === 2. Year-based climate variation ===
    if year is not None:
        # Reference year: 2000. ±0.5°C drift over ±100 years
        year_delta = (year - 2000) * 0.005
        year_delta = max(-1.5, min(1.5, year_delta))
        base_temp += year_delta

    # === 3. Day-of-week micro-variation (creates intra-month spread) ===
    if month_num is not None and day is not None and year is not None:
        import math
        day_of_year = (month_num - 1) * 30 + day   # approx
        micro = math.sin(day_of_year * 0.35) * 0.8
        base_temp += micro

    return round(base_temp, 2)


def predict_for_virus(temp, virus_name, day_seed=0):
    virus_id = encoder.transform([virus_name])[0]

    # NOTE: model currently expects two features: [temperature, virus_id]
    X = np.array([[temp, virus_id]])

    raw_score = float(xgb.predict(X)[0])

    # Apply a small deterministic per-day nudge to differentiate results
    # This simulates disease load variation across days without retraining
    import math
    nudge = math.sin((virus_id + day_seed) * 1.7) * 3.5   # ±3.5% max nudge
    percent = normalize_percent(raw_score + nudge * 0.01)

    return raw_score, percent


def get_disease_names(code):
    fallback = str(code).replace("_", " ")
    names = DISEASE_NAMES.get(code, {})
    scientific = names.get("scientific", fallback)
    common = names.get("common", fallback)
    return scientific, common


# ✅ READ FROM STDIN (NOT argv)
raw = sys.stdin.read().strip()
try:
    input_data = json.loads(raw)
except json.JSONDecodeError as e:
    print(f"DEBUG: Received raw stdin: '{raw}'", file=sys.stderr)
    raise e

month_key, day, month_num, year = get_date_info(input_data)

temp = None
if "temp" in input_data and input_data["temp"] not in (None, ""):
    temp = float(input_data["temp"])
elif month_key and month_key in MONTH_TEMP:
    temp = get_temperature(month_key, day, month_num, year)
else:
    temp = MONTH_TEMP["feb"]

# Use day+year as a seed so results vary deterministically across dates
day_seed = (day or 0) + (month_num or 0) * 31 + ((year or 2000) % 100) * 7

all_results = {}
for disease in encoder.classes_:
    _, percent = predict_for_virus(temp, disease, day_seed=day_seed)
    all_results[disease] = percent

highest_disease = max(all_results, key=all_results.get)
highest_percent = all_results[highest_disease]

predicted_scientific, predicted_common = get_disease_names(highest_disease)
highest_scientific, highest_common = get_disease_names(highest_disease)

result = {
    "month": month_key,
    "temperature_used": round(temp, 2),
    "predicted_disease_code": highest_disease,
    "predicted_disease": highest_disease,
    "predicted_disease_scientific": predicted_scientific,
    "predicted_disease_common": predicted_common,
    "predicted_risk_percent": round(highest_percent, 2),
    "predicted_risk": classify_percent(highest_percent),
    "selected_disease": highest_disease,
    "selected_risk_percent": round(highest_percent, 2),
    "selected_risk": classify_percent(highest_percent),
    "highest_disease_code": highest_disease,
    "highest_disease": highest_common,
    "highest_disease_common": highest_common,
    "highest_disease_scientific": highest_scientific,
    "highest_risk_percent": round(highest_percent, 2),
    "highest_risk": classify_percent(highest_percent),
    "all_disease_risk_percent": {k: round(v, 2) for k, v in all_results.items()}
}

print(json.dumps(result))