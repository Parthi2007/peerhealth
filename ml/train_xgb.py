import pandas as pd
import joblib
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
import os

DATA_CSV = "seasonal_dataset.csv"
OUT_MODEL = "xgb_model.pkl"
OUT_SCALER = "xgb_scaler.pkl"
OUT_META = "xgb_meta.pkl"

if not os.path.exists(DATA_CSV):
    raise SystemExit(f"dataset not found: {DATA_CSV}")

df = pd.read_csv(DATA_CSV)

# prepare month index if there's a month column or date
if 'month' in df.columns:
    df['month_idx'] = df['month']
else:
    df['month_idx'] = 0

# one-hot encode virus so model learns per-virus signals
virus_dummies = pd.get_dummies(df['virus'], prefix='virus')

X = pd.concat([df[['temperature', 'month_idx']].reset_index(drop=True), virus_dummies.reset_index(drop=True)], axis=1)
y = df['risk']

# split for a quick validation
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.15, random_state=42)

model = XGBRegressor(n_estimators=300, max_depth=5, learning_rate=0.05, random_state=42)
model.fit(X_train, y_train, eval_set=[(X_val, y_val)], early_stopping_rounds=30, verbose=False)

# create a scaler to map raw predictions to 0-100 using training targets
scaler = MinMaxScaler(feature_range=(0, 100))
scaler.fit(y_train.values.reshape(-1, 1))

# Save model and metadata
joblib.dump(model, OUT_MODEL)
joblib.dump(scaler, OUT_SCALER)

meta = {
    'feature_columns': list(X.columns),
    'viruses': list(df['virus'].unique())
}
joblib.dump(meta, OUT_META)

print("✅ Seasonal XGBoost trained and saved:", OUT_MODEL, OUT_SCALER, OUT_META)