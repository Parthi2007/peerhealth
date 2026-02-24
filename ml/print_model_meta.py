import joblib
import os
import json

BASE = os.path.dirname(__file__)
META_PATH = os.path.join(BASE, 'xgb_meta.pkl')

if not os.path.exists(META_PATH):
    print(json.dumps({'error':'meta not found', 'path': META_PATH}))
    raise SystemExit(1)

meta = joblib.load(META_PATH)
print(json.dumps(meta))
