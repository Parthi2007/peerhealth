import subprocess, json, sys

def test(date_str):
    inp = json.dumps({"date": date_str})
    proc = subprocess.run(
        [sys.executable, "predict.py"],
        input=inp, capture_output=True, text=True,
        cwd=r"c:\this pc\downloads\PROGRAMS\peerhealth_BU\peerhealth\ml"
    )
    if proc.returncode != 0:
        print(f"{date_str} -> ERROR: {proc.stderr[:200]}")
        return
    out = json.loads(proc.stdout)
    print(f"{date_str} -> Temp:{out['temperature_used']}C | {out['highest_disease']} | {out['highest_risk_percent']}%")

test("2020-04-21")
test("2000-04-21")
test("1919-04-21")
test("2020-01-15")
test("2020-07-15")
test("2020-12-25")
