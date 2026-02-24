from flask import Flask, request, jsonify
from flask_cors import CORS
import subprocess
import json
import sys
import os

app = Flask(__name__)
CORS(app)

# Global for simple session-less demo
last_prediction = None

# ✅ Disease Name Mapping: Scientific → User-Friendly Common Names
disease_name_map = {
    "Influenza_A": "Flu (Influenza A)",
    "Influenza_B": "Flu (Influenza B)",
    "Total_Influenza": "Seasonal Flu",
    
    "Enterovirus_Rhinovirus": "Common Cold",
    
    "RSV": "RSV Infection (Respiratory Virus)",
    
    "Adenovirus": "Adenovirus Infection",
    
    "HMPV": "Human Metapneumovirus",
    
    "Coronavirus_229E": "Seasonal Coronavirus",
    "Coronavirus_HKU1": "Seasonal Coronavirus",
    "Coronavirus_NL63": "Seasonal Coronavirus",
    "Coronavirus_OC43": "Seasonal Coronavirus",
    "Coronavirus_UnknownType": "Seasonal Coronavirus",
    "Total_Coronavirus": "Coronavirus Infection",
    
    "Parainfluenza_1": "Parainfluenza",
    "Parainfluenza_2": "Parainfluenza",
    "Parainfluenza_3": "Parainfluenza",
    "Parainfluenza_4": "Parainfluenza",
    "Parainfluenza_UnknownType": "Parainfluenza",
    "Total_Parainfluenza": "Parainfluenza Infection"
}

@app.route("/predict", methods=["POST"])
def predict():
    global last_prediction
    data = request.json
    proc = subprocess.Popen(
        [sys.executable, "predict.py"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True
    )
    stdout, stderr = proc.communicate(json.dumps(data))
    if not stdout.strip():
        return jsonify({"error": stderr}), 500
    
    result = json.loads(stdout)
    
    # DEBUG: Log raw result before mapping
    print("[PREDICT] Raw ML output:", result, flush=True)
    
    # ✅ STEP 1: Map all_disease_risk_percent dict keys from codes to display names
    if "all_disease_risk_percent" in result and isinstance(result["all_disease_risk_percent"], dict):
        new_results = {}
        for code, percent_val in result["all_disease_risk_percent"].items():
            display_name = disease_name_map.get(code, code)
            new_results[display_name] = round(float(percent_val), 2)
            print(f"[MAP] {code} → {display_name}: {round(float(percent_val), 2)}%", flush=True)
        result["all_disease_risk_percent"] = new_results
    
    # ✅ STEP 2: Map all disease code fields to display names
    fields_to_map = [
        "predicted_disease_code",
        "predicted_disease",
        "selected_disease",
        "highest_disease_code",
        "highest_disease"
    ]
    
    for field in fields_to_map:
        if field in result:
            original_code = result[field]
            mapped_name = disease_name_map.get(original_code, original_code)
            result[field] = mapped_name
            print(f"[MAP-FIELD] {field}: {original_code} → {mapped_name}", flush=True)
    
    # ✅ STEP 3: Remove scientific and code-only fields (keep only friendly names)
    fields_to_remove = [
        "predicted_disease_scientific",
        "predicted_disease_common",
        "highest_disease_code",
        "highest_disease_common",
        "highest_disease_scientific",
        "predicted_disease_code"
    ]
    
    for field in fields_to_remove:
        if field in result:
            del result[field]
    
    # DEBUG: Log final result after mapping
    print("[PREDICT] Mapped output (before JSON):", result, flush=True)
    
    last_prediction = result
    
    # ✅ STEP 4: Return only user-friendly names
    return jsonify(result)

@app.route("/chat", methods=["POST"])
def chat():
    data = request.json
    message = data.get("message", "").lower()
    lat = data.get("lat")
    lon = data.get("lon")
    
    # Intent detection
    disease_keywords = ["fever","flu","cough","virus","risk","disease"]
    hospital_keywords = ["hospital","doctor","nearby","clinic","emergency"]
    
    if any(k in message for k in disease_keywords):
        # DISEASE MODE
        if last_prediction:
            highest_disease = last_prediction.get('highest_disease', 'Unknown')
            highest_risk_percent = last_prediction.get('highest_risk_percent', 'Unknown')
            highest_risk = last_prediction.get('highest_risk', 'UNKNOWN')
            reply = f"{highest_disease} risk is {highest_risk} ({highest_risk_percent}%). Please wear mask, stay hydrated, and consult nearest hospital."
        else:
            reply = "I don't have your prediction results yet. Please run the Disease Risk Predictor first."
            
    elif any(k in message for k in hospital_keywords):
        # HOSPITAL MODE
        try:
            h_path = os.path.join(os.path.dirname(__file__), "..", "backend", "hospitals.json")
            with open(h_path, "r") as f:
                hospitals = json.load(f)
            
            if hospitals:
                # Return the first one as nearest for demo, or calculate if lat/lon provided
                h = hospitals[0]
                reply = f"Nearest hospital: {h['name']}, Phone: {h.get('phone', 'N/A')}, Address: {h['address']}. Maps: https://www.google.com/maps/search/?api=1&query={h['lat']},{h['lon']}"
            else:
                reply = "No hospitals found in the database."
        except Exception as e:
            reply = f"Error accessing hospital data: {str(e)}"
            
    else:
        # DEFAULT MODE
        reply = "I am PeerHealth Assistant. I help with disease risks and nearby hospitals. How can I assist you today?"
        
    return jsonify({"reply": reply})

if __name__ == "__main__":
    # If Node is on 5000, we run on 5001
    app.run(debug=True, port=5001)