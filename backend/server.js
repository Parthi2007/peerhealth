const express = require("express");
const cors = require("cors");
const bodyParser = require("body-parser");
const { exec } = require("child_process");
const path = require("path");
const fs = require("fs");

const app = express();

app.use(cors());
app.use(bodyParser.json());
app.use(express.static(path.join(__dirname, "public")));

app.use((req, res, next) => {
    console.log(`[${new Date().toISOString()}] ${req.method} ${req.url}`);
    next();
});

let hospitals = [];
try {
    const hpath = path.join(__dirname, "hospitals.json");
    if (fs.existsSync(hpath)) {
        hospitals = require("./hospitals.json");
    } else {
        console.warn('[server] hospitals.json not found, using empty fallback');
    }
} catch (e) {
    console.error('[server] failed to load hospitals.json', e && e.message ? e.message : e);
    hospitals = [];
}

let lastPredictionData = null;

// ✅ Disease Name Mapping: Scientific Names → Simple Common Names for Public Users
const diseaseNameMap = {
    "Influenza_A": "Flu",
    "Influenza_B": "Flu",
    "Total_Influenza": "Seasonal Flu",
    
    "Enterovirus_Rhinovirus": "Common Cold",
    
    "RSV": "Respiratory Infection",
    
    "Adenovirus": "Adenovirus",
    
    "HMPV": "Respiratory Virus",
    
    "Coronavirus_229E": "Coronavirus",
    "Coronavirus_HKU1": "Coronavirus",
    "Coronavirus_NL63": "Coronavirus",
    "Coronavirus_OC43": "Coronavirus",
    "Coronavirus_UnknownType": "Coronavirus",
    "Total_Coronavirus": "Coronavirus Infection",
    
    "Parainfluenza_1": "Parainfluenza",
    "Parainfluenza_2": "Parainfluenza",
    "Parainfluenza_3": "Parainfluenza",
    "Parainfluenza_4": "Parainfluenza",
    "Parainfluenza_UnknownType": "Parainfluenza",
    "Total_Parainfluenza": "Parainfluenza Infection"
};

// ✅ Calculate realistic trend forecast based on current highest risk
function calculateTrendForecast(highestRiskPercent) {
    const current = Math.max(0, Math.min(100, parseFloat(highestRiskPercent) || 0));
    
    // Determine trend factor based on current risk level
    let factor;
    if (current < 50) {
        // LOW RISK: assume outbreak increasing (10% weekly increase)
        factor = 1.10;
        console.log(`[FORECAST] LOW RISK (${current}%) - Outbreak trend: +10% per week`);
    } else if (current < 75) {
        // MODERATE RISK: slight increase (5% weekly increase)
        factor = 1.05;
        console.log(`[FORECAST] MODERATE RISK (${current}%) - Slight increase: +5% per week`);
    } else {
        // HIGH RISK: assume post-peak decline (5% weekly decrease)
        factor = 0.95;
        console.log(`[FORECAST] HIGH RISK (${current}%) - Post-peak decline: -5% per week`);
    }
    
    // Calculate week-by-week forecast (cumulative factors)
    const week1 = Math.max(0, Math.min(100, current * factor));
    const week2 = Math.max(0, Math.min(100, week1 * factor));
    
    return {
        current_week: Math.round(current * 100) / 100,
        next_week: Math.round(week1 * 100) / 100,
        week_after_next: Math.round(week2 * 100) / 100
    };
}

// ✅ Helper function to convert disease codes to user-friendly names
function mapDiseaseNames(data) {
    if (!data) return data;
    
    const mapped = JSON.parse(JSON.stringify(data)); // Deep copy
    
    // Keep all_disease_risk_percent with original codes for chart display
    // The frontend will use DISEASE_LABEL to convert codes to friendly names
    
    // Map only disease name fields to user-friendly names
    const fieldsToMap = [
        'predicted_disease',
        'selected_disease',
        'highest_disease',
        'predicted_disease_code',
        'highest_disease_code'
    ];
    
    for (const field of fieldsToMap) {
        if (mapped[field]) {
            const original = mapped[field];
            mapped[field] = diseaseNameMap[original] || original;
            console.log(`[MAP-FIELD] ${field}: ${original} → ${mapped[field]}`);
        }
    }
    
    // Remove scientific/code-only fields to avoid confusion
    delete mapped.predicted_disease_scientific;
    delete mapped.predicted_disease_common;
    delete mapped.highest_disease_scientific;
    delete mapped.highest_disease_common;
    delete mapped.highest_disease_code;
    delete mapped.predicted_disease_code;
    
    console.log('[MAPPED] Final result to send to frontend:', mapped);
    return mapped;
}
app.get("/", (req, res) => {
    res.sendFile(path.join(__dirname, "public", "index.html"));
});

// ---------------- ML RUNNER ----------------
function runPredict(payload, callback) {
    const input = JSON.stringify(payload || {});

    const child = exec("python ../ml/predict.py", { timeout: 60000 }, (err, stdout, stderr) => {
        if (err) {
            console.error('[server] Exec error:', err.message, 'Stderr:', stderr);
            return callback(new Error(stderr || err.message || "Prediction failed"));
        }

        try {
            const jsonMatch = stdout.match(/\{[\s\S]*\}/);
            if (!jsonMatch) throw new Error("No JSON found in output");
            callback(null, JSON.parse(jsonMatch[0]));
        } catch (e) {
            console.error('[server] JSON parse error:', e.message, 'Raw stdout:', stdout);
            callback(new Error("Invalid ML response: " + e.message));
        }
    });

    child.stdin.write(input);
    child.stdin.end();
}

// ---------------- FAST ML ----------------
function runPredictFast(payload, callback) {
    const input = JSON.stringify(payload || {});

    const child = exec("python ../ml/quick_predict.py", { timeout: 20000 }, (err, stdout, stderr) => {
        if (err) {
            console.error('[server] Exec error in fast-predict:', err.message, 'Stderr:', stderr);
            return callback(new Error(stderr || err.message || "Fast prediction failed"));
        }

        try {
            const jsonMatch = stdout.match(/\{[\s\S]*\}/);
            if (!jsonMatch) throw new Error("No JSON found in output");
            callback(null, JSON.parse(jsonMatch[0]));
        } catch (e) {
            console.error('[server] JSON parse error in fast-predict:', e.message, 'Raw stdout:', stdout);
            callback(new Error("Invalid fast ML response: " + e.message));
        }
    });

    child.stdin.write(input);
    child.stdin.end();
}

// ---------------- MODEL INFO ----------------
function runModelInfo(callback) {
    const child = exec("python ../ml/print_model_meta.py", { timeout: 10000 }, (err, stdout, stderr) => {
        if (err) {
            console.error('[server] Exec error in model-info:', err.message, 'Stderr:', stderr);
            return callback(new Error(stderr || err.message || 'model info failed'));
        }
        try {
            const jsonMatch = stdout.match(/\{[\s\S]*\}/);
            if (!jsonMatch) throw new Error("No JSON found in output");
            callback(null, JSON.parse(jsonMatch[0]));
        } catch (e) {
            console.error('[server] JSON parse error in model-info:', e.message, 'Raw stdout:', stdout);
            callback(new Error('Invalid model meta response: ' + e.message));
        }
    });
}

app.get('/model-info', (req, res) => {
    runModelInfo((err, info) => {
        if (err) {
            console.error(err.message);
            return res.status(500).json({ error: err.message });
        }
        res.json(info);
    });
});

// ---------------- ROUTES ----------------

app.post("/predict", (req, res) => {
    runPredict(req.body, (error, data) => {
        if (error) {
            console.error(error.message);
            return res.status(500).json({ error: error.message });
        }

        // ✅ Apply disease name mapping before returning to frontend
        const mappedData = mapDiseaseNames(data);
        
        // ✅ Calculate trend forecast based on highest risk
        const highestRisk = mappedData.highest_risk_percent || 0;
        mappedData.trend_forecast = calculateTrendForecast(highestRisk);
        console.log('[TREND] Forecast:', mappedData.trend_forecast);
        
        lastPredictionData = mappedData;
        res.json(mappedData);
    });
});

app.post("/fast-predict", (req, res) => {
    runPredictFast(req.body, (error, data) => {
        if (error) {
            console.error(error.message);
            return res.status(500).json({ error: error.message });
        }

        // ✅ Apply disease name mapping before returning to frontend
        const mappedData = mapDiseaseNames(data);
        
        // ✅ Calculate trend forecast based on highest risk
        const highestRisk = mappedData.highest_risk_percent || 0;
        mappedData.trend_forecast = calculateTrendForecast(highestRisk);
        
        lastPredictionData = mappedData;
        res.json(mappedData);
    });
});

app.get("/diseases", (req, res) => {
    runPredict({ month: "feb" }, (error, data) => {
        if (error) {
            console.error(error.message);
            return res.status(500).json({ error: error.message });
        }

        // ✅ Apply disease name mapping to disease list
        const mappedData = mapDiseaseNames(data);
        const diseaseList = Object.keys(mappedData.all_disease_risk_percent || {});
        res.json({ diseases: diseaseList });
    });
});

// ---------------- HOSPITAL DISTANCE ----------------

function haversineDistance(lat1, lon1, lat2, lon2) {
    const toRad = deg => deg * Math.PI / 180;
    const R = 6371;

    const dLat = toRad(lat2 - lat1);
    const dLon = toRad(lon2 - lon1);

    const a =
        Math.sin(dLat / 2) ** 2 +
        Math.cos(toRad(lat1)) * Math.cos(toRad(lat2)) *
        Math.sin(dLon / 2) ** 2;

    return R * 2 * Math.atan2(Math.sqrt(a), Math.sqrt(1 - a));
}

app.post("/nearby-hospital", (req, res) => {
    const { lat, lon, k } = req.body || {};

    if (typeof lat !== "number" || typeof lon !== "number") {
        return res.status(400).json({ error: "lat & lon required" });
    }

    const count = k || 5;

    const withDistance = hospitals.map(h => ({
        ...h,
        distance_km: haversineDistance(lat, lon, h.lat, h.lon)
    }));

    withDistance.sort((a, b) => a.distance_km - b.distance_km);

    res.json({ nearest: withDistance.slice(0, count) });
});

// ---------------- CHATBOT ----------------
// ✅ Comprehensive Disease Knowledge Base
const diseaseKnowledgeBase = {
    "Flu": {
        commonNames: ["Flu", "Influenza", "Seasonal Flu", "Influenza_A", "Influenza_B"],
        symptoms: ["Fever (101-104°F)", "Body aches and fatigue", "Dry cough", "Sore throat", "Headache", "Chills"],
        causes: "Influenza virus spreads through respiratory droplets from coughs and sneezes",
        precautions: [
            "Wear N95 or surgical mask in crowded areas",
            "Wash hands frequently for 20 seconds",
            "Avoid touching face, nose, eyes",
            "Get flu vaccine annually",
            "Stay home if sick (5-7 days)",
            "Maintain 6 feet distance from sick people",
            "Stay hydrated and get rest"
        ],
        whenToSeDoctor: "High fever (>102°F), trouble breathing, persistent cough >1 week, confusion, or severe weakness"
    },
    "Common Cold": {
        commonNames: ["Common Cold", "Cold", "Enterovirus", "Rhinovirus", "Enterovirus_Rhinovirus"],
        symptoms: ["Runny/stuffy nose", "Mild cough", "Sore throat", "Sneezing", "Mild fever (if any)", "Fatigue"],
        causes: "Over 200 viruses can cause cold, mainly rhinoviruses transmitted through air or touch",
        precautions: [
            "Wash hands regularly, especially after coughing/sneezing",
            "Avoid close contact with infected people",
            "Use tissues when sneezing/coughing",
            "Clean frequently touched surfaces",
            "Stay hydrated and rest well",
            "Gargle with salt water for sore throat",
            "Use saline nasal drops for congestion"
        ],
        whenToSeDoctor: "Symptoms last >10 days, severe chest pain, difficulty breathing, or high fever (>103°F)"
    },
    "Coronavirus": {
        commonNames: ["Coronavirus", "COVID-19", "Coronavirus_OC43", "Coronavirus_229E", "Coronavirus_HKU1", "Coronavirus_NL63"],
        symptoms: ["Fever (100.4°F or higher)", "Dry cough", "Tiredness/fatigue", "Shortness of breath (in severe cases)", "Loss of taste/smell (less common)", "Sore throat", "Headache"],
        causes: "Coronavirus family of viruses, spreads through respiratory droplets and aerosols",
        precautions: [
            "Wear N95/KN95 mask in public areas",
            "Maintain 6+ feet distance in crowded areas",
            "Wash hands frequently with soap",
            "Use hand sanitizer (60% alcohol) when soap unavailable",
            "Get vaccinated and boosters",
            "Stay home if positive (5-10 days)",
            "Improve ventilation in indoor spaces",
            "Isolate if showing symptoms"
        ],
        whenToSeDoctor: "Difficulty breathing, chest pain, confusion, inability to wake/stay awake, pale/blue lips, or severe symptoms"
    },
    "Parainfluenza": {
        commonNames: ["Parainfluenza", "Parainfluenza_1", "Parainfluenza_2", "Parainfluenza_3", "Parainfluenza_4"],
        symptoms: ["Barky/croupy cough (seal-like)", "Runny nose", "Sore throat", "Low-grade fever", "Hoarseness", "Difficulty breathing at night"],
        causes: "Parainfluenza viruses spread through respiratory droplets, common in children",
        precautions: [
            "Use humidifier to ease cough",
            "Stay hydrated",
            "Avoid smoke and air pollution",
            "Use saline nasal drops",
            "Wash hands frequently",
            "Avoid close contact with infected persons",
            "Keep indoor air moist and warm"
        ],
        whenToSeDoctor: "Severe trouble breathing, blue lips, drooling, unable to swallow, or symptoms worsen after 3 days"
    },
    "Respiratory Infection": {
        commonNames: ["Respiratory Infection", "Respiratory Syncytial Virus", "RSV", "Respiratory Virus"],
        symptoms: ["Congestion and runny nose", "Dry cough", "Low-grade fever", "Sore throat", "Sneezing", "Fatigue", "Wheezing (in severe cases)"],
        causes: "Respiratory viruses including RSV transmitted through respiratory droplets and contact",
        precautions: [
            "Wear surgical mask in crowded settings",
            "Wash hands thoroughly and frequently",
            "Avoid touching face after contact with others",
            "Disinfect commonly touched surfaces",
            "Maintain good ventilation indoors",
            "Stay home while symptomatic",
            "Use saline for nasal congestion"
        ],
        whenToSeDoctor: "Difficulty breathing, wheezing, high fever (>102°F), or symptoms persist >2 weeks"
    },
    "Adenovirus": {
        commonNames: ["Adenovirus", "Adenovirus infection"],
        symptoms: ["Sudden high fever (102-104°F)", "Cough and sore throat", "Runny nose", "Fatigue", "Eye redness (conjunctivitis)", "Diarrhea (sometimes)"],
        causes: "Adenovirus transmitted through respiratory droplets, fecal-oral route, and eye contact",
        precautions: [
            "Maintain strict hand hygiene",
            "Avoid touching eyes, nose, mouth",
            "Use separate towels if eye infected",
            "Wear mask in public",
            "Clean/disinfect surfaces regularly",
            "Stay home for 7-14 days",
            "Avoid sharing utensils or toothbrushes"
        ],
        whenToSeDoctor: "High fever lasting >5 days, severe throat pain, difficulty breathing, or eye pain/vision changes"
    },
    "Respiratory Virus": {
        commonNames: ["Respiratory Virus", "HMPV", "Human Metapneumovirus"],
        symptoms: ["Cough (sometimes with mucus)", "Runny/stuffy nose", "Sore throat", "Fever", "Shortness of breath", "Fatigue"],
        causes: "Metapneumovirus spreads through respiratory secretions, similar transmission to flu",
        precautions: [
            "Use N95 mask in high-risk settings",
            "Practice good hand hygiene",
            "Maintain physical distance (6+ feet)",
            "Avoid crowded places when sick",
            "Get adequate sleep and nutrition",
            "Stay hydrated",
            "Clean surfaces with disinfectant"
        ],
        whenToSeDoctor: "Severe cough, shortness of breath at rest, high fever >103°F, or symptoms worsening over time"
    }
};

// Helper function to get disease info by common name
function getDiseasInfo(commonName) {
    // Direct lookup
    if (diseaseKnowledgeBase[commonName]) {
        return diseaseKnowledgeBase[commonName];
    }
    
    // Search by alternative names
    for (const [name, info] of Object.entries(diseaseKnowledgeBase)) {
        if (info.commonNames && info.commonNames.some(cn => cn.toLowerCase() === commonName.toLowerCase())) {
            return info;
        }
    }
    return null;
}

// Helper function to format response as HTML
function formatDiseaseInfo(name, info) {
    if (!info) return `❌ No information available for "${name}"`;
    
    let html = `<b>📋 ${name} Information:</b><br>`;
    html += `<br><b>🦠 Symptoms:</b><br>• ${info.symptoms.join("<br>• ")}<br>`;
    html += `<br><b>🔬 Cause:</b><br>${info.causes}<br>`;
    html += `<br><b>🛡️ Precautions:</b><br>• ${info.precautions.join("<br>• ")}<br>`;
    html += `<br><b>⚕️ When to See Doctor:</b><br>${info.whenToSeDoctor}`;
    html += `<br><br><small style="color:#666;font-style:italic;">⚠️ This is not medical advice. Consult a healthcare provider for proper diagnosis.</small>`;
    
    return html;
}

app.post("/chat", (req, res) => {
    const { message, lat, lon, nearestHospital, allDiseaseRisks } = req.body;
    const msg = (message || "").toLowerCase().trim();

    let replyText = "";
    let replyType = "html";

    // ===== KEYWORD MATCHING =====
    
    // Hospital query
    if (msg.includes("hospital") || msg.includes("doctor") || msg.includes("clinic") || msg.includes("nearby") || msg.includes("emergency")) {
        const h = nearestHospital;
        if (h) {
            const phone = h.phone || "N/A";
            const mapsUrl = `https://www.google.com/maps/dir/?api=1&origin=${lat},${lon}&destination=${h.lat},${h.lon}`;
            replyText = `🏥 <b>${h.name}</b><br>📍 ${h.address || "See map"}<br>📏 ${h.distance_km.toFixed(1)} km away<br>📞 <a href="tel:${h.phone}" style="color:#2451ff">${phone}</a><br><a href="${mapsUrl}" target="_blank" style="color:#2451ff;font-weight:600;">🗺 Directions →</a>`;
        } else {
            replyText = "🏥 No nearby hospital found. Please enable location access.";
        }
    }
    // Symptoms query for all diseases
    else if (msg.includes("symptom") && (msg.includes("all") || msg.includes("each") || msg.includes("every"))) {
        if (lastPredictionData && lastPredictionData.all_disease_risk_percent) {
            const diseases = Object.keys(lastPredictionData.all_disease_risk_percent);
            replyText = `<b>📊 Symptoms for All Detected Diseases:</b><br>`;
            
            const diseaseList = [];
            for (const code of diseases) {
                const friendly = diseaseNameMap[code] || code;
                const info = getDiseasInfo(friendly);
                if (info) {
                    diseaseList.push(`<b>${friendly}:</b> ${info.symptoms.slice(0, 3).join(", ")}...`);
                }
            }
            
            replyText += diseaseList.length > 0 
                ? diseaseList.join("<br>") 
                : "No disease information available.";
            replyText += `<br><br><small style="color:#666;font-style:italic;">💡 Ask about a specific disease for full details!</small>`;
        } else {
            replyText = "⚠️ Please run a prediction first to see disease information.";
        }
    }
    // Precautions query
    else if (msg.includes("precaution") || msg.includes("prevent") || msg.includes("safe")) {
        if (lastPredictionData && lastPredictionData.all_disease_risk_percent) {
            const diseases = Object.keys(lastPredictionData.all_disease_risk_percent);
            replyText = `<b>🛡️ Safety Precautions:</b><br>`;
            
            const precList = new Set();
            for (const code of diseases) {
                const friendly = diseaseNameMap[code] || code;
                const info = getDiseasInfo(friendly);
                if (info) {
                    info.precautions.forEach(p => precList.add(p));
                }
            }
            
            replyText += precList.size > 0 
                ? Array.from(precList).slice(0, 8).map(p => `• ${p}`).join("<br>")
                : "No precautions available.";
        } else {
            replyText = "⚠️ Run a prediction first to see precautions.";
        }
    }
    // Cause/Why query
    else if (msg.includes("cause") || msg.includes("why") || msg.includes("spread")) {
        if (lastPredictionData) {
            const highestDisease = lastPredictionData.highest_disease;
            const info = getDiseasInfo(highestDisease);
            if (info) {
                replyText = `<b>🔬 Why does ${highestDisease} spread?</b><br><br>${info.causes}`;
            } else {
                replyText = `❌ No information available for "${highestDisease}".`;
            }
        } else {
            replyText = "⚠️ Run a prediction first.";
        }
    }
    // Doctor consultation query
    else if (msg.includes("doctor") && msg.includes("when")) {
        if (lastPredictionData) {
            const highestDisease = lastPredictionData.highest_disease;
            const info = getDiseasInfo(highestDisease);
            if (info) {
                replyText = `<b>⚕️ When to see a doctor for ${highestDisease}?</b><br><br>${info.whenToSeDoctor}`;
            } else {
                replyText = `❌ No information for "${highestDisease}".`;
            }
        } else {
            replyText = "⚠️ Run a prediction first.";
        }
    }
    // Specific disease inquiry (e.g., "tell me about flu")
    else if (msg.length > 2) {
        let foundDisease = null;
        
        // Check if any disease keyword matches
        for (const [code, friendly] of Object.entries(diseaseNameMap)) {
            if (msg.includes(friendly.toLowerCase()) || msg.includes(code.toLowerCase())) {
                foundDisease = friendly;
                break;
            }
        }
        
        if (foundDisease) {
            const info = getDiseasInfo(foundDisease);
            replyText = formatDiseaseInfo(foundDisease, info);
        } else {
            // Default: show highest risk disease info
            if (lastPredictionData) {
                const highestDisease = lastPredictionData.highest_disease;
                const info = getDiseasInfo(highestDisease);
                replyText = `<b>Current Highest Risk Disease:</b> ${highestDisease}<br><br>${formatDiseaseInfo(highestDisease, info)}`;
            } else {
                replyText = `👋 I'm <b>PeerHealth Assistant</b>. I can help with:<br>
• 🦠 Disease information (ask: "tell me about flu")<br>
• 📋 Symptoms (ask: "what are symptoms?")<br>
• 🛡️ Precautions (ask: "how to stay safe?")<br>
• 🏥 Nearby hospitals (ask: "find hospital")<br>
• ⚕️ When to see doctor (ask: "when doctor?")<br>
<br><small style="color:#666">⚠️ This is not medical advice. Always consult healthcare providers.</small>`;
            }
        }
    }
    // Default help message
    else {
        replyText = `👋 <b>PeerHealth Assistant</b><br>
• 🦠 Disease info<br>
• 📋 Symptoms<br>
• 🛡️ Precautions<br>
• 🏥 Hospitals<br>
<br><small style="color:#666;">⚠️ Not medical advice.</small>`;
    }

    res.json({ reply: replyText, type: replyType });
});

// ---------------- START SERVER ----------------

app.listen(5000, () => {
    console.log("🚀 Node backend running at http://localhost:5000");
});