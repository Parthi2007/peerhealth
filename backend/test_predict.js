const { exec } = require("child_process");
const path = require("path");

function runPredict(payload, callback) {
    const input = JSON.stringify(payload || {});
    console.log("Sending input:", input);

    const child = exec("python ../ml/predict.py", { timeout: 30000 }, (err, stdout, stderr) => {
        if (err) {
            console.error("EXEC ERROR:", err);
            console.error("STDERR:", stderr);
            return callback(new Error(stderr || err.message || "Prediction failed"));
        }

        console.log("RAW STDOUT length:", stdout.length);
        const fs = require('fs');
        fs.writeFileSync('raw_stdout.txt', stdout);
        fs.writeFileSync('raw_stderr.txt', stderr);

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

runPredict({ temp: 25, month: "feb" }, (err, data) => {
    if (err) console.log("FINAL ERR:", err.message);
    else console.log("FINAL DATA:", JSON.stringify(data, null, 2));
});
