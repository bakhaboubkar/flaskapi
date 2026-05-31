"""
backend_api.py — API Flask pour servir le modèle Pyrenn (.csv)
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import joblib

# --- Correction de compatibilité NumPy 2.0 ---
if not hasattr(np, 'int'):
    np.int = int
if not hasattr(np, 'float'):
    np.float = float
if not hasattr(np, 'bool'):
    np.bool = bool
if not hasattr(np, 'complex'):
    np.complex = complex
# ---------------------------------------------

import pyrenn as pr

app = Flask(__name__)
CORS(app)

print("Chargement du modèle Pyrenn...")
MODEL_OK  = False
MODEL_ERR = ""
net       = None
scaler_X  = None
scaler_y  = None

try:
    net      = pr.loadNN("ann_regression_model_pyrenn.csv")
    scaler_X = joblib.load("scaler_X.pkl")
    scaler_y = joblib.load("scaler_y.pkl")
    MODEL_OK = True
    print("✓ Modèle Pyrenn chargé avec succès")

except Exception as e:
    MODEL_ERR = str(e)
    print(f"✗ Erreur : {e}")


def pyrenn_predict(r: float, v: float) -> float:
    """Propagation avant via pr.NNOut (identique à l'interface Tkinter)."""
    x_raw    = np.array([[r, v]])
    x_scaled = scaler_X.transform(x_raw)

    # Pyrenn exige colonnes : (n_features, n_samples)
    P_new    = x_scaled.T

    y_scaled = pr.NNOut(P_new, net)
    y_pred   = scaler_y.inverse_transform(y_scaled.reshape(-1, 1))
    return float(y_pred[0, 0])


@app.route("/predict", methods=["POST"])
def predict():
    if not MODEL_OK:
        return jsonify({"error": f"Modèle non disponible : {MODEL_ERR}"}), 503

    data = request.get_json(force=True)
    if not data or "R" not in data or "V" not in data:
        return jsonify({"error": "Paramètres manquants : R et V sont requis"}), 400

    try:
        r = float(data["R"])
        v = float(data["V"])
    except (ValueError, TypeError):
        return jsonify({"error": "R et V doivent être des nombres"}), 400

    try:
        fc = pyrenn_predict(r, v)

        CLASSES = [
            (0,   16,  "C16/20", "Très faible"),
            (16,  20,  "C20/25", "Faible"),
            (20,  25,  "C25/30", "Ordinaire"),
            (25,  30,  "C30/37", "Résistant"),
            (30, 999,  "C35/45", "Haute perf."),
        ]
        classe = CLASSES[-1]
        for lo, hi, c, e in CLASSES:
            if lo <= fc < hi:
                classe = (lo, hi, c, e)
                break

        return jsonify({
            "fc":    round(fc, 3),
            "class": classe[2],
            "eval":  classe[3],
        })

    except Exception as ex:
        return jsonify({"error": str(ex)}), 500


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok" if MODEL_OK else "model_error",
        "model":  "pyrenn_csv",
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)