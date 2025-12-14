import json
import numpy as np
import pandas as pd
from flask import Flask, render_template, request
import joblib

app = Flask(__name__)

# ========= Load artifacts =========
kmeans = joblib.load("models/kmeans.pkl")
scaler = joblib.load("models/scaler.pkl")
pca = joblib.load("models/pca.pkl")

with open("models/meta.json", "r") as f:
    meta = json.load(f)

feature_cols = meta["feature_cols"]
optimal_k = meta["optimal_k"]

cluster_profile = pd.read_csv("models/cluster_profile.csv", index_col=0)

# ========= Helper: encode sex =========
def encode_sex(sex_str: str) -> float:
    if sex_str is None:
        return 0.5
    s = str(sex_str).strip().lower()
    if s == "male":
        return 1.0
    if s == "female":
        return 0.0
    return 0.5  # unknown

# ========= Helper: make cluster nicknames (simple, explainable) =========
def build_cluster_labels(profile_df: pd.DataFrame):
    labels = {}
    needed = {"culmen_length_mm", "culmen_depth_mm", "flipper_length_mm", "body_mass_g"}
    if not needed.issubset(set(profile_df.columns)):
        for c in profile_df.index:
            labels[int(c)] = f"Cluster {c}"
        return labels

    mass = profile_df["body_mass_g"]
    flip = profile_df["flipper_length_mm"]
    cul_len = profile_df["culmen_length_mm"]
    cul_dep = profile_df["culmen_depth_mm"]

    for idx in profile_df.index:
        i = int(idx)
        parts = []

        # Berat badan
        if mass[idx] == mass.max():
            parts.append("Berat Terbesar")
        elif mass[idx] == mass.min():
            parts.append("Berat Ringan")
        else:
            parts.append("Berat Sedang")

        # Panjang sirip
        if flip[idx] == flip.max():
            parts.append("Sirip Terpanjang")
        elif flip[idx] == flip.min():
            parts.append("Sirip Pendek")
        else:
            parts.append("Sirip Sedang")

        # Karakteristik paruh
        if cul_len[idx] == cul_len.max():
            parts.append("Paruh Terpanjang")
        if cul_dep[idx] == cul_dep.max():
            parts.append("Paruh Terdalam")

        labels[i] = " / ".join(parts)

    return labels

cluster_labels = build_cluster_labels(cluster_profile)
print("DEBUG LABELS:", cluster_labels)

# ========= Helper: brief interpretation for predicted cluster =========
def cluster_insight(cluster_id: int) -> str:
    row = cluster_profile.loc[cluster_id]

    sex_val = row.get("sex_num", np.nan)
    if np.isnan(sex_val):
        sex_desc = "campuran (jantan/betina)"
    else:
        sex_desc = "dominan jantan" if sex_val > 0.7 else ("dominan betina" if sex_val < 0.3 else "campuran (jantan/betina)")

    return (
        f"Profil singkat: panjang paruh≈{row['culmen_length_mm']:.2f} mm, "
        f"kedalaman paruh≈{row['culmen_depth_mm']:.2f} mm, "
        f"panjang sirip≈{row['flipper_length_mm']:.2f} mm, "
        f"berat badan≈{row['body_mass_g']:.2f} g, "
        f"jenis kelamin≈{sex_desc}."
    )


# ========= Routes =========
@app.route("/", methods=["GET"])
def index():
    table_html = cluster_profile.round(2).to_html(classes="table", border=0)
    return render_template(
        "index.html",
        optimal_k=optimal_k,
        cluster_labels=cluster_labels,
        table_html=table_html,
        result=None,
        error=None
    )

@app.route("/predict", methods=["POST"])
def predict():
    try:
        culmen_length = float(request.form.get("culmen_length_mm"))
        culmen_depth = float(request.form.get("culmen_depth_mm"))
        flipper_length = float(request.form.get("flipper_length_mm"))
        body_mass = float(request.form.get("body_mass_g"))
        sex_num = encode_sex(request.form.get("sex"))

        # Build input row using same feature order
        x = pd.DataFrame([{
            "culmen_length_mm": culmen_length,
            "culmen_depth_mm": culmen_depth,
            "flipper_length_mm": flipper_length,
            "body_mass_g": body_mass,
            "sex_num": sex_num
        }])

        x = x[feature_cols]  # strict order
        x_scaled = scaler.transform(x)

        cluster_id = int(kmeans.predict(x_scaled)[0])
        xy = pca.transform(x_scaled)[0]

        table_html = cluster_profile.round(2).to_html(classes="table", border=0)

        result = {
            "cluster_id": cluster_id,
            "cluster_name": cluster_labels.get(cluster_id, f"Cluster {cluster_id}"),
            "pca_x": float(xy[0]),
            "pca_y": float(xy[1]),
            "insight": cluster_insight(cluster_id)
        }

        return render_template(
            "index.html",
            optimal_k=optimal_k,
            cluster_labels=cluster_labels,
            table_html=table_html,
            result=result,
            error=None
        )

    except Exception as e:
        table_html = cluster_profile.round(2).to_html(classes="table", border=0)
        return render_template(
            "index.html",
            optimal_k=optimal_k,
            cluster_labels=cluster_labels,
            table_html=table_html,
            result=None,
            error=f"Input tidak valid / terjadi error: {e}"
        )

if __name__ == "__main__":
    app.run(debug=True)
