import pandas as pd
import numpy as np
import joblib
import sys
import os

MODEL_PATH          = "lung_cancer_model.pkl"
SCALER_PATH         = "scaler.pkl"
ENCODERS_PATH       = "label_encoders.pkl"
FEATURE_NAMES_PATH  = "feature_names.pkl"
TARGET_ENCODER_PATH = "target_encoder.pkl"


# ─── Load saved artifacts ─────────────────────────────────────────────────────
def load_artifacts():
    for path in [MODEL_PATH, SCALER_PATH, ENCODERS_PATH, FEATURE_NAMES_PATH, TARGET_ENCODER_PATH]:
        if not os.path.exists(path):
            print(f"[ERROR] Missing file: {path}")
            print("        Please run  'python train_model.py'  first.")
            sys.exit(1)

    model          = joblib.load(MODEL_PATH)
    scaler         = joblib.load(SCALER_PATH)
    encoders       = joblib.load(ENCODERS_PATH)
    features       = joblib.load(FEATURE_NAMES_PATH)
    target_encoder = joblib.load(TARGET_ENCODER_PATH)

    print("[INFO] All artifacts loaded successfully.")
    print(f"[INFO] Encoded categorical fields : {list(encoders.keys())}")
    return model, scaler, encoders, features, target_encoder


# ─── Preprocess a single patient dict ────────────────────────────────────────
def preprocess_input(patient_data, encoders, features):
    df = pd.DataFrame([patient_data])

    for col, encoder in encoders.items():
        if col in df.columns:
            val = str(df[col].iloc[0])
            if val not in encoder.classes_:
                match = next((c for c in encoder.classes_ if c.lower() == val.lower()), None)
                if match:
                    val = match
                else:
                    print(f"[WARNING] Unknown value '{val}' for '{col}'. Using '{encoder.classes_[0]}'.")
                    val = encoder.classes_[0]
            df[col] = encoder.transform([val])

    for f in features:
        if f not in df.columns:
            df[f] = 0

    # Ensure all columns are numeric
    for col in features:
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)

    return df[features]


# ─── Predict ──────────────────────────────────────────────────────────────────
def predict(model, scaler, encoders, features, target_encoder, patient_data):
    X    = preprocess_input(patient_data, encoders, features)
    X_sc = scaler.transform(X)
    pred = model.predict(X_sc)[0]

    prob_text = ""
    if hasattr(model, "predict_proba"):
        proba     = model.predict_proba(X_sc)[0]
        prob_text = f"  (confidence: {max(proba)*100:.1f}%)"

    try:
        label = target_encoder.inverse_transform([int(pred)])[0]
    except Exception:
        label = str(pred)

    print("\n" + "=" * 45)
    print(f"  PREDICTION  :  {label}{prob_text}")
    print("=" * 45)
    return label


# ─── Input helpers ────────────────────────────────────────────────────────────
def ask_categorical(prompt, encoders, col):
    """For columns that were label-encoded — show valid values."""
    encoder     = encoders[col]
    valid       = list(encoder.classes_)
    valid_lower = [v.lower() for v in valid]

    print(f"\n  {prompt}")
    print(f"  Valid values : {valid}")

    while True:
        raw = input("  Your input   : ").strip()
        if raw.lower() in valid_lower:
            return valid[valid_lower.index(raw.lower())]
        print(f"  [!] '{raw}' is not valid. Please choose from the list above.")


def ask_binary(prompt):
    """For 0/1 integer columns — ask Yes/No and convert."""
    print(f"\n  {prompt}")
    print(f"  Valid values : ['No', 'Yes']  (or type 0 / 1)")
    while True:
        raw = input("  Your input   : ").strip().lower()
        if raw in ("yes", "1"):
            return 1
        elif raw in ("no", "0"):
            return 0
        print("  [!] Please enter Yes or No.")


def ask_numeric(prompt, hint, cast):
    """Ask for a numeric value with an example hint."""
    print(f"\n  {prompt}")
    print(f"  Hint         : {hint}")
    while True:
        try:
            return cast(input("  Your input   : ").strip())
        except ValueError:
            print("  [!] Please enter a valid number.")


# ─── Interactive mode ─────────────────────────────────────────────────────────
def interactive_mode(model, scaler, encoders, features, target_encoder):
    print("\n" + "=" * 50)
    print("  Lung Cancer Survival Predictor")
    print("=" * 50)
    print("Fill in the patient details below.\n")

    data = {}

    # ── Numeric fields ─────────────────────────────────────────────────────
    data["age"]               = ask_numeric(
        "Age", "e.g. 45  (whole number)", int)

    data["bmi"]               = ask_numeric(
        "BMI",
        "e.g. 22.5  (Underweight <18.5 | Normal 18.5-24.9 | Overweight 25-29.9 | Obese >30)",
        float)

    data["cholesterol_level"] = ask_numeric(
        "Cholesterol Level",
        "e.g. 180.0  (Normal <200 | Borderline 200-239 | High >=240)",
        float)

    data["treatment_duration"] = ask_numeric(
        "Treatment Duration (days)",
        "e.g. 90  (number of days between diagnosis and end of treatment)",
        int)

    # ── Categorical fields (label-encoded) ────────────────────────────────
    data["gender"]         = ask_categorical("Gender",         encoders, "gender")
    data["country"]        = ask_categorical("Country",        encoders, "country")
    data["cancer_stage"]   = ask_categorical("Cancer Stage",   encoders, "cancer_stage")
    data["family_history"] = ask_categorical("Family History", encoders, "family_history")
    data["smoking_status"] = ask_categorical("Smoking Status", encoders, "smoking_status")
    data["treatment_type"] = ask_categorical("Treatment Type", encoders, "treatment_type")

    # ── Binary Yes/No fields (stored as 0/1, NOT in encoders) ─────────────
    data["hypertension"] = ask_binary("Hypertension (do you have high blood pressure?)")
    data["asthma"]       = ask_binary("Asthma")
    data["cirrhosis"]    = ask_binary("Cirrhosis (liver disease?)")
    data["other_cancer"] = ask_binary("Other Cancer (any other cancer diagnosis?)")

    predict(model, scaler, encoders, features, target_encoder, data)

    print("\nRun the script again to predict another patient.")


# ─── Batch prediction mode ────────────────────────────────────────────────────
def batch_prediction(model, scaler, encoders, features, target_encoder, filepath):
    if not os.path.exists(filepath):
        print(f"[ERROR] File not found: {filepath}")
        sys.exit(1)

    df    = pd.read_csv(filepath)
    preds = []

    print(f"[INFO] Running batch prediction on {len(df)} records ...")

    for _, row in df.iterrows():
        X    = preprocess_input(row.to_dict(), encoders, features)
        X_sc = scaler.transform(X)
        pred = model.predict(X_sc)[0]
        try:
            label = target_encoder.inverse_transform([int(pred)])[0]
        except Exception:
            label = str(pred)
        preds.append(label)

    df["prediction"] = preds
    out_file = "predictions.csv"
    df.to_csv(out_file, index=False)
    print(f"[INFO] Done! Results saved to: {out_file}")
    print("\n[INFO] Prediction summary:")
    print(df["prediction"].value_counts().to_string())


# ─── Entry point ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    model, scaler, encoders, features, target_encoder = load_artifacts()

    if len(sys.argv) > 1:
        batch_prediction(model, scaler, encoders, features, target_encoder, sys.argv[1])
    else:
        interactive_mode(model, scaler, encoders, features, target_encoder)