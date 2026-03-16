import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import warnings

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import LinearSVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, classification_report, confusion_matrix
)

try:
    from imblearn.over_sampling import SMOTE
    SMOTE_AVAILABLE = True
except ImportError:
    SMOTE_AVAILABLE = False
    print("[WARNING] imbalanced-learn not installed. SMOTE will be skipped.")
    print("          Install it with: pip install imbalanced-learn\n")

warnings.filterwarnings("ignore")

# ─── Paths ────────────────────────────────────────────────────────────────────
DATASET_PATH      = "lung_cancer_data.csv"
MODEL_PATH        = "lung_cancer_model.pkl"
SCALER_PATH       = "scaler.pkl"
ENCODERS_PATH     = "label_encoders.pkl"
FEATURE_NAMES_PATH= "feature_names.pkl"
TARGET_ENCODER_PATH = "target_encoder.pkl"


print("=" * 60)
print("  Lung Cancer Survival Prediction - Training")
print("=" * 60)


# ─── 1. Load ──────────────────────────────────────────────────────────────────
def load_dataset():
    df = pd.read_csv(DATASET_PATH)
    print(f"\n[INFO] Dataset loaded  |  Rows: {df.shape[0]}  |  Columns: {df.shape[1]}")
    print("[INFO] Columns:", list(df.columns))
    return df


# ─── 2. Preprocess ───────────────────────────────────────────────────────────
def preprocess_data(df):
    df = df.copy()

    # Drop id column if present
    if 'id' in df.columns:
        df.drop('id', axis=1, inplace=True)

    # Create treatment_duration from date columns
    if 'diagnosis_date' in df.columns and 'end_treatment_date' in df.columns:
        df['diagnosis_date']     = pd.to_datetime(df['diagnosis_date'],     errors='coerce')
        df['end_treatment_date'] = pd.to_datetime(df['end_treatment_date'], errors='coerce')
        df['treatment_duration'] = (df['end_treatment_date'] - df['diagnosis_date']).dt.days
        df.drop(['diagnosis_date', 'end_treatment_date'], axis=1, inplace=True)

    # Fill missing numeric values with median
    num_cols = df.select_dtypes(include=['int64', 'float64']).columns
    for col in num_cols:
        df[col].fillna(df[col].median(), inplace=True)

    # Fill missing categorical values with mode
    cat_cols = df.select_dtypes(include=['object']).columns
    for col in cat_cols:
        df[col].fillna(df[col].mode()[0], inplace=True)

    print(f"[INFO] Preprocessing done  |  Final shape: {df.shape}")
    return df


# ─── 3. Encode ───────────────────────────────────────────────────────────────
def encode_features(df):
    df = df.copy()

    label_encoders  = {}
    target_encoder  = LabelEncoder()

    # Encode target
    if df['survived'].dtype == object:
        df['survived'] = target_encoder.fit_transform(df['survived'])
    else:
        # If already numeric, still fit the encoder for inverse_transform later
        df['survived'] = df['survived'].astype(int)
        target_encoder.fit(df['survived'])

    # Encode categorical features
    cat_cols = df.select_dtypes(include=['object']).columns
    for col in cat_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        label_encoders[col] = le

    print(f"[INFO] Encoded {len(cat_cols)} categorical columns")
    return df, label_encoders, target_encoder


# ─── 4. Split & Scale ─────────────────────────────────────────────────────────
def split_scale(df):
    X = df.drop("survived", axis=1)
    y = df["survived"]
    feature_names = X.columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    print(f"[INFO] Train size: {len(X_train)}  |  Test size: {len(X_test)}")
    return X_train, X_test, y_train, y_test, scaler, feature_names


# ─── 5. Balance (SMOTE) ───────────────────────────────────────────────────────
def balance_data(X_train, y_train):
    if not SMOTE_AVAILABLE:
        print("[INFO] Skipping SMOTE (not installed)")
        return X_train, y_train

    smote = SMOTE(random_state=42)
    X_res, y_res = smote.fit_resample(X_train, y_train)
    print(f"[INFO] After SMOTE — class distribution: {np.bincount(y_res)}")
    return X_res, y_res


# ─── 6. Train ─────────────────────────────────────────────────────────────────
def train_models(X_train, y_train):
    models = {}

    classifiers = {
        "Logistic Regression":  LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest":        RandomForestClassifier(n_estimators=100, max_depth=10,
                                                       random_state=42, n_jobs=-1),
        "Gradient Boosting":    GradientBoostingClassifier(n_estimators=100,
                                                           random_state=42),
        "SVM (LinearSVC)":      LinearSVC(max_iter=5000, random_state=42),
        "KNN":                  KNeighborsClassifier(n_neighbors=5),
    }

    for name, clf in classifiers.items():
        print(f"[INFO] Training {name} ...")
        clf.fit(X_train, y_train)
        models[name] = clf

    return models


# ─── 7. Evaluate ──────────────────────────────────────────────────────────────
def evaluate_models(models, X_test, y_test):
    results = []

    for name, model in models.items():
        preds = model.predict(X_test)
        results.append({
            "Model":     name,
            "Accuracy":  round(accuracy_score(y_test, preds),  4),
            "Precision": round(precision_score(y_test, preds, zero_division=0), 4),
            "Recall":    round(recall_score(y_test, preds, zero_division=0),    4),
            "F1":        round(f1_score(y_test, preds, zero_division=0),        4),
        })

    results_df = pd.DataFrame(results).sort_values("F1", ascending=False)
    print("\n" + "=" * 60)
    print("  Model Comparison")
    print("=" * 60)
    print(results_df.to_string(index=False))

    best_name = results_df.iloc[0]["Model"]
    print(f"\n[INFO] Best model: {best_name}  (F1 = {results_df.iloc[0]['F1']})")

    # Detailed report for best model
    best_preds = models[best_name].predict(X_test)
    print(f"\n[INFO] Classification Report — {best_name}")
    print(classification_report(y_test, best_preds, zero_division=0))

    return best_name


# ─── 8. Save ──────────────────────────────────────────────────────────────────
def save_artifacts(best_model_name, models, scaler, encoders, features, target_encoder):
    joblib.dump(models[best_model_name], MODEL_PATH)
    joblib.dump(scaler,          SCALER_PATH)
    joblib.dump(encoders,        ENCODERS_PATH)
    joblib.dump(features,        FEATURE_NAMES_PATH)
    joblib.dump(target_encoder,  TARGET_ENCODER_PATH)

    print("\n[INFO] All artifacts saved:")
    print(f"       Model        -> {MODEL_PATH}")
    print(f"       Scaler       -> {SCALER_PATH}")
    print(f"       Encoders     -> {ENCODERS_PATH}")
    print(f"       Feature list -> {FEATURE_NAMES_PATH}")
    print(f"       Target enc.  -> {TARGET_ENCODER_PATH}")


# ─── Main ─────────────────────────────────────────────────────────────────────
def main():
    df                              = load_dataset()
    df                              = preprocess_data(df)
    df, encoders, target_encoder    = encode_features(df)
    X_train, X_test, y_train, y_test, scaler, features = split_scale(df)
    X_train, y_train                = balance_data(X_train, y_train)
    models                          = train_models(X_train, y_train)
    best_model                      = evaluate_models(models, X_test, y_test)
    save_artifacts(best_model, models, scaler, encoders, features, target_encoder)

    print("\n" + "=" * 60)
    print("  Training Complete!")
    print("=" * 60)
    print("Next step -> run:  python predict_survival.py")


if __name__ == "__main__":
    main()