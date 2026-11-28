import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_SEED = 42
TARGET_COL = "plan_change"
ID_COL = "customer_id"
CAT_COLS = ["current_plan", "contract_type", "city"]


def print_versions() -> None:
    print("=== Library Versions ===")
    print(f"pandas:       {pd.__version__}")
    print(f"numpy:        {np.__version__}")
    print(f"scikit-learn: {sklearn.__version__}")
    print(f"joblib:       {joblib.__version__}")
    print("========================\n")


def clean_text_cols(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    for c in cols:
        if c in out.columns:
            out[c] = out[c].astype(str).str.strip().str.lower()
            out.loc[out[c].isin(["nan", "none", ""]), c] = np.nan
    return out


def main() -> None:
    print_versions()

    raw_df = pd.read_csv("customers_plans.csv")
    before_rows = len(raw_df)
    df = raw_df.drop_duplicates().copy()
    after_rows = len(df)
    print(f"Deduplication: {before_rows} -> {after_rows} rows (removed {before_rows - after_rows} duplicates).")

    df = clean_text_cols(df, CAT_COLS)
    df[TARGET_COL] = df[TARGET_COL].astype(str).str.strip().str.lower()

    # Keep only features that do not depend on post-outcome / train-only columns
    excluded_cols = {ID_COL, TARGET_COL, "retention_offer_sent"}
    feature_cols = [c for c in df.columns if c not in excluded_cols]

    num_cols = [c for c in feature_cols if c not in CAT_COLS and pd.api.types.is_numeric_dtype(df[c])]
    cat_cols = [c for c in feature_cols if c in CAT_COLS]

    X = df[feature_cols].copy()
    y = df[TARGET_COL].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=RANDOM_SEED,
    )

    pre_linear = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]),
                num_cols,
            ),
            (
                "cat",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore")),
                ]),
                cat_cols,
            ),
        ]
    )

    pre_tree = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                ]),
                num_cols,
            ),
            (
                "cat",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore")),
                ]),
                cat_cols,
            ),
        ]
    )

    candidates = {
        "LogisticRegression (balanced)": Pipeline([
            ("pre", pre_linear),
            (
                "clf",
                LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced",
                    random_state=RANDOM_SEED,
                ),
            ),
        ]),
        "RandomForest (balanced)": Pipeline([
            ("pre", pre_tree),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=300,
                    max_depth=12,
                    min_samples_leaf=5,
                    class_weight="balanced",
                    random_state=RANDOM_SEED,
                    n_jobs=-1,
                ),
            ),
        ]),
    }

    best_name = None
    best_pipe = None
    best_macro_f1 = -1.0
    best_preds = None
    best_labels = None

    for name, pipe in candidates.items():
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        acc = accuracy_score(y_test, preds)
        macro_f1 = f1_score(y_test, preds, average="macro")
        labels = sorted(y.unique())
        cm = confusion_matrix(y_test, preds, labels=labels)

        print(f"\n==================== {name} ====================")
        print(f"Accuracy: {acc:.4f} | Macro-F1: {macro_f1:.4f}")
        print("\nClassification Report (precision, recall, f1-score per class):")
        print(classification_report(y_test, preds, labels=labels, digits=4))
        print(f"Confusion Matrix (rows=true, cols=pred) {labels}:")
        print(cm)

        if macro_f1 > best_macro_f1:
            best_macro_f1 = macro_f1
            best_name = name
            best_pipe = pipe
            best_preds = preds
            best_labels = labels

    print(f"\nSelected best model by Macro-F1: {best_name} (Macro-F1 = {best_macro_f1:.4f})")

    # Save confusion matrix chart of selected model on test split
    cm_best = confusion_matrix(y_test, best_preds, labels=best_labels)
    fig, ax = plt.subplots(figsize=(6.5, 5.2))
    im = ax.imshow(cm_best, cmap="Blues")
    ax.figure.colorbar(im, ax=ax)
    ax.set_xticks(np.arange(len(best_labels)))
    ax.set_yticks(np.arange(len(best_labels)))
    ax.set_xticklabels(best_labels)
    ax.set_yticklabels(best_labels)
    ax.set_xlabel("Predicted Plan Change")
    ax.set_ylabel("Actual Plan Change")
    ax.set_title(f"Confusion Matrix - {best_name}")

    thresh = cm_best.max() / 2.0
    for i in range(cm_best.shape[0]):
        for j in range(cm_best.shape[1]):
            ax.text(
                j,
                i,
                format(cm_best[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm_best[i, j] > thresh else "black",
            )

    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150)
    plt.close()
    print("Saved confusion_matrix.png")

    # Fit selected pipeline on full cleaned dataset and save artifact
    best_pipe.fit(X, y)
    artifact = {
        "pipeline": best_pipe,
        "feature_cols": feature_cols,
        "cat_cols": cat_cols,
        "model_name": best_name,
        "classes": list(best_pipe.classes_),
    }
    joblib.dump(artifact, "model.joblib")
    print("Saved model.joblib")


if __name__ == "__main__":
    main()
