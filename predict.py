import argparse
import joblib
import numpy as np
import pandas as pd

CAT_COLS_DEFAULT = ["current_plan", "contract_type", "city"]


def clean_text_cols(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    for c in cols:
        if c in out.columns:
            out[c] = out[c].astype(str).str.strip().str.lower()
            out.loc[out[c].isin(["nan", "none", ""]), c] = np.nan
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Predict next-month plan_change and class probabilities for new customers."
    )
    parser.add_argument("input_csv", help="Path to input CSV with new customer rows (e.g., nuevos.csv)")
    parser.add_argument("output_csv", help="Path to output CSV to write predictions (e.g., salida.csv)")
    parser.add_argument("--model", default="model.joblib", help="Path to trained model artifact (default: model.joblib)")
    args = parser.parse_args()

    artifact = joblib.load(args.model)
    pipeline = artifact["pipeline"]
    feature_cols = artifact["feature_cols"]
    cat_cols = artifact.get("cat_cols", CAT_COLS_DEFAULT)
    classes = list(artifact.get("classes", pipeline.classes_))

    df_in = pd.read_csv(args.input_csv)
    df_clean = clean_text_cols(df_in, cat_cols)

    # Ensure every expected feature column exists even if absent in new input
    for col in feature_cols:
        if col not in df_clean.columns:
            df_clean[col] = np.nan

    X_new = df_clean[feature_cols].copy()

    # Coerce numeric columns safely while preserving NaNs
    for col in X_new.columns:
        if col not in cat_cols:
            X_new[col] = pd.to_numeric(X_new[col], errors="coerce")

    preds = pipeline.predict(X_new)
    probs = pipeline.predict_proba(X_new)

    out_df = pd.DataFrame()
    if "customer_id" in df_in.columns:
        out_df["customer_id"] = df_in["customer_id"]
    else:
        out_df["customer_id"] = np.arange(len(df_in))

    out_df["predicted_change"] = preds

    # Map probabilities explicitly according to pipeline.classes_
    clf_classes = list(pipeline.classes_)
    ordered_classes = [c for c in ["stay", "upgrade", "downgrade"] if c in clf_classes] + [
        c for c in clf_classes if c not in ["stay", "upgrade", "downgrade"]
    ]
    for cls in ordered_classes:
        idx = clf_classes.index(cls)
        out_df[f"prob_{cls}"] = np.round(probs[:, idx], 6)

    out_df.to_csv(args.output_csv, index=False)
    print(f"Saved {len(out_df)} predictions to {args.output_csv} using {artifact.get('model_name', 'model')}.")


if __name__ == "__main__":
    main()