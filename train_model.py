"""
train_model.py

Trains Linear Regression, Decision Tree, and Random Forest models on the
actual CarDekho dataset and saves the best-performing pipeline.
"""

import os
import json

from utils.preprocessing import (
    load_dataset,
    clean_dataset,
    train_models,
    save_model,
    get_feature_importance
)


DATASET_PATH = os.path.join("dataset", "car_details.csv")
MODEL_PATH = os.path.join("models", "car_price_model.pkl")
RESULTS_PATH = os.path.join("models", "model_results.json")


def main():
    print("Loading dataset...")
    raw_df = load_dataset(DATASET_PATH)

    print(f"Raw dataset shape: {raw_df.shape}")
    print(f"Detected columns: {list(raw_df.columns)}")

    print("Cleaning dataset and engineering features...")
    df = clean_dataset(raw_df)
    print(f"Dataset shape after cleaning: {df.shape}")

    print("Training models...")
    results, best_model, best_model_name, metadata, X_train, X_test, y_train, y_test = train_models(df)

    print("\nModel comparison:")
    print(results.to_string(index=False))

    print(f"\nBest model selected: {best_model_name}")

    print("Saving trained model pipeline...")
    save_model(best_model, MODEL_PATH)

    feature_importance = get_feature_importance(best_model, metadata["feature_columns"])

    output = {
        "model_comparison": results.to_dict(orient="records"),
        "best_model": best_model_name,
        "metadata": metadata,
        "feature_importance": feature_importance.to_dict(orient="records")
    }

    with open(RESULTS_PATH, "w", encoding="utf-8") as file:
        json.dump(output, file, indent=4)

    print(f"Model saved to: {MODEL_PATH}")
    print(f"Evaluation results saved to: {RESULTS_PATH}")


if __name__ == "__main__":
    main()
