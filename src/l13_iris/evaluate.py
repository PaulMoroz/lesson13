"""
Evaluation script for Iris classification model.
Loads the trained model and evaluates it on the test set.
"""

import argparse
import json
import os
import pickle
import tarfile

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score


def extract_model_tarball(model_dir: str) -> None:
    """Extract model.tar.gz if it exists (SageMaker training output format)."""
    tarball_path = os.path.join(model_dir, "model.tar.gz")
    if os.path.exists(tarball_path):
        print(f"Extracting model tarball: {tarball_path}")
        with tarfile.open(tarball_path, "r:gz") as tar:
            tar.extractall(path=model_dir)
        print(f"Extracted contents: {os.listdir(model_dir)}")


def evaluate_model(model, test_data: pd.DataFrame) -> dict:
    """Evaluate the model on test data and return metrics."""
    X_test = test_data.drop("target", axis=1)
    y_test = test_data["target"]
    
    y_pred = model.predict(X_test)
    
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision_macro": precision_score(y_test, y_pred, average="macro"),
        "recall_macro": recall_score(y_test, y_pred, average="macro"),
        "f1_macro": f1_score(y_test, y_pred, average="macro"),
    }
    
    return metrics, y_test, y_pred


def main():
    parser = argparse.ArgumentParser(description="Evaluate Iris classification model")
    parser.add_argument("--model-dir", type=str, default="models", help="Model directory")
    parser.add_argument("--test-dir", type=str, default="data/processed/test", help="Test data directory")
    parser.add_argument("--output-dir", type=str, default="data/processed/evaluation", help="Output directory")
    args = parser.parse_args()
    
    print("Evaluating Iris classification model")
    
    # Extract model tarball if present (SageMaker training output)
    extract_model_tarball(args.model_dir)
    
    # Load model
    model_path = os.path.join(args.model_dir, "model.pkl")
    with open(model_path, "rb") as f:
        model = pickle.load(f)
    print(f"Loaded model from {model_path}")
    
    # Load test data
    test_path = os.path.join(args.test_dir, "test.csv")
    test_data = pd.read_csv(test_path)
    print(f"Loaded test data: {len(test_data)} samples")
    
    # Evaluate model
    metrics, y_test, y_pred = evaluate_model(model, test_data)
    
    print("\nEvaluation Metrics:")
    for metric_name, metric_value in metrics.items():
        print(f"  {metric_name}: {metric_value:.4f}")
    
    print("\nClassification Report:")
    target_names = ["setosa", "versicolor", "virginica"]
    print(classification_report(y_test, y_pred, target_names=target_names))
    
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    
    # Save evaluation results
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Save metrics as JSON
    metrics_path = os.path.join(args.output_dir, "evaluation.json")
    with open(metrics_path, "w") as f:
        json.dump({"metrics": metrics}, f, indent=2)
    print(f"\nMetrics saved to {metrics_path}")
    
    # Save classification report
    report = classification_report(y_test, y_pred, target_names=target_names, output_dict=True)
    report_path = os.path.join(args.output_dir, "classification_report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"Classification report saved to {report_path}")


if __name__ == "__main__":
    main()

