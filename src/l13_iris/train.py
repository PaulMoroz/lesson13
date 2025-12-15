"""
Training script for Iris classification model.
Trains a RandomForest classifier and saves the model.
"""

import argparse
import os
import pickle
from typing import Optional

import pandas as pd
from sklearn.ensemble import RandomForestClassifier


def train_model(
    train_data: pd.DataFrame,
    n_estimators: int = 100,
    max_depth: Optional[int] = None,
    random_state: int = 42,
) -> RandomForestClassifier:
    """Train a RandomForest classifier on the Iris dataset."""
    X = train_data.drop("target", axis=1)
    y = train_data["target"]
    
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
    )
    model.fit(X, y)
    
    return model


def main():
    parser = argparse.ArgumentParser(description="Train Iris classification model")
    parser.add_argument("--n-estimators", type=int, default=100, help="Number of trees in the forest")
    parser.add_argument("--max-depth", type=int, default=None, help="Maximum depth of the tree")
    parser.add_argument("--random-state", type=int, default=42, help="Random state for reproducibility")
    parser.add_argument("--train-dir", type=str, default="data/processed/train", help="Training data directory")
    parser.add_argument("--model-dir", type=str, default="models", help="Model output directory")
    args = parser.parse_args()
    
    print(f"Training RandomForest with n_estimators={args.n_estimators}, max_depth={args.max_depth}")
    
    # Load training data
    train_path = os.path.join(args.train_dir, "train.csv")
    train_data = pd.read_csv(train_path)
    print(f"Loaded training data: {len(train_data)} samples")
    
    # Train model
    model = train_model(
        train_data,
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        random_state=args.random_state,
    )
    
    # Calculate training accuracy
    X_train = train_data.drop("target", axis=1)
    y_train = train_data["target"]
    train_accuracy = model.score(X_train, y_train)
    print(f"Training accuracy: {train_accuracy:.4f}")
    
    # Save model
    os.makedirs(args.model_dir, exist_ok=True)
    model_path = os.path.join(args.model_dir, "model.pkl")
    with open(model_path, "wb") as f:
        pickle.dump(model, f)
    
    print(f"Model saved to {model_path}")
    
    # Print feature importances
    feature_names = X_train.columns.tolist()
    importances = model.feature_importances_
    print("\nFeature Importances:")
    for name, importance in sorted(zip(feature_names, importances), key=lambda x: x[1], reverse=True):
        print(f"  {name}: {importance:.4f}")


if __name__ == "__main__":
    main()

