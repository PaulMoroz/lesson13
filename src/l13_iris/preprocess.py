"""
Preprocessing script for Iris dataset.
Loads the Iris dataset, splits it into train/test sets, and saves the processed data.
"""

import argparse
import os
from typing import Tuple

import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split


def preprocess(test_size: float = 0.2, random_state: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load and preprocess the Iris dataset."""
    iris = load_iris()
    
    df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
    df["target"] = iris.target
    
    train_df, test_df = train_test_split(
        df, test_size=test_size, random_state=random_state, stratify=df["target"]
    )
    
    return train_df, test_df


def main():
    parser = argparse.ArgumentParser(description="Preprocess Iris dataset")
    parser.add_argument("--test-size", type=float, default=0.2, help="Test set size ratio")
    parser.add_argument("--random-state", type=int, default=42, help="Random state for reproducibility")
    parser.add_argument("--output-dir", type=str, default="data/processed", help="Output directory")
    args = parser.parse_args()
    
    print(f"Preprocessing Iris dataset with test_size={args.test_size}, random_state={args.random_state}")
    
    train_df, test_df = preprocess(test_size=args.test_size, random_state=args.random_state)
    
    # Create output directories
    train_output_dir = os.path.join(args.output_dir, "train")
    test_output_dir = os.path.join(args.output_dir, "test")
    os.makedirs(train_output_dir, exist_ok=True)
    os.makedirs(test_output_dir, exist_ok=True)
    
    # Save processed data
    train_path = os.path.join(train_output_dir, "train.csv")
    test_path = os.path.join(test_output_dir, "test.csv")
    
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)
    
    print(f"Train data saved to {train_path} ({len(train_df)} samples)")
    print(f"Test data saved to {test_path} ({len(test_df)} samples)")
    print(f"Features: {list(train_df.columns[:-1])}")
    print(f"Target classes: {sorted(train_df['target'].unique())}")


if __name__ == "__main__":
    main()

