import json
import pickle
import pandas as pd
from sklearn.metrics import accuracy_score

MODEL_PATH = "/opt/ml/processing/model/model.pkl"
TEST_PATH = "/opt/ml/processing/data/test/test.csv"
OUTPUT_PATH = "/opt/ml/processing/output/metrics.json"

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

df = pd.read_csv(TEST_PATH)
X = df.drop("target", axis=1)
y = df["target"]

accuracy = accuracy_score(y, model.predict(X))

metrics = {
    "classification_metrics": {
        "accuracy": {
            "value": accuracy
        }
    }
}

with open(OUTPUT_PATH, "w") as f:
    json.dump(metrics, f)

print(f"Test accuracy: {accuracy:.4f}")
