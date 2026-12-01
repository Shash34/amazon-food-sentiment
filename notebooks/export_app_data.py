import json
from pathlib import Path

import joblib
import pandas as pd
from scipy.sparse import load_npz
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "notebooks" / "outputs"

FEATURES = {"TF-IDF": "tfidf", "Bag of words": "bow"}

MODELS = {
    "Naive Bayes": "nb",
    "Logistic regression": "lr",
    "Neural network": "nn",
}

train = pd.read_csv(OUTPUTS / "train.csv")["Sentiment"]
test = pd.read_csv(OUTPUTS / "test.csv")["Sentiment"]

summary = []
details = {}

for representation, feature in FEATURES.items():
    matrix = load_npz(OUTPUTS / f"X_test_{feature}.npz")

    if matrix.shape[0] != len(test):
        raise ValueError("Test features and labels do not match.")

    for name, prefix in MODELS.items():
        filename = f"{prefix}_{feature}_model.joblib"
        model = joblib.load(ROOT / "models" / filename)

        if matrix.shape[1] != model.n_features_in_:
            raise ValueError(f"Feature mismatch for {filename}")

        if list(model.classes_) != [0, 1]:
            raise ValueError(f"Unexpected labels in {filename}")

        predicted = model.predict(matrix)

        precision, recall, f1, support = (
            precision_recall_fscore_support(
                test,
                predicted,
                labels=[0, 1],
                zero_division=0,
            )
        )

        summary.append({
            "Model": name,
            "Features": representation,
            "Accuracy": float(accuracy_score(test, predicted)),
            "Macro precision": float(precision.mean()),
            "Macro recall": float(recall.mean()),
            "Macro F1": float(f1.mean()),
            "Negative recall": float(recall[0]),
            "Negative F1": float(f1[0]),
        })

        key = f"{name} / {representation}"

        details[key] = {
            "matrix": confusion_matrix(
                test, predicted, labels=[0, 1]
            ).tolist(),
            "classes": pd.DataFrame({
                "Class": ["Negative", "Positive"],
                "Precision": precision,
                "Recall": recall,
                "F1": f1,
                "Reviews": support,
            }).to_dict("records"),
        }

dataset = []

for split, labels in (("Train", train), ("Test", test)):
    dataset.append({
        "Split": split,
        "Negative": int((labels == 0).sum()),
        "Positive": int((labels == 1).sum()),
        "Negative share": f"{(labels == 0).mean():.1%}",
    })

majority = int(train.mode().iloc[0])

report = {
    "summary": summary,
    "details": details,
    "dataset": dataset,
    "train_count": len(train),
    "test_count": len(test),
    "majority": majority,
    "baseline": float((test == majority).mean()),
}

with (OUTPUTS / "app_metrics.json").open("w") as file:
    json.dump(report, file, indent=4)

print(pd.DataFrame(summary).round(4).to_string(index=False))
print("\nSaved evaluation results to outputs/app_metrics.json")
