from scipy.sparse import load_npz
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             log_loss, classification_report, confusion_matrix)
import matplotlib.pyplot as plt
import pandas as pd
import joblib
import numpy as np
import copy
import os
import time

os.makedirs('../models', exist_ok=True)

# Features (sparse matrices from feature_engineering.py)
X_train_bow = load_npz('outputs/X_train_bow.npz')
X_test_bow = load_npz('outputs/X_test_bow.npz')

X_train_tfidf = load_npz('outputs/X_train_tfidf.npz')
X_test_tfidf = load_npz('outputs/X_test_tfidf.npz')

# Labels (Sentiment column from the CSVs)
y_train = pd.read_csv('outputs/train.csv')['Sentiment']
y_test = pd.read_csv('outputs/test.csv')['Sentiment']
test_df = pd.read_csv('outputs/test.csv')

# Settings to fight overfitting and class imbalance
HIDDEN_NEURONS = 64     # smaller hidden layer = less room to memorize training data
ALPHA = 1e-3            # L2 penalty on big weights (10x stronger than before)
NEG_RATIO = 0.5         # oversample negatives until there is 1 negative per 2 positives


def train_network(X_train, max_epochs=20, patience=3):
    # Hold out 10% of the training data as a validation set to watch for overfitting.
    # The test set is not touched until the end.
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=0.1, random_state=42, stratify=y_train
    )

    # Only ~15% of reviews are negative, so the model sees few of them and misses many.
    # Fix: copy random negative reviews (training portion only, never val/test) so the
    # network sees them more often.
    rng = np.random.default_rng(42)
    neg_idx = np.where(y_tr.to_numpy() == 0)[0]
    pos_count = (y_tr == 1).sum()
    extra = rng.choice(neg_idx, size=max(0, int(pos_count * NEG_RATIO) - len(neg_idx)), replace=True)
    keep = np.concatenate([np.arange(len(y_tr)), extra])
    X_fit, y_fit = X_tr[keep], y_tr.to_numpy()[keep]
    print(f'Training rows after oversampling: {len(y_fit)} ({(y_fit == 0).sum()} negative)')

    # Feedforward network: 10,000 inputs -> 64 ReLU neurons -> 1 output (P(positive))
    model = MLPClassifier(
        hidden_layer_sizes=(HIDDEN_NEURONS,),
        activation='relu',
        solver='adam',
        alpha=ALPHA,
        batch_size=256,
        learning_rate_init=0.001,
        random_state=42,
    )

    # Train one epoch at a time so we can record training AND validation loss.
    # Stop when validation loss hasn't improved for 3 epochs, and keep the best epoch's model.
    train_losses, val_losses = [], []
    best_val_loss, best_model, epochs_without_improvement = float('inf'), None, 0
    train_time = 0.0

    for epoch in range(1, max_epochs + 1):
        start = time.perf_counter()
        model.partial_fit(X_fit, y_fit, classes=[0, 1])
        train_time += time.perf_counter() - start   # only training is timed

        # Losses are measured on the original (not oversampled) training and validation data
        train_losses.append(log_loss(y_tr, model.predict_proba(X_tr)))
        val_losses.append(log_loss(y_val, model.predict_proba(X_val)))
        print(f'Epoch {epoch}: train loss = {train_losses[-1]:.4f}, val loss = {val_losses[-1]:.4f}')

        if val_losses[-1] < best_val_loss:
            best_val_loss, best_model, epochs_without_improvement = val_losses[-1], copy.deepcopy(model), 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                print('Validation loss stopped improving, stopping early.')
                break

    best_epoch = val_losses.index(best_val_loss) + 1
    print(f'Using model from epoch {best_epoch}')
    return best_model, train_time, train_losses, val_losses, best_epoch


print('Training Neural Network + BoW...')
nn_bow_model, bow_train_time, bow_train_losses, bow_val_losses, bow_best_epoch = train_network(X_train_bow)

print('\nTraining Neural Network + TF-IDF...')
nn_tfidf_model, tfidf_train_time, tfidf_train_losses, tfidf_val_losses, tfidf_best_epoch = train_network(X_train_tfidf)

y_pred_bow = nn_bow_model.predict(X_test_bow)
y_pred_tfidf = nn_tfidf_model.predict(X_test_tfidf)

joblib.dump(nn_bow_model, '../models/nn_bow_model.joblib')
joblib.dump(nn_tfidf_model, '../models/nn_tfidf_model.joblib')
print('\nSaved models to models/nn_bow_model.joblib and models/nn_tfidf_model.joblib')


# Metrics (macro = average over both classes, matches the M3 comparison table)
def print_metrics(name, y_pred, train_time):
    print(f'\n===== {name} =====')
    print('Accuracy:', round(accuracy_score(y_test, y_pred), 4))
    print('Precision (macro):', round(precision_score(y_test, y_pred, average='macro'), 4))
    print('Recall (macro):', round(recall_score(y_test, y_pred, average='macro'), 4))
    print('F1-score (macro):', round(f1_score(y_test, y_pred, average='macro'), 4))
    print(f'Training time: {train_time:.4f} s')
    print(classification_report(y_test, y_pred, target_names=['Negative', 'Positive'], digits=4))
    print('Confusion matrix (rows = true, cols = predicted; order = Negative, Positive):')
    print(confusion_matrix(y_test, y_pred))

print_metrics('Neural Network + BoW', y_pred_bow, bow_train_time)
print_metrics('Neural Network + TF-IDF', y_pred_tfidf, tfidf_train_time)

# Training vs validation loss curves (for M3 section 2), one panel per feature type
fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
for ax, name, train_losses, val_losses, best_epoch in [
    (axes[0], 'BoW', bow_train_losses, bow_val_losses, bow_best_epoch),
    (axes[1], 'TF-IDF', tfidf_train_losses, tfidf_val_losses, tfidf_best_epoch),
]:
    epochs = range(1, len(train_losses) + 1)
    ax.plot(epochs, train_losses, marker='o', label='Training loss')
    ax.plot(epochs, val_losses, marker='o', label='Validation loss')
    ax.axvline(best_epoch, color='gray', linestyle='--', label=f'Best epoch ({best_epoch})')
    ax.set_title(f'Neural Network + {name}')
    ax.set_xlabel('Epoch')
    ax.legend()
axes[0].set_ylabel('Log loss')
plt.tight_layout()
plt.savefig('outputs/nn_loss_curves.png', dpi=150)
plt.close()
print('\nSaved loss curves to outputs/nn_loss_curves.png')

# Extract misclassified reviews for each model
for name, y_pred in [('bow', y_pred_bow), ('tfidf', y_pred_tfidf)]:
    incorrect = y_test.to_numpy() != y_pred
    errors = test_df.loc[incorrect, ['Text', 'Sentiment']].copy()
    errors['Predicted'] = y_pred[incorrect]
    errors.to_csv(f'outputs/neural_network_{name}_errors.csv', index=False)
    print(f'Total misclassified ({name}):', len(errors))
