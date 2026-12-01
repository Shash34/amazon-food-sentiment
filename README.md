# Amazon Fine Food Reviews — Sentiment Analysis

**CSE 3521: Survey of Artificial Intelligence I — Autumn 2026 Group Project**

## Description

This project uses the [Amazon Fine Food Reviews](https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews) dataset to classify reviews as positive or negative. The Streamlit app compares Naive Bayes, logistic regression, and a feedforward neural network with bag-of-words and TF-IDF features. It also shows test-set results and a summary of the data and preprocessing.

### Technical approach

- **Features:** Bag of Words and TF-IDF
- **Classical models:** Naive Bayes, Logistic Regression
- **Deep model:** Feedforward Neural Network
- **App:** Streamlit web app with live predictions from multiple models

## Team Members

- Kevin Turner
- Maximilian Wang
- Kunaal Gudavalli
- Sumanth Gopal
- Adam Hagarty
- Shashank Kesavamatham

## Data

Download `Reviews.csv` from Kaggle and sample 50,000 rows with `random_state = 42`. Data files are not committed due to size.

## Reproducing the pipeline

1. Create a `data/` folder in the repository root if it does not already exist. Download `Reviews.csv` from [Kaggle](https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews) and place it in `data/Reviews.csv`.

2. Install the dependencies from the repository root:

```bash
python -m pip install -r requirements.txt
```

3. Run the data preparation and model-training scripts from inside `notebooks/`:

```bash
cd notebooks
python make_sample.py
python preprocess.py
python feature_engineering.py
python train_naive_bayes.py
python train_logistic_regression.py
python train_neural_network.py
cd ..
python notebooks/export_app_data.py
```

Feature engineering creates the shared training/test splits, fitted vectorizers, and feature matrices in `notebooks/outputs/`. The training scripts save all six trained models in `models/`. The export script saves the test-set metrics, confusion matrices, and dataset statistics in `notebooks/outputs/app_metrics.json`.

See [notebooks/README_DATA_ENGINEERING.md](notebooks/README_DATA_ENGINEERING.md) for preprocessing decisions and output files.

## Running the Streamlit app

The saved models, fitted vectorizers, and evaluation results are included in the repository. The original dataset is not required to run the app. Install the dependencies using Python 3.13 and run this command from the repository root:

```bash
python -m streamlit run app.py
```

For WSL, use the following command to avoid automatic browser-launch errors:

```bash
python -m streamlit run app.py --server.headless true
```

Open the Local URL printed in the terminal, usually `http://localhost:8501`. Keep the terminal running while using the app. Press `Ctrl+C` in that terminal to stop the server.

### App tabs

- **Review analysis:** Enter a review or select an illustrative example, choose TF-IDF or bag-of-words features, and click **Analyze review** to compare predictions from Naive Bayes, logistic regression, and the neural network.
- **Test performance:** Compare the six model/feature configurations on the saved test split. View accuracy, macro precision, macro recall, macro F1, negative-class recall and F1, confusion matrices, and class-specific results.
- **Dataset:** View the saved training/test counts, class distribution, label definitions, and preprocessing steps.

The app uses six trained models, two fitted vectorizers, and the exported evaluation results. Run the export script again whenever the models are retrained.

Ratings of 4–5 stars are labeled positive, ratings of 1–2 stars are labeled negative, and 3-star reviews are excluded. Displayed probabilities are model estimates for an individual review; test-set performance is reported separately.

## Live application

https://amazon-food-sentiment-4cpkedpriqr3l29xjpcvvi.streamlit.app/
