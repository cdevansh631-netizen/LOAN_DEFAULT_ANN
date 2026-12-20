# Loan Default Prediction

This student project explores whether information about a loan and its borrower can help predict loan repayment status. It includes exploratory data analysis, an Artificial Neural Network (ANN) training notebook, and a small Streamlit app for trying predictions.

## Live app

Try the deployed Streamlit app: [Loan Default Predictor](https://bankdefaulter.streamlit.app/).

## Project overview

The prediction target is `Status` in the prepared dataset. The training notebook separates this target from the input features, uses a stratified 80/20 train-test split, scales numeric features, and one-hot encodes categorical features.

The ANN experiment uses a fully connected network with a sigmoid output for binary classification. Keras Tuner is used to explore network depth, layer sizes, activation functions, dropout, and optimizer choices.

**Model note:** The current Streamlit app (`app.py`) loads `model/logistic_regression.pkl`, along with its preprocessing artifacts. It therefore serves predictions with a saved logistic-regression model; it does not load the ANN from `Train.ipynb`.

## Repository contents

| File or folder | Purpose |
| --- | --- |
| `Loan_Default.csv` | Original dataset used for exploratory analysis |
| `EDA.ipynb` | Data exploration, missing-value handling, and creation of `cleaned.csv` |
| `cleaned.csv` | Prepared data used by the training notebook and prediction app |
| `Train.ipynb` | Feature preparation, ANN experiment, and model training work |
| `app.py` | Streamlit interface for entering loan details and viewing a prediction |
| `model/` | Saved preprocessing objects and logistic-regression model loaded by the app |
| `requirements.txt` | Python packages needed to run the Streamlit app |

## Run the prediction app

Use Python 3 and run these commands from the project folder:

```bash
python -m venv .venv
```

Activate the virtual environment:

```bash
# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS or Linux
source .venv/bin/activate
```

Install the app dependencies and launch Streamlit:

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

The app expects `cleaned.csv` next to `app.py` and the saved model files in `model/`. These files must also be included in the repository used for a Streamlit Community Cloud deployment. The app resolves these paths relative to `app.py`, so it works even when Streamlit is launched from another working directory. Enter values in the form and select **Predict** to see the predicted class and estimated default probability.

## Working with the notebooks

Run `EDA.ipynb` to review the dataset preparation and generate `cleaned.csv`. `Train.ipynb` contains the ANN experiment and uses TensorFlow/Keras and Keras Tuner in addition to the data-science packages. Those notebook-specific packages are not listed in `requirements.txt`, which currently covers the Streamlit app.

## Intended use

This is an educational machine-learning project. Predictions are estimates from a trained model, may reflect limitations in the data, and should not be used as financial advice or as the sole basis for lending decisions.
