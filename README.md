# Explainable Credit Risk Assessment

An end-to-end machine learning project that estimates the probability of
loan default from applicant and loan information. It combines
exploratory data analysis, data validation, preprocessing pipelines,
model comparison, hyperparameter tuning, probability calibration,
SHAP-based explainability, and a FastAPI web application.

> **Disclaimer:** This project is for educational and demonstration
> purposes only. It is not a production-ready lending or credit decision
> system. Predictions should not be used as the sole basis for approving
> or rejecting real loan applications.

## Project overview

The model predicts whether a loan applicant is likely to default:

-   `0` --- No default
-   `1` --- Default

The deployed API returns: - the predicted default probability, - the
classification threshold used, - the binary prediction, and - a
human-readable result (`High Risk` or `Low Risk`).

The project uses a trained, calibrated classifier and a separately saved
decision threshold.

## Features

-   **Exploratory data analysis (EDA):** dataset structure, missing
    values, target distribution, outlier checks, and numeric
    correlations.
-   **Data validation:** duplicate removal and checks for implausible
    applicant age, employment length, and loan amount.
-   **Preprocessing:** median imputation and scaling for numeric
    features in the Logistic Regression pipeline; median imputation
    without scaling for the XGBoost pipeline; missing-value imputation
    and one-hot encoding for categorical features.
-   **Imbalanced classification:** class weighting for Logistic
    Regression and positive-class weighting for XGBoost.
-   **Model comparison:** Logistic Regression baseline and XGBoost.
-   **Cross-validation and tuning:** stratified five-fold
    cross-validation and randomized hyperparameter search for XGBoost.
-   **Probability calibration:** sigmoid calibration using
    `CalibratedClassifierCV`.
-   **Model explainability:** SHAP global feature-importance and local
    applicant-level explanations in the notebook.
-   **API:** FastAPI endpoint for scoring a loan application.
-   **Deployment configuration:** `render.yaml` for deployment on
    Render.

## Dataset

The project notebook loads `credit_risk_dataset.csv`.

The supplied dataset contains **32,581 rows and 12 columns**. The target
column is `loan_status`; the remaining 11 columns are model input
features.

### Input features

  -----------------------------------------------------------------------
  Feature                             Description
  ----------------------------------- -----------------------------------
  `person_age`                        Applicant age

  `person_income`                     Applicant annual income

  `person_home_ownership`             Home ownership category

  `person_emp_length`                 Employment length in years

  `loan_intent`                       Stated purpose of the loan

  `loan_grade`                        Loan grade

  `loan_amnt`                         Requested loan amount

  `loan_int_rate`                     Loan interest rate

  `loan_percent_income`               Loan amount as a proportion of
                                      income

  `cb_person_default_on_file`         Previous default recorded in the
                                      credit bureau file (`Y`/`N`)

  `cb_person_cred_hist_length`        Credit history length in years
  -----------------------------------------------------------------------

### Target

  Value   Meaning
  ------- -----------------
  `0`     No loan default
  `1`     Loan default

The target is imbalanced, so the notebook considers class weighting and
evaluates metrics beyond accuracy.

### Categorical values

The dataset includes the following observed categories:

-   `person_home_ownership`: `MORTGAGE`, `OTHER`, `OWN`, `RENT`
-   `loan_intent`: `DEBTCONSOLIDATION`, `EDUCATION`, `HOMEIMPROVEMENT`,
    `MEDICAL`, `PERSONAL`, `VENTURE`
-   `loan_grade`: `A` through `G`
-   `cb_person_default_on_file`: `N`, `Y`

Use the same category conventions expected by the training data when
sending API requests.

## Repository structure

``` text
.
├── Credit_Risk.ipynb          # EDA, preprocessing, training, evaluation and SHAP analysis
├── credit_risk_dataset.csv    # Loan applicant dataset
├── credit_risk_model.pkl      # Saved calibrated classification model
├── best_threshold.pkl         # Saved classification threshold
├── main.py                    # FastAPI application and prediction endpoint
├── static/                    # Frontend files served by FastAPI (must be present)
├── requirements.txt           # Python dependencies
├── render.yaml                # Render deployment configuration
└── .gitignore                 # Files excluded from Git
```

The `static/` directory is required by `main.py`, which mounts it at
`/`. Keep the frontend files in this directory.

## Machine learning workflow

The notebook follows this general workflow:

1.  Load the CSV dataset.
2.  Explore dataset dimensions, data types, missing values, target
    balance, outliers, and correlations.
3.  Validate data and remove duplicate or implausible records.
4.  Separate `loan_status` from the input features.
5.  Create a stratified train/test split (80% training and 20% testing,
    with `random_state=42`).
6.  Build separate preprocessing pipelines for Logistic Regression and
    XGBoost.
7.  Address class imbalance.
8.  Compare models using stratified five-fold cross-validation.
9.  Train a Logistic Regression baseline.
10. Tune XGBoost with `RandomizedSearchCV`.
11. Evaluate classification metrics and inspect false positives and
    false negatives.
12. Calibrate predicted probabilities using sigmoid calibration.
13. Use SHAP to inspect global and local feature contributions.
14. Save the trained model and threshold as pickle files.

### Evaluation

The notebook evaluates models using:

-   Accuracy
-   Precision
-   Recall
-   F1 score
-   ROC-AUC and average precision during model
    selection/cross-validation
-   Confusion matrix
-   Precision-recall curve
-   Probability calibration curve

Accuracy alone can be misleading for an imbalanced target. Precision and
recall should be considered in the context of the relative costs of
false-positive and false-negative predictions.

## Requirements

-   Python 3.10 or later (Python 3.12 is suitable for the pinned
    packages used by this project)
-   pip
-   The packages listed in `requirements.txt`

## Run locally

### 1. Clone the repository

``` bash
git clone <YOUR_REPOSITORY_URL>
cd <YOUR_REPOSITORY_DIRECTORY>
```

If you already have the project on your computer, open its root folder
in VS Code instead.

### 2. Create and activate a virtual environment

**Windows PowerShell:**

``` powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, you can run the environment's Python
directly:

``` powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 3. Install dependencies

``` bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Check the required project files

Before starting the server, make sure these files and folders exist in
the project root:

``` text
main.py
credit_risk_model.pkl
best_threshold.pkl
static/
```

The model and threshold files must be the artifacts generated for the
same version of the application and compatible with the installed
library versions.

### 5. Start the API

``` bash
python -m uvicorn main:app --reload
```

The local API should be available at:

-   Application: `http://127.0.0.1:8000`
-   Interactive API documentation: `http://127.0.0.1:8000/docs`

Keep the terminal running while using the application. Press `Ctrl+C` to
stop the server.

## API usage

### Endpoint

``` http
POST /predict
Content-Type: application/json
```

### Example request

``` json
{
  "person_age": 30,
  "person_income": 600000,
  "person_home_ownership": "RENT",
  "person_emp_length": 0,
  "loan_intent": "DEBTCONSOLIDATION",
  "loan_grade": "A",
  "loan_amnt": 100000,
  "loan_int_rate": 11.5,
  "loan_percent_income": 0.17,
  "cb_person_default_on_file": "Y",
  "cb_person_cred_hist_length": 0
}
```

All 11 fields are required by the current Pydantic request model in
`main.py`. Use numeric JSON values for numeric fields and strings for
categorical fields.

### Example response

``` json
{
  "default_probability": 0.72,
  "default_prediction": 1,
  "threshold": 0.5,
  "Result": "High Risk"
}
```

The values above are illustrative only; actual probabilities and
thresholds depend on the saved model artifacts.

### Response fields

  -----------------------------------------------------------------------
  Field                               Meaning
  ----------------------------------- -----------------------------------
  `default_probability`               Model-estimated probability of
                                      class `1`

  `default_prediction`                Binary result: `1` for predicted
                                      default, `0` otherwise

  `threshold`                         Saved threshold used to convert
                                      probability into a class

  `Result`                            `High Risk` when prediction is `1`,
                                      otherwise `Low Risk`
  -----------------------------------------------------------------------

The API applies the decision rule:

``` python
prediction = int(default_probability >= threshold)
```

You can test the endpoint through the Swagger UI at
`http://127.0.0.1:8000/docs`.

## Deployment on Render

The repository includes `render.yaml` with a Python web service
configuration:

-   Service name: `credit-ledger`
-   Runtime: Python
-   Build command: `pip install -r requirements.txt`
-   Start command: `uvicorn main:app --host 0.0.0.0 --port $PORT`
-   Auto-deploy: enabled

To deploy:

1.  Push the project to a Git repository supported by Render.
2.  In Render, create a new Blueprint or web service from that
    repository.
3.  Confirm the build and start commands match `render.yaml`.
4.  Ensure `main.py`, `requirements.txt`, `static/`,
    `credit_risk_model.pkl`, and `best_threshold.pkl` are included in
    the deployed repository or otherwise made available to the service.
5.  Deploy and check the service logs.
6.  Open the deployed service URL and test `/docs` and the frontend.

Do not commit credentials, API keys, or other secrets to Git.

## Troubleshooting

### `uvicorn` is not recognized

Use:

``` bash
python -m uvicorn main:app --reload
```

This invokes Uvicorn through the active Python interpreter.

### Model loading fails with an XGBoost serialization error

The model is loaded during FastAPI startup using `joblib.load()`. An
error such as `XGBoostError: input stream corrupted` can indicate that
the model artifact is damaged or that the XGBoost version differs from
the version used to create it.

-   Check the XGBoost version used when the model was trained and saved.
-   Install a compatible version in the environment used to run the API.
-   If the artifact is damaged or compatibility cannot be restored,
    retrain and save the model in a controlled environment, then deploy
    the newly generated artifact.
-   Keep the model and preprocessing pipeline together as saved by the
    training notebook.

### `static` directory not found

Create the `static/` directory and place the frontend files in it. The
application mounts this directory at the root URL.

### Missing Python package

Install the dependencies from the project root:

``` bash
python -m pip install -r requirements.txt
```

## Important implementation note

The notebook saves `calibrated_model` to `credit_risk_model.pkl` and
saves `best_threshold` separately. Before treating the deployed output
as a validated risk score, verify that the threshold was selected using
probabilities from the same final calibrated model. The notebook's
threshold-selection cell should be checked for consistency with the
final saved model.

## Limitations and responsible use

-   The model reflects patterns and limitations in the supplied dataset;
    it may not generalize to other populations, lending products, or
    time periods.
-   Historical correlations do not establish causation.
-   Data quality, class imbalance, calibration, and threshold selection
    affect predictions.
-   A probability estimate is not a guarantee that an applicant will or
    will not default.
-   SHAP explanations describe model behavior; they do not prove that a
    feature causes default.
-   A real lending system requires additional validation, fairness and
    bias assessment, privacy safeguards, security controls, monitoring,
    regulatory review, and human oversight.

## License

No license information was provided with the project files. Add a
`LICENSE` file if you intend to make the repository publicly reusable,
and choose a license whose terms you understand.
