# Credit Risk Analysis
## A Loan Default Prediction Approach

Fundamentals of Machine Learning • Cambodia Academy of Digital Technology  
Lecturer — Ms. Kim Sokhey  
Team — Touch Lyheng, Chren Sophearith, Khorn Vannda, Vuthy Chanpiseth, Sren Seavchhy

## Start here

Extract the ZIP. In VS Code, open the **Credit_Risk** folder that contains **app.py** and **requirements.txt**. Select Terminal → New Terminal. Run these commands in PowerShell, one line at a time.

```powershell
conda run -n ml_credit_risk_project python -m pip install -r requirements.txt
conda run --no-capture-output -n ml_credit_risk_project python -m streamlit run app.py
```

The saved model is included. You can try the app before running the notebooks. Open the local URL shown in the terminal. Press Ctrl+C to stop. Only load model files you trust.

If your environment has conflicting packages, create a separate environment. Python 3.12 matches the saved run.

```powershell
conda create -n credit_demo python=3.12 pip -y
conda run -n credit_demo python -m pip install -r requirements.txt
conda run --no-capture-output -n credit_demo python -m streamlit run app.py
```

For a missing requirements file, use **File → Open Folder** and choose the inner folder containing app.py. For a model loading error, run the notebooks in order in the same environment as the app.

## Study the project

The notebooks include results and charts. To repeat the experiment, select your environment as the kernel and click **Run All** in each notebook, in order.

| Part | File | Result |
|---|---|---|
| 1 | 01_Data_Understanding.ipynb | Check columns, missing values, repeated rows and class balance. |
| 2 | 02_Data_Preprocessing.ipynb | Apply cleaning rules and define a shared pipeline. |
| 3 | 03_EDA.ipynb | Review correlations, select input features and compare default rates on training rows. |
| 4 | 04_Data_Splitting.ipynb | Save a 70/15/15 split and learn preprocessing from training rows. |
| 5 | 05_Model_Training.ipynb | Try five models, different settings and thresholds. |
| 6 | 06_Model_Evaluation.ipynb | Compare training and validation results. |
| 7 | 07_Model_Comparison.ipynb | Select the winner, test it, and check feature importance. |
| 8 | app.py | Try a fictional loan application. |

## Feature selection and models

In Part 3, open **Feature Selection** after the correlation heatmap. We keep 10 inputs, leave out Id and predict Status. Age and credit history overlap but describe different things. The reasons for each choice are in results/feature_selection.csv. The same inputs go to Logistic Regression, Decision Tree, Random Forest, SVM (linear with probability calibration) and Gradient Boosting.

## Where files go

- data/raw holds the supplied credit_risk.csv. Keep the original row order.
- data/processed holds cleaned data and the shared splits.
- notebooks holds the seven notebooks. The notes describe the included run.
- results holds the EDA row IDs, model scores and feature importance.
- models holds the trained pipelines. The app uses best_model.joblib, including preprocessing and the threshold.
- .streamlit/config.toml sets the primary color to #102044.

## What to remember

**Status** is the outcome of this loan. Class 0 means no recorded default. Class 1 means default. **Default** is previous default history. Check the original definitions and when the rate is available before using this approach outside class. [Kaggle source supplied by the team](https://www.kaggle.com/code/parthasaradhiganta/credit-risk-prediction/input)

We kept one copy of each row that matched in all fields except ID. The dataset cannot prove they were the same borrower. We recalculated the loan ratio as amount divided by annual income. We assume a loan quote is available at prediction time.

To protect the final test, Part 3 selects training rows using seed 42. Part 4 checks that its training IDs match and saves the three sets. Medians, category values and scaling come only from training. Each model uses the same data. For teamwork, change MODEL_NAMES in Part 5 to run one model at a time. Collect all five updated model files in models/candidates before Part 6.

We compared ordinary and balanced weights. Validation F1 measures how well a model balances detecting defaults and avoiding false warnings. We used it to select the model and threshold. Gradient Boosting used ordinary weights and a 45% cutoff. Random Forest had slightly lower F1 but found more validation defaults.

## Results for the supplied data

The test set had 4,863 rows. Gradient Boosting detected 741 of 1,064 defaults, missed 323 and gave 60 false warnings. Accuracy was 92.12%, precision 92.51%, recall 69.64%, F1 79.46% and ROC-AUC 0.9273.

These results apply to this dataset. For a new experiment, make choices on validation data and keep the test set separate. A prediction is an estimate. Use fictional examples only and never use this classroom app for real lending decisions.
