# titanic-ml-survival
End-to-end machine learning project predicting Titanic passenger survival using cross-validation, learning curves, ROC-AUC and precision-recall analysis.

# Dataset
Dataset: Seaborn Titanic Dataset

Loaded using:
import seaborn as sns
df = sns.load_dataset("titanic")

# Project Workflow

1. Data Cleaning & Preprocessing
   - Handled missing values
   - Encoded categorical variables
   - Prepared features and target variable

2. Model Training
   - Logistic Regression
   - K-Nearest Neighbors (KNN)
   - Random Forest

3. Model Evaluation (5-Fold Stratified Cross-Validation)
   Metrics used:
   - Accuracy
   - F1 Score
   - ROC-AUC

4. Learning Curve Analysis
   - Checked for overfitting/underfitting

5. Precision-Recall Curve
   - Tuned classification threshold
   - Selected threshold that maximizes F1 score
     
#Summary
Random Forest achieved the best overall performance based on ROC-AUC and F1 score.

The learning curve shows mild overfitting but good generalisation.

Threshold tuning improved the balance between precision and recall compared to the default 0.5 threshold.

# What I learned
- Importance of cross-validation for reliable evaluation
- Difference between Accuracy, F1 and ROC-AUC
- Detecting overfitting using learning curves
- Improving classification performance via threshold tuning
