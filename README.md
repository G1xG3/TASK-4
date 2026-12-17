# TASK-4
# Task 4: Classification with Logistic Regression

Predicts whether a breast tumour is malignant (1) or benign (0).

**Dataset:** Breast Cancer Wisconsin (Diagnostic), 569 rows, 30 features, 212 malignant and 357 benign (the copy shipped with scikit-learn).

## How to run
    pip install -r requirements.txt
    python logistic_regression.py

## Steps
1. Stratified 80/20 train/test split.
2. Standardized features (scaler fit on training data only).
3. Trained Logistic Regression.
4. Evaluated with confusion matrix, precision, recall and ROC-AUC.
5. Tuned the threshold with 5-fold cross-validation on the training data.

## Results on the test set (114 rows)
| Threshold | Accuracy | Precision | Recall | False negatives | False positives |
|---|---|---|---|---|---|
| 0.50 | 0.965 | 0.975 | 0.929 | 3 | 1 |
| 0.18 | 0.956 | 0.911 | 0.976 | 1 | 4 |

ROC-AUC: **0.996**

Lowering the threshold to 0.18 misses fewer cancers (3 down to 1) at the cost of more false alarms (1 up to 4). It was chosen with the F2 score, which weights recall higher than precision.

![Confusion matrix](outputs/confusion_matrix.png)
![ROC curve](outputs/roc_curve.png)
![Threshold tuning](outputs/threshold_tuning.png)

## Sigmoid function
Logistic regression computes a linear score z = w·x + b and passes it through sigmoid(z) = 1 / (1 + e^-z). This maps any number to a value between 0 and 1, read as the probability of the positive class. z = 0 gives 0.5.

![Sigmoid](outputs/sigmoid.png)


**8. Can it do multi-class?** Yes, with one-vs-rest (one classifier per class) or multinomial (softmax) logistic regression.
