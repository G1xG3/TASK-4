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

## Interview questions
**1. Logistic vs linear regression?** Linear regression predicts a continuous value and is usually fit by least squares. Logistic regression predicts the probability of a class by applying the sigmoid to a linear score, and is fit by minimizing log loss (maximum likelihood).

**2. What is the sigmoid function?** 1 / (1 + e^-z), an S-shaped curve that maps any real number into (0, 1).

**3. Precision vs recall?** Precision = TP / (TP + FP): of those predicted positive, how many are. Recall = TP / (TP + FN): of the actual positives, how many were found.

**4. What is the ROC-AUC curve?** ROC plots true positive rate against false positive rate at every threshold. AUC is the area under it: 0.5 is random, 1.0 is perfect. It equals the chance that a random positive is scored above a random negative.

**5. What is the confusion matrix?** A table of actual vs predicted classes: true positives, true negatives, false positives, false negatives.

**6. What if classes are imbalanced?** Accuracy becomes misleading and the model may favour the majority class. Use precision, recall, F1 or the precision-recall curve, class_weight="balanced", over/under-sampling (training data only), or threshold tuning.

**7. How do you choose the threshold?** From the cost of each error type, using validation data rather than test data. Lower it when missing a positive is costly; raise it when false alarms are costly. F-scores or the ROC / precision-recall curves help.

**8. Can it do multi-class?** Yes, with one-vs-rest (one classifier per class) or multinomial (softmax) logistic regression.
