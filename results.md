# Results

Real output from running `python main.py` locally (scikit-learn/XGBoost, fixed random seed 42). Re-running may give slightly different numbers with different library versions.

```text
Dataset shape: (1797, 64)
MLP accuracy: 0.9694
              precision    recall  f1-score   support

           0       1.00      0.94      0.97        36
           1       0.89      0.94      0.92        36
           2       0.95      1.00      0.97        35
           3       1.00      1.00      1.00        37
           4       0.97      0.97      0.97        36
           5       1.00      1.00      1.00        37
           6       1.00      0.97      0.99        36
           7       0.95      1.00      0.97        36
           8       0.94      0.86      0.90        35
           9       1.00      1.00      1.00        36

    accuracy                           0.97       360
   macro avg       0.97      0.97      0.97       360
weighted avg       0.97      0.97      0.97       360

Confusion matrix:
[[34  0  1  0  1  0  0  0  0  0]
 [ 0 34  0  0  0  0  0  1  1  0]
 [ 0  0 35  0  0  0  0  0  0  0]
 [ 0  0  0 37  0  0  0  0  0  0]
 [ 0  0  0  0 35  0  0  1  0  0]
 [ 0  0  0  0  0 37  0  0  0  0]
 [ 0  0  0  0  0  0 35  0  1  0]
 [ 0  0  0  0  0  0  0 36  0  0]
 [ 0  4  1  0  0  0  0  0 30  0]
 [ 0  0  0  0  0  0  0  0  0 36]]
TensorFlow is not installed, so the CNN was skipped. Install it with: pip install tensorflow
```
