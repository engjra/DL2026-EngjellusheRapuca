# Comparison: training with vs without class_weight

Two training runs were performed on the same data and same architecture:

1. **With class_weight** (inverse frequency when imbalance > 2:1) → results in `outputs/`
2. **Without class_weight** (`--no_class_weight`) → results in `outputs_no_weight/`

Validation set is the same for both (same split, same seed).

---

## 1. With class_weight (`outputs/`)

```
Classification report (validation set)
Total validation samples: 85
Sum of confusion matrix: 85

              precision    recall  f1-score   support

   car_plate       1.00      0.16      0.28        79
kosovo_plate       0.08      1.00      0.15         6

    accuracy                           0.22        85
   macro avg       0.54      0.58      0.22        85
weighted avg       0.94      0.22      0.27        85
```

---

## 2. Without class_weight (`outputs_no_weight/`)

```
Classification report (validation set)
Total validation samples: 85
Sum of confusion matrix: 85

              precision    recall  f1-score   support

   car_plate       0.00      0.00      0.00        79
kosovo_plate       0.07      1.00      0.13         6

    accuracy                           0.07        85
   macro avg       0.04      0.50      0.07        85
weighted avg       0.00      0.07      0.01        85
```

---

## 3. Summary for the report

In the report, compare accuracy, precision, recall, and F1 per class for the two runs. Discuss which configuration gives a better trade-off (e.g. minority-class recall vs majority-class recall) and why (e.g. class_weight can overcorrect and push the model to predict mostly the minority class).
