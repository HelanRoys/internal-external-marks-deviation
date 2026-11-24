import pandas as pd
import numpy as np

from sklearn.model_selection import GroupKFold, cross_validate
from sklearn.tree import DecisionTreeRegressor

data = pd.read_csv("dataset/Academic_Records.csv")

X = data[["InternalMarks"]]
y = data["ExternalMarks"]
groups = data["StudentID"]

model = DecisionTreeRegressor(
    max_depth=3,
    random_state=42
)

cv = GroupKFold(n_splits=5)

scoring = {
    "MAE": "neg_mean_absolute_error",
    "RMSE": "neg_root_mean_squared_error",
    "R2": "r2"
}

results = cross_validate(
    model,
    X,
    y,
    groups=groups,
    cv=cv,
    scoring=scoring
)

print("5-FOLD GROUP CROSS-VALIDATION")
print("-----------------------------")

print("MAE scores:", -results["test_MAE"].round(2))
print("Average MAE:", round(-results["test_MAE"].mean(), 2))

print("\nRMSE scores:", -results["test_RMSE"].round(2))
print("Average RMSE:", round(-results["test_RMSE"].mean(), 2))

print("\nR2 scores:", results["test_R2"].round(3))
print("Average R2:", round(results["test_R2"].mean(), 3))