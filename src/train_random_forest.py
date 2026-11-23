
import pandas as pd
import numpy as np

from sklearn.model_selection import GroupShuffleSplit
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Step 1: Load dataset
data = pd.read_csv("dataset/Academic_Records.csv")

# Step 2: Select input and target
X = data[["InternalMarks"]]
y = data["ExternalMarks"]

# Step 3: Identify students
groups = data["StudentID"]

# Step 4: Split data by student
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=42
)

train_index, test_index = next(
    splitter.split(X, y, groups)
)

X_train = X.iloc[train_index]
X_test = X.iloc[test_index]

y_train = y.iloc[train_index]
y_test = y.iloc[test_index]

# Step 5: Create Random Forest model
model = RandomForestRegressor(
    n_estimators=100,
    max_depth=5,
    random_state=42
)

# Step 6: Train model
model.fit(X_train, y_train)

# Step 7: Predict external marks
y_pred = model.predict(X_test)

# Step 8: Evaluate model
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("RANDOM FOREST RESULTS")
print("---------------------")
print("MAE:", round(mae, 2))
print("RMSE:", round(rmse, 2))
print("R2 Score:", round(r2, 3))

# Step 9: Compare actual and predicted marks
results = pd.DataFrame({
    "Actual External Marks": y_test.values,
    "Predicted External Marks": y_pred.round(2)
})

print("\nACTUAL VS PREDICTED MARKS")
print(results.head(10))
