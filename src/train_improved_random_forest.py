
import pandas as pd
import numpy as np

from sklearn.model_selection import GroupShuffleSplit
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load dataset
data = pd.read_csv("dataset/Academic_Records.csv")

# Select features and target
features = [
    "InternalMarks",
    "SubjectCode",
    "AttendancePercentage",
    "AssignmentsAssigned",
    "AssignmentsSubmitted"
]

X = data[features]
y = data["ExternalMarks"]
groups = data["StudentID"]

# Split data by student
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

# Preprocess features
numeric_features = [
    "InternalMarks",
    "AttendancePercentage",
    "AssignmentsAssigned",
    "AssignmentsSubmitted"
]

categorical_features = ["SubjectCode"]

preprocessor = ColumnTransformer([
    ("num", StandardScaler(), numeric_features),
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
])

# Create Random Forest model
model = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(
        n_estimators=100,
        max_depth=5,
        random_state=42
    ))
])

# Train model
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Evaluate model
print("IMPROVED RANDOM FOREST RESULTS")
print("--------------------------------")
print("MAE:", round(mean_absolute_error(y_test, y_pred), 2))
print("RMSE:", round(np.sqrt(mean_squared_error(y_test, y_pred)), 2))
print("R2 Score:", round(r2_score(y_test, y_pred), 3))

# Compare actual and predicted marks
results = pd.DataFrame({
    "Actual External Marks": y_test.values,
    "Predicted External Marks": y_pred.round(2)
})

print("\nACTUAL VS PREDICTED MARKS")
print(results.head(10))
