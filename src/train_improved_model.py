
import pandas as pd
import numpy as np

from sklearn.model_selection import GroupShuffleSplit
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Step 1: Load dataset
data = pd.read_csv("dataset/Academic_Records.csv")

# Step 2: Select input features
features = [
    "InternalMarks",
    "SubjectCode",
    "AttendancePercentage",
    "AssignmentsAssigned",
    "AssignmentsSubmitted"
]

X = data[features]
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

# Step 5: Separate numerical and categorical features
numeric_features = [
    "InternalMarks",
    "AttendancePercentage",
    "AssignmentsAssigned",
    "AssignmentsSubmitted"
]

categorical_features = ["SubjectCode"]

# Step 6: Preprocess the features
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ]
)

# Step 7: Create the model pipeline
model = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", LinearRegression())
])

# Step 8: Train the model
model.fit(X_train, y_train)

# Step 9: Predict external marks
y_pred = model.predict(X_test)

# Step 10: Evaluate the model
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("IMPROVED LINEAR REGRESSION RESULTS")
print("----------------------------------")
print("MAE:", round(mae, 2))
print("RMSE:", round(rmse, 2))
print("R2 Score:", round(r2, 3))

# Step 11: Compare actual and predicted marks
results = pd.DataFrame({
    "Actual External Marks": y_test.values,
    "Predicted External Marks": y_pred.round(2)
})

print("\nACTUAL VS PREDICTED MARKS")
print(results.head(10))
