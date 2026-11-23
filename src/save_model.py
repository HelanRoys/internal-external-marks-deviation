
import pandas as pd
import joblib

from sklearn.model_selection import GroupShuffleSplit
from sklearn.tree import DecisionTreeRegressor

# Load dataset
data = pd.read_csv("dataset/Academic_Records.csv")

# Select features and target
X = data[["InternalMarks"]]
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
y_train = y.iloc[train_index]

# Train Decision Tree
model = DecisionTreeRegressor(
    max_depth=3,
    random_state=42
)

model.fit(X_train, y_train)

# Save model
joblib.dump(model, "models/best_model.pkl")

print("Model saved successfully!")
