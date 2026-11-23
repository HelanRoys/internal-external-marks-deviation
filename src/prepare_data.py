
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

# Load the dataset
data = pd.read_csv("dataset/Academic_Records.csv")

# Select input and output columns
X = data[["InternalMarks"]]
y = data["ExternalMarks"]

# Identify students
groups = data["StudentID"]

# Split students into training and testing groups
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=42
)

train_index, test_index = next(
    splitter.split(X, y, groups)
)

# Create training and testing datasets
X_train = X.iloc[train_index]
X_test = X.iloc[test_index]

y_train = y.iloc[train_index]
y_test = y.iloc[test_index]

# Display dataset sizes
print("TRAINING DATA")
print("Records:", len(X_train))
print("Students:", groups.iloc[train_index].nunique())

print("\nTESTING DATA")
print("Records:", len(X_test))
print("Students:", groups.iloc[test_index].nunique())

# Check for data leakage
train_students = set(groups.iloc[train_index])
test_students = set(groups.iloc[test_index])

print("\nCOMMON STUDENTS IN BOTH SETS:")
print(len(train_students.intersection(test_students)))
