
import pandas as pd

data = pd.read_csv("dataset/Academic_Records.csv")

print("CORRELATION WITH EXTERNAL MARKS")
print("--------------------------------")

correlation = data[
    [
        "InternalMarks",
        "AttendancePercentage",
        "AssignmentsAssigned",
        "AssignmentsSubmitted",
        "ExternalMarks"
    ]
].corr()

print(correlation["ExternalMarks"].sort_values(ascending=False))
