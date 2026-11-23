
import pandas as pd

# Sample student data
data = {
    "StudentID": ["S101", "S102", "S103", "S104", "S105"],
    "PredictedMarks": [50, 55, 45, 60, 40],
    "ActualMarks": [48, 30, 43, 35, 42]
}

df = pd.DataFrame(data)

# Calculate absolute deviation
df["Deviation"] = abs(
    df["ActualMarks"] - df["PredictedMarks"]
)

# Temporary threshold for demonstration only
threshold = 15

# Identify unusual deviations
df["Status"] = df["Deviation"].apply(
    lambda x: "Flagged for Review" if x > threshold else "Normal"
)

print("STUDENT DEVIATION REPORT")
print("------------------------")
print(df)
