

import pandas as pd

# Load the dataset
data = pd.read_csv("dataset/Academic_Records.csv")

# Display first five records
print("FIRST FIVE RECORDS")
print(data.head())

# Display number of rows and columns
print("\nDATASET SHAPE")
print(data.shape)

# Display all column names
print("\nCOLUMN NAMES")
print(data.columns.tolist())

# Display dataset information
print("\nDATASET INFORMATION")
data.info()

# Check missing values
print("\nMISSING VALUES")
print(data.isnull().sum())

# Check duplicate records
print("\nDUPLICATE RECORDS")
print(data.duplicated().sum())
print("\nINTERNAL MARKS SUMMARY")
print(data["InternalMarks"].describe())

print("\nEXTERNAL MARKS SUMMARY")
print(data["ExternalMarks"].describe())

print("\nNUMBER OF UNIQUE STUDENTS")
print(data["StudentID"].nunique())

print("\nNUMBER OF UNIQUE SUBJECTS")
print(data["SubjectCode"].nunique())

print("\nRECORDS PER STUDENT")
print(data.groupby("StudentID").size().value_counts())