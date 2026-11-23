
import pandas as pd
import joblib

# Load saved model
model = joblib.load("models/best_model.pkl")

print("STUDENT EXTERNAL MARK PREDICTION")
print("--------------------------------")

# Get student details
student_id = input("Enter Student ID: ")
internal_marks = float(input("Enter Internal Marks (out of 30): "))

# Predict external marks
student_data = pd.DataFrame({
    "InternalMarks": [internal_marks]
})

predicted_marks = model.predict(student_data)[0]

print("\nPredicted External Marks:", round(predicted_marks, 2))

# Enter actual marks when available
actual_input = input(
    "\nEnter Actual External Marks (press Enter if not available): "
)

if actual_input.strip():
    actual_marks = float(actual_input)

    deviation = abs(actual_marks - predicted_marks)

    print("\nSTUDENT DEVIATION REPORT")
    print("------------------------")
    print("Student ID:", student_id)
    print("Predicted Marks:", round(predicted_marks, 2))
    print("Actual Marks:", actual_marks)
    print("Deviation:", round(deviation, 2))

    # Temporary threshold for demonstration
    threshold = 15

    if deviation > threshold:
        print("Status: Flagged for Review")
    else:
        print("Status: Normal")

else:
    print("\nActual marks not available yet.")
    print("Deviation will be calculated later.")
