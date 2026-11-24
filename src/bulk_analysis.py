import pandas as pd

THRESHOLD = 15

REQUIRED_COLUMNS = [
    "StudentID",
    "InternalMarks",
    "ExternalMarks"
]


def validate_data(df):

    missing_columns = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {', '.join(missing_columns)}"
        )

    if df.empty:
        raise ValueError("The uploaded file contains no records.")

    if df[REQUIRED_COLUMNS].isnull().any().any():
        raise ValueError("Required columns contain missing values.")

    for column in ["InternalMarks", "ExternalMarks"]:
        df[column] = pd.to_numeric(
            df[column], errors="coerce"
        )

        if df[column].isnull().any():
            raise ValueError(
                f"{column} contains invalid numeric values."
            )

    if not df["InternalMarks"].between(0, 30).all():
        raise ValueError("Internal marks must be between 0 and 30.")

    if not df["ExternalMarks"].between(0, 70).all():
        raise ValueError("External marks must be between 0 and 70.")

    if df["StudentID"].astype(str).str.strip().eq("").any():
        raise ValueError("Student IDs cannot be empty.")

    return df


def analyze_students(df, model):

    df = df.copy()

    df = validate_data(df)

    df["PredictedMarks"] = model.predict(
        df[["InternalMarks"]]
    )

    df["Deviation"] = (
        df["ExternalMarks"] - df["PredictedMarks"]
    ).abs()

    df["Status"] = df["Deviation"].apply(
        lambda deviation:
        "Flagged for Review"
        if deviation > THRESHOLD
        else "Normal"
    )

    return df