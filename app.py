import streamlit as st
import pandas as pd
import joblib
import plotly.express as px

from src.bulk_analysis import analyze_students

st.set_page_config(
    page_title="Marks Deviation Detection",
    page_icon="📊",
    layout="wide"
)

model = joblib.load("models/best_model.pkl")

st.markdown("""
<style>

/* Main application */
.stApp {
    background: linear-gradient(135deg, #0a1120 0%, #101e32 55%, #142b40 100%);
    color: #edf4fc;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1500px;
}

/* Typography */
h1, h2, h3, h4, p, label {
    color: #edf4fc !important;
}

h2 {
    font-weight: 650;
}

h3 {
    font-weight: 600;
}

/* Hero section */
.hero {
    background: linear-gradient(120deg, #173b66, #126e82);
    padding: 38px 30px;
    border-radius: 20px;
    margin-bottom: 30px;
    text-align: center;
    border: 1px solid rgba(150, 210, 240, 0.18);
    box-shadow: 0 8px 30px rgba(0, 0, 0, 0.18);
}

.hero h1 {
    font-size: 38px;
    font-weight: 750;
    margin-bottom: 12px;
}

.hero p {
    color: #d5eaf5 !important;
    font-size: 15px;
}

/* Metric cards */
div[data-testid="stMetric"] {
    background: linear-gradient(145deg, #1b3049, #203c58);
    border: 1px solid #355673;
    padding: 22px;
    border-radius: 16px;
    box-shadow: 0 5px 15px rgba(0, 0, 0, 0.15);
    transition: 0.2s ease;
}

div[data-testid="stMetric"]:hover {
    border-color: #21b6c5;
    transform: translateY(-2px);
}

div[data-testid="stMetricLabel"] {
    color: #b7cce0 !important;
}

div[data-testid="stMetricValue"] {
    color: #ffffff !important;
    font-size: 30px;
    font-weight: 700;
}

/* Forms */
div[data-testid="stForm"] {
    background: #17283e;
    padding: 25px;
    border: 1px solid #31516e;
    border-radius: 16px;
}

/* Buttons */
.stButton button,
.stDownloadButton button,
div[data-testid="stFormSubmitButton"] button {
    background: linear-gradient(100deg, #128fa3, #16a6b6);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 11px 20px;
    font-weight: 650;
    transition: 0.2s ease;
}

.stButton button:hover,
.stDownloadButton button:hover,
div[data-testid="stFormSubmitButton"] button:hover {
    background: #087b91;
    color: white;
    border: none;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #101e32, #142b40);
    border-right: 1px solid #29445f;
}

section[data-testid="stSidebar"] h1 {
    color: #5ed4df !important;
    font-size: 25px;
}

/* Dataframe */
div[data-testid="stDataFrame"] {
    border: 1px solid #355673;
    border-radius: 12px;
    overflow: hidden;
}

/* File uploader */
div[data-testid="stFileUploader"] {
    background: #17283e;
    border: 1px dashed #4c7897;
    border-radius: 14px;
    padding: 15px;
}

/* Alerts */
div[data-testid="stAlert"] {
    border-radius: 12px;
}

/* Divider */
hr {
    border-color: #29445f;
}

/* Footer */
.footer {
    text-align: center;
    color: #9aafc5;
    padding: 30px;
    font-size: 13px;
}

</style>
""", unsafe_allow_html=True)

# Sidebar
if "page" not in st.session_state:
    st.session_state["page"] = "Student Analysis"

with st.sidebar:

    st.title("🎓 Marks Analytics")

    st.caption("Student Marks Deviation Detection")

    st.divider()

    st.markdown("### NAVIGATION")

    if st.button(
        "📊 Student Analysis",
        use_container_width=True,
        type="primary" if st.session_state["page"] == "Student Analysis" else "secondary"
    ):
        st.session_state["page"] = "Student Analysis"

    if st.button(
        "🌳 Model Visualization",
        use_container_width=True,
        type="primary" if st.session_state["page"] == "Model Visualization" else "secondary"
    ):
        st.session_state["page"] = "Model Visualization"

    st.divider()

    st.markdown("### MODEL INFORMATION")

    st.caption("Algorithm: Decision Tree Regressor")
    st.caption("Prediction: External Marks")

    st.divider()

    st.caption("Machine Learning Project")

page = st.session_state["page"]


# Student Analysis Page
if page == "Student Analysis":

    # Header
    st.markdown("""
    <div class="hero">
        <h1>📊 Student Marks Analysis</h1>
        <p>Internal vs External Marks Deviation Detection</p>
        <p>Predict expected marks and identify unusual differences for review.</p>
    </div>
    """, unsafe_allow_html=True)

    # Bulk Student Analysis
    st.divider()
    st.header("Bulk Student Analysis")

    st.write(
        "Upload a CSV or Excel file containing multiple student records "
        "to predict external marks and identify unusual deviations."
    )

    uploaded_file = st.file_uploader(
        "Upload Student Records",
        type=["csv", "xlsx"]
    )

    if uploaded_file is not None:

        try:
            if uploaded_file.name.endswith(".csv"):
                uploaded_data = pd.read_csv(uploaded_file)
            else:
                uploaded_data = pd.read_excel(uploaded_file)

            st.subheader("Uploaded Data Preview")
            st.dataframe(uploaded_data.head())

            if st.button("Analyze All Students"):

                result = analyze_students(uploaded_data, model)

                st.session_state["bulk_result"] = result

                st.success("Bulk analysis completed successfully!")

        except Exception as e:
            st.error(f"Error: {e}")

        if "bulk_result" in st.session_state:

            result = st.session_state["bulk_result"]

            st.subheader("Bulk Analysis Results")

            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric("Total Records", len(result))

            with col2:
                st.metric(
                    "Flagged Records",
                    (result["Status"] == "Flagged for Review").sum()
                )

            with col3:
                st.metric(
                    "Normal Records",
                    (result["Status"] == "Normal").sum()
                )

            st.dataframe(result, width="stretch")

            csv_data = result.to_csv(index=False).encode("utf-8")

            st.download_button(
                 "Download Analysis Report",
                data=csv_data,
                file_name="student_marks_analysis.csv",
                mime="text/csv"
            )

            st.divider()
            st.subheader("📊 Student Deviation Graph")

            chart_data = result.copy()

            chart_data["Record"] = (
                chart_data["StudentID"].astype(str)
                + " - "
                + chart_data.index.astype(str)
            )

            fig = px.bar(
                chart_data,
                x="Record",
                y="Deviation",
                color="Status",
                color_discrete_map={
                    "Normal": "#19b5a5",
                    "Flagged for Review": "#ff647c"
                },
                hover_data={
                    "StudentID": True,
                    "PredictedMarks": ":.2f",
                    "ExternalMarks": ":.2f",
                    "Deviation": ":.2f",
                    "Status": True,
                    "Record": False
                },
                title="Student Marks Deviation Overview",
                labels={
                    "Record": "Student Record",
                    "Deviation": "Absolute Deviation (Marks)"
                }
            )

            fig.add_hline(
                y=15,
                line_dash="dash",
                line_color="#f5c76b",
                annotation_text="Review Threshold: 15",
                annotation_position="top right"
            )

            fig.update_layout(
                template="plotly_dark",
                height=480,
                paper_bgcolor="#17283e",
                plot_bgcolor="#17283e",
                font=dict(family="Arial", color="#eaf2fa", size=12),
                title_font_size=20,
                margin=dict(l=25, r=25, t=65, b=40),
                xaxis=dict(showticklabels=False, title="Student Records"),
                yaxis=dict(
                    title="Absolute Deviation (Marks)",
                    gridcolor="#30465c"
                ),
                legend_title_text="Analysis Status",
                bargap=0.25
            )

            st.plotly_chart(fig, width="stretch")
    # Individual Student Analysis
    st.divider()
    st.subheader("👤 Individual Student Information")

    with st.form("prediction_form"):

        col1, col2 = st.columns(2)

        with col1:
            student_id = st.text_input(
                "Student ID",
                placeholder="Example: S101"
            )

        with col2:
            internal_marks = st.number_input(
                "Internal Marks (out of 30)",
                min_value=0.0,
                max_value=30.0,
                value=20.0,
                step=0.5
            )

        predict_button = st.form_submit_button(
            "🔍 Predict External Marks"
        )

    if predict_button:

        if not student_id.strip():
            st.warning("Please enter a Student ID.")

        else:
            student_data = pd.DataFrame({
                "InternalMarks": [internal_marks]
            })

            predicted = float(model.predict(student_data)[0])

            st.session_state["predicted"] = predicted
            st.session_state["student_id"] = student_id.strip()

            st.session_state.pop("deviation_result", None)

    # Prediction Result
    if "predicted" in st.session_state:

        predicted = st.session_state["predicted"]

        st.divider()
        st.subheader("📈 Prediction Result")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Student ID",
                st.session_state["student_id"]
            )

        with col2:
            st.metric(
                "Predicted External Marks",
                f"{predicted:.2f} / 70"
            )

        st.divider()
        st.subheader("🔎 Deviation Analysis")

        with st.form("deviation_form"):

            actual_marks = st.number_input(
                "Actual External Marks (out of 70)",
                min_value=0.0,
                max_value=70.0,
                value=50.0,
                step=0.5
            )

            check_button = st.form_submit_button(
                "📋 Check Deviation"
            )

        if check_button:

            deviation = abs(actual_marks - predicted)

            st.session_state["deviation_result"] = {
                "actual": actual_marks,
                "deviation": deviation
            }

        if "deviation_result" in st.session_state:

            deviation_data = st.session_state["deviation_result"]
            deviation = deviation_data["deviation"]

            st.markdown("### Analysis Summary")

            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric(
                    "Predicted Marks",
                    f"{predicted:.2f}"
                )

            with col2:
                st.metric(
                    "Actual Marks",
                    f"{deviation_data['actual']:.2f}"
                )

            with col3:
                st.metric(
                    "Absolute Deviation",
                    f"{deviation:.2f}"
                )

            if deviation > 15:
                st.error(
                    "⚠️ FLAGGED FOR REVIEW — The difference is above "
                    "the temporary threshold."
                )

            else:
                st.success(
                    "✅ NORMAL — The difference is within "
                    "the temporary threshold."
                )

            st.caption(
                "Note: The 15-mark threshold is temporary and must be "
                "calibrated using validation data. A flag indicates a need "
                "for human review, not proof of an evaluation issue."
            )

    # Footer
    st.markdown("""
    <div class="footer">
        Student Marks Analysis | Machine Learning Project
    </div>
    """, unsafe_allow_html=True)


# Model Visualization Page
elif page == "Model Visualization":

    st.image(
        "models/decision_tree.png",
        width="stretch"
    )

   

