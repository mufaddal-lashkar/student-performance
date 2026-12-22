import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# Page configuration
st.set_page_config(
    page_title="Student Performance Prediction",
    page_icon="🎓",
    layout="wide"
)

st.title("🎓 Student Performance Prediction System")
st.markdown(
    "Predict student final exam scores using Machine Learning "
    "based on study habits, attendance, AI usage and sleep."
)

# Load dataset
@st.cache_data
def load_data():
    return pd.read_csv("student_study_habits_ai_impact.csv")

try:
    df = load_data()
except FileNotFoundError:
    st.error(
        "Dataset not found. Please upload "
        "student_study_habits_ai_impact.csv to the project folder."
    )
    st.stop()

# Required columns
required_columns = [
    "Student_ID",
    "Study_Hours_Per_Day",
    "Attendance_Percentage",
    "AI_Tools_Usage_Hours",
    "AI_Usage_Purpose",
    "Sleep_Hours_Per_Night",
    "Previous_GPA",
    "Final_Exam_Score"
]

missing_columns = [
    col for col in required_columns if col not in df.columns
]

if missing_columns:
    st.error(f"Missing dataset columns: {missing_columns}")
    st.stop()

# Define features and target
numeric_features = [
    "Study_Hours_Per_Day",
    "Attendance_Percentage",
    "AI_Tools_Usage_Hours",
    "Sleep_Hours_Per_Night",
    "Previous_GPA"
]

categorical_features = ["AI_Usage_Purpose"]

features = numeric_features + categorical_features
target = "Final_Exam_Score"

# Clean numeric columns
df = df.copy()

for col in numeric_features + [target]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df[categorical_features] = df[categorical_features].replace(
    r"^\s*$", np.nan, regex=True
)

# Remove rows with missing target values
model_df = df.dropna(subset=[target])

X = model_df[features]
y = model_df[target]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Train machine learning model
@st.cache_resource
def train_model(X_train, X_test, y_train, y_test):

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median"))
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features)
        ]
    )

    model = RandomForestRegressor(
        n_estimators=200,
        random_state=42,
        n_jobs=-1
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model)
        ]
    )

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    return pipeline, predictions, mae, rmse, r2


with st.spinner("Training the prediction model..."):
    model, predictions, mae, rmse, r2 = train_model(
        X_train, X_test, y_train, y_test
    )

# Sidebar navigation
st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select a page",
    [
        "Home",
        "Dataset Overview",
        "Data Visualization",
        "Model Performance",
        "Student Prediction",
        "Feature Importance"
    ]
)

# HOME PAGE
if page == "Home":

    st.header("Project Overview")

    st.write("""
    This system predicts student final exam scores using
    a Random Forest Regression machine learning model.

    The model considers study hours, attendance,
    AI tools usage, sleep hours and previous GPA.
    """)

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Students", len(df))
    col2.metric("Average Exam Score", f"{df[target].mean():.2f}")
    col3.metric("R² Score", f"{r2:.3f}")

    st.subheader("Project Objectives")

    st.markdown("""
    - Analyze student study habits.
    - Understand the impact of AI tools on performance.
    - Predict final examination scores.
    - Evaluate machine learning model performance.
    - Identify important factors affecting student scores.
    """)

    st.subheader("Technologies Used")

    st.write("""
    - Python
    - Streamlit
    - Pandas
    - NumPy
    - Scikit-learn
    - Matplotlib
    - Random Forest Regression
    """)

# DATASET OVERVIEW
elif page == "Dataset Overview":

    st.header("Dataset Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Rows", df.shape[0])
    col2.metric("Total Columns", df.shape[1])
    col3.metric("Missing Values", int(df.isnull().sum().sum()))

    st.subheader("Student Dataset")

    st.dataframe(df, use_container_width=True)

    st.subheader("Statistical Summary")

    st.dataframe(df.describe(), use_container_width=True)

    st.subheader("Missing Values")

    st.dataframe(
        df.isnull().sum().rename("Missing Values"),
        use_container_width=True
    )

    st.download_button(
        label="Download Dataset",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="student_dataset.csv",
        mime="text/csv"
    )

# DATA VISUALIZATION
elif page == "Data Visualization":

    st.header("Data Visualization")

    st.subheader("Distribution of Final Exam Scores")

    fig, ax = plt.subplots()
    ax.hist(df[target].dropna(), bins=20, edgecolor="black")
    ax.set_xlabel("Final Exam Score")
    ax.set_ylabel("Number of Students")
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Study Hours vs Final Exam Score")

    fig, ax = plt.subplots()
    ax.scatter(
        df["Study_Hours_Per_Day"],
        df[target],
        alpha=0.4
    )
    ax.set_xlabel("Study Hours Per Day")
    ax.set_ylabel("Final Exam Score")
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Attendance vs Final Exam Score")

    fig, ax = plt.subplots()
    ax.scatter(
        df["Attendance_Percentage"],
        df[target],
        alpha=0.4
    )
    ax.set_xlabel("Attendance Percentage")
    ax.set_ylabel("Final Exam Score")
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("AI Usage vs Final Exam Score")

    fig, ax = plt.subplots()
    ax.scatter(
        df["AI_Tools_Usage_Hours"],
        df[target],
        alpha=0.4
    )
    ax.set_xlabel("AI Tools Usage Hours")
    ax.set_ylabel("Final Exam Score")
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Average Score by AI Usage Purpose")

    avg_scores = df.groupby("AI_Usage_Purpose")[target].mean()

    fig, ax = plt.subplots()
    avg_scores.plot(kind="bar", ax=ax)
    ax.set_ylabel("Average Final Exam Score")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Correlation Heatmap")

    corr = df[numeric_features + [target]].corr()

    fig, ax = plt.subplots(figsize=(9, 6))
    im = ax.imshow(corr, vmin=-1, vmax=1)

    ax.set_xticks(range(len(corr.columns)))
    ax.set_yticks(range(len(corr.columns)))

    ax.set_xticklabels(corr.columns, rotation=45, ha="right")
    ax.set_yticklabels(corr.columns)

    for i in range(len(corr.columns)):
        for j in range(len(corr.columns)):
            ax.text(
                j, i,
                f"{corr.iloc[i, j]:.2f}",
                ha="center",
                va="center"
            )

    fig.colorbar(im, ax=ax)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

# MODEL PERFORMANCE
elif page == "Model Performance":

    st.header("Machine Learning Model Performance")

    st.write("Model Used: Random Forest Regressor")

    col1, col2, col3 = st.columns(3)

    col1.metric("MAE", f"{mae:.2f}")
    col2.metric("RMSE", f"{rmse:.2f}")
    col3.metric("R² Score", f"{r2:.3f}")

    st.subheader("Training and Testing Data")

    st.write(f"Training samples: {len(X_train)}")
    st.write(f"Testing samples: {len(X_test)}")

    st.subheader("Actual vs Predicted Scores")

    fig, ax = plt.subplots()
    ax.scatter(y_test, predictions, alpha=0.5)

    low = min(y_test.min(), predictions.min())
    high = max(y_test.max(), predictions.max())

    ax.plot([low, high], [low, high], linestyle="--")
    ax.set_xlabel("Actual Scores")
    ax.set_ylabel("Predicted Scores")

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Prediction Results")

    results = pd.DataFrame({
        "Actual Score": y_test.to_numpy(),
        "Predicted Score": predictions,
        "Absolute Error": np.abs(y_test.to_numpy() - predictions)
    })

    st.dataframe(results, use_container_width=True)

    st.download_button(
        "Download Prediction Results",
        data=results.to_csv(index=False).encode("utf-8"),
        file_name="prediction_results.csv",
        mime="text/csv"
    )

# STUDENT PREDICTION
elif page == "Student Prediction":

    st.header("Predict Student Performance")

    st.write("Enter the student's details below.")

    purposes = sorted(
        df["AI_Usage_Purpose"].dropna().unique().tolist()
    )

    if not purposes:
        st.error("No AI usage purposes found in the dataset.")
        st.stop()

    with st.form("prediction_form"):

        col1, col2 = st.columns(2)

        with col1:

            study_hours = st.number_input(
                "Study Hours Per Day",
                min_value=0.0,
                max_value=24.0,
                value=4.0,
                step=0.5
            )

            attendance = st.number_input(
                "Attendance Percentage",
                min_value=0.0,
                max_value=100.0,
                value=85.0
            )

            ai_hours = st.number_input(
                "AI Tools Usage Hours",
                min_value=0.0,
                max_value=24.0,
                value=1.0,
                step=0.5
            )

        with col2:

            ai_purpose = st.selectbox(
                "AI Usage Purpose",
                options=purposes
            )

            sleep_hours = st.number_input(
                "Sleep Hours Per Night",
                min_value=0.0,
                max_value=24.0,
                value=8.0,
                step=0.5
            )

            gpa = st.number_input(
                "Previous GPA",
                min_value=0.0,
                max_value=max(10.0, float(df["Previous_GPA"].max())),
                value=float(df["Previous_GPA"].median()),
                step=0.1
            )

        submitted = st.form_submit_button("Predict Score")

    if submitted:

        input_data = pd.DataFrame({
            "Study_Hours_Per_Day": [study_hours],
            "Attendance_Percentage": [attendance],
            "AI_Tools_Usage_Hours": [ai_hours],
            "AI_Usage_Purpose": [ai_purpose],
            "Sleep_Hours_Per_Night": [sleep_hours],
            "Previous_GPA": [gpa]
        })

        predicted_score = model.predict(input_data)[0]

        st.success("Prediction Completed!")

        st.metric(
            "Predicted Final Exam Score",
            f"{predicted_score:.2f}"
        )

        st.info(
            "This is a machine learning estimate, "
            "not a guaranteed examination result."
        )

        st.subheader("Student Input Details")
        st.dataframe(input_data, use_container_width=True)

# FEATURE IMPORTANCE
elif page == "Feature Importance":

    st.header("Feature Importance")

    preprocessor = model.named_steps["preprocessor"]
    regressor = model.named_steps["model"]

    feature_names = preprocessor.get_feature_names_out()
    importances = regressor.feature_importances_

    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importances
    })

    importance_df = importance_df.sort_values(
        by="Importance",
        ascending=False
    )

    st.dataframe(
        importance_df,
        use_container_width=True
    )

    fig, ax = plt.subplots(figsize=(9, 6))

    ax.barh(
        importance_df["Feature"],
        importance_df["Importance"]
    )

    ax.invert_yaxis()
    ax.set_xlabel("Importance")
    ax.set_title("Random Forest Feature Importance")

    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.write(
        "Higher importance indicates that the feature "
        "contributes more to the model's predictions. "
        "It does not establish causation."
    )

# Footer
st.sidebar.markdown("---")
st.sidebar.caption("Student Performance Prediction System")
st.sidebar.caption("Powered by Machine Learning")
