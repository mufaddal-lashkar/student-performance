# Student Performance Prediction System

## Project Overview

The Student Performance Prediction System is a machine
learning-based web application that predicts student final
exam scores based on academic habits, attendance, AI tools
usage, sleep hours and previous GPA.

## Project Objectives

- Predict student examination scores.
- Analyze student study habits.
- Explore the relationship between AI usage and performance.
- Evaluate machine learning model performance.
- Identify important predictive features.
- Provide an interactive Streamlit dashboard.

## Technologies Used

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Matplotlib

## Machine Learning Algorithm

Random Forest Regressor

## Dataset

File name: student_study_habits_ai_impact.csv

The dataset contains 5,000 student records and 8 columns.

### Dataset Columns

| Column | Description |
|--------|-------------|
| Student_ID | Unique student identifier |
| Study_Hours_Per_Day | Daily study hours |
| Attendance_Percentage | Student attendance |
| AI_Tools_Usage_Hours | Time spent using AI tools |
| AI_Usage_Purpose | Purpose of AI usage |
| Sleep_Hours_Per_Night | Nightly sleep duration |
| Previous_GPA | Previous academic GPA |
| Final_Exam_Score | Final examination score |

## Project Features

- Interactive dashboard
- Dataset overview
- Statistical analysis
- Data visualization
- Machine learning model training
- Student performance prediction
- Model evaluation
- Feature importance analysis
- CSV download

## Model Evaluation Metrics

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R-squared (R²)

## Project Structure

```text
Student-Performance-Prediction-System/
├── app.py
├── requirements.txt
├── student_study_habits_ai_impact.csv
├── README.md
└── .gitignore
```

## Installation

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/Student-Performance-Prediction-System.git
```

Navigate to the project folder:

```bash
cd Student-Performance-Prediction-System
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

## Machine Learning Workflow

1. Load the dataset.
2. Clean and preprocess the data.
3. Handle missing values.
4. Encode categorical features.
5. Split data into training and testing sets.
6. Train the Random Forest model.
7. Evaluate model performance.
8. Predict student examination scores.

## Application Pages

- Home
- Dataset Overview
- Data Visualization
- Model Performance
- Student Prediction
- Feature Importance

## Deployment

The application can be deployed using Streamlit Community
Cloud by connecting the GitHub repository.

## Future Improvements

- Compare multiple machine learning algorithms.
- Add additional student performance factors.
- Improve model accuracy through hyperparameter tuning.
- Add downloadable prediction reports.
- Add student performance recommendations.

## Conclusion

This project demonstrates the application of machine learning
and data analytics in education. It provides an interactive
platform for predicting student performance and understanding
the factors associated with examination scores.
