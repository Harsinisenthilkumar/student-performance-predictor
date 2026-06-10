# Student Performance Predictor using Machine Learning

## Project Overview

The Student Performance Predictor is a Machine Learning project that predicts a student's final academic performance based on factors such as study hours, attendance, previous scores, and assignment completion.

This project demonstrates the complete machine learning workflow including data preprocessing, exploratory data analysis (EDA), model training, evaluation, comparison, and prediction.

---

## Features

* Data preprocessing and cleaning
* Exploratory Data Analysis (EDA)
* Correlation Heatmap Visualization
* Linear Regression Model
* Random Forest Regressor Model
* Model Performance Comparison
* Prediction of Student Scores
* Model Saving using Pickle

---

## Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Seaborn
* Scikit-learn
* Pickle

---

## Project Structure

```text
student-performance-predictor/
│
├── data/
│   └── student_performance.csv
│
├── models/
│   └── student_model.pkl
│
├── screenshots/
│   ├── heatmap.png
│   └── model_comparison.png
│
├── src/
│   ├── train.py
│   └── predict.py
│
├── README.md
└── requirements.txt
```

---

## Dataset

The dataset contains student-related academic features including:

* Hours Studied
* Attendance Percentage
* Previous Scores
* Assignment Completion
* Final Exam Score

These features are used to predict overall student performance.

---

## Exploratory Data Analysis

EDA was performed to:

* Understand feature distributions
* Identify correlations between variables
* Visualize relationships using heatmaps
* Analyze factors influencing student performance

---

## Machine Learning Models Used

### 1. Linear Regression

Used as a baseline regression model.

### 2. Random Forest Regressor

Used to improve prediction accuracy through ensemble learning.

---

## Model Evaluation

Evaluation Metrics:

* Mean Absolute Error (MAE)
* R² Score

### Results

| Metric   | Value      |
| -------- | ---------- |
| MAE      | 3.12       |
| R² Score | 0.86 (86%) |

The Random Forest model achieved strong predictive performance with an R² score of 86%.

---

## How to Run

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Train the Model

```bash
python src/train.py
```

### Run Predictions

```bash
python src/predict.py
```

---

## Sample Prediction

Input:

```text
Hours Studied: 8
Attendance: 90
Previous Score: 85
Assignments Completed: 9
```

Output:

```text
Predicted Score: 88.4
```

---

## Key Learnings

Through this project, I learned:

* Data preprocessing techniques
* Exploratory Data Analysis (EDA)
* Feature correlation analysis
* Regression algorithms
* Model evaluation and comparison
* Machine learning workflow implementation
* Model serialization using Pickle

---

## Future Improvements

* Use larger real-world educational datasets
* Implement Hyperparameter Tuning
* Build a Streamlit Web Application
* Deploy the model on AWS
* Add more advanced machine learning models

---

## Author

Harsini S

Computer Science Engineering Student

GitHub: https://github.com/Harsinisenthilkumar
LinkedIn: https://linkedin.com/in/harsini-senthil
