# Student Performance Predictor

Predict student exam performance from study and academic indicators.

Project structure
- data/: dataset files (student_performance.csv)
- models/: saved model artifacts (student_model.pkl)
- screenshots/: generated plots (heatmap, comparison, actual vs predicted)
- notebooks/: exploratory analysis notebooks
- src/: training and prediction scripts

Features
- Loads and preprocesses student data
- Explores correlations and distributions
- Trains Linear Regression and Random Forest models
- Compares models by MAE and R² and saves the best model
- Provides a CLI to make predictions using the trained model

Technologies
- Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, Pickle

Installation
1. Create a virtual environment (recommended):

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

Dataset
Place your CSV at `data/student_performance.csv` with the columns:
- `Hours_Studied`, `Attendance`, `Previous_Score`, `Assignments`, `Final_Score`

Training
Run the training pipeline to generate plots and save the best model:

```bash
python src/train.py --data data/student_performance.csv --model-output models/student_model.pkl --screenshots-dir screenshots
```

Prediction
Use the CLI to predict a student's final score (interactive if features omitted):

```bash
python src/predict.py --model models/student_model.pkl --hours 5 --attendance 90 --previous 78 --assignments 7
```

Model comparison results
After training, view the images in the `screenshots/` folder:
- `correlation_heatmap.png`
- `model_comparison.png`
- `actual_vs_predicted.png`

Future improvements
- Add cross-validation and hyperparameter tuning (GridSearchCV)
- Expand features (socioeconomic, course difficulty, time-series behavior)
- Add automated unit tests and CI for training/prediction
- Expose a REST API for online predictions

