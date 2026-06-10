"""Simple prediction CLI for Student Performance Predictor.

Loads `models/student_model.pkl` and accepts feature values from the
command line (or interactively) to predict a final score.
"""

import argparse
import os
import pickle
import sys

import numpy as np


def load_model(path: str):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model file not found: {path}")
    with open(path, "rb") as f:
        model = pickle.load(f)
    return model


def parse_args():
    parser = argparse.ArgumentParser(description="Predict student final score")
    parser.add_argument("--model", default=os.path.join("..", "models", "student_model.pkl"))
    parser.add_argument("--hours", type=float, help="Hours studied")
    parser.add_argument("--attendance", type=float, help="Attendance percentage")
    parser.add_argument("--previous", type=float, help="Previous score")
    parser.add_argument("--assignments", type=float, help="Assignments completed count")
    return parser.parse_args()


def interactive_input(prompt: str, cast=float, default=None):
    while True:
        try:
            value = input(f"{prompt}{' ['+str(default)+']' if default is not None else ''}: ")
            if value.strip() == "" and default is not None:
                return default
            return cast(value)
        except ValueError:
            print("Invalid value, try again.")


def main():
    args = parse_args()

    model = load_model(args.model)

    if None in (args.hours, args.attendance, args.previous, args.assignments):
        print("Enter feature values (press Enter to use default if shown):")
        hours = interactive_input("Hours studied", float, default=2.0)
        attendance = interactive_input("Attendance (%)", float, default=75.0)
        previous = interactive_input("Previous score", float, default=60.0)
        assignments = interactive_input("Assignments completed", float, default=4.0)
    else:
        hours = args.hours
        attendance = args.attendance
        previous = args.previous
        assignments = args.assignments

    features = np.array([[hours, attendance, previous, assignments]], dtype=float)

    try:
        pred = model.predict(features)
    except Exception as e:
        print("Failed to make prediction:", e)
        sys.exit(1)

    score = float(pred[0])
    print("\nPrediction")
    print("----------")
    print(f"Predicted Final Score: {score:.2f}")


if __name__ == "__main__":
    main()
