
import os
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, render_template, request

app = Flask(__name__)

# Load the trained model
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "employee_attrition_model.joblib"

bundle = joblib.load(MODEL_PATH)
model = bundle["model"]
model_columns = bundle["columns"]

# Display model information in the terminal
print("Model loaded successfully!")
print("Model classes:", model.classes_)
print("Number of features:", len(model_columns))
print("Model columns:", model_columns)


@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    error = None

    if request.method == "POST":
        try:
            # Read employee details from the form
            employee = {
                "satisfaction_level": float(
                    request.form["satisfaction_level"]
                ),
                "last_evaluation": float(
                    request.form["last_evaluation"]
                ),
                "number_project": int(
                    request.form["number_project"]
                ),
                "average_montly_hours": int(
                    request.form["average_montly_hours"]
                ),
                "time_spend_company": int(
                    request.form["time_spend_company"]
                ),
                "Work_accident": int(
                    request.form["Work_accident"]
                ),
                "promotion_last_5years": int(
                    request.form["promotion_last_5years"]
                ),
                "Department": request.form["Department"],
                "salary": request.form["salary"],
            }

            # Validate important numeric inputs
            if not 0 <= employee["satisfaction_level"] <= 1:
                raise ValueError(
                    "Satisfaction level must be between 0 and 1."
                )

            if not 0 <= employee["last_evaluation"] <= 1:
                raise ValueError(
                    "Last evaluation must be between 0 and 1."
                )

            if employee["number_project"] < 1:
                raise ValueError(
                    "Number of projects must be at least 1."
                )

            if employee["average_montly_hours"] < 0:
                raise ValueError(
                    "Monthly hours cannot be negative."
                )

            if employee["time_spend_company"] < 0:
                raise ValueError(
                    "Years at the company cannot be negative."
                )

            if employee["Work_accident"] not in (0, 1):
                raise ValueError(
                    "Work accident must be 0 or 1."
                )

            if employee["promotion_last_5years"] not in (0, 1):
                raise ValueError(
                    "Promotion must be 0 or 1."
                )

            # Convert categorical values into one-hot encoded columns
            X = pd.DataFrame([employee])

            X = pd.get_dummies(
                X,
                columns=["Department", "salary"]
            )

            # Ensure the input matches the training feature columns
            X = X.reindex(
                columns=model_columns,
                fill_value=0
            )

            # Make prediction
            result = int(model.predict(X)[0])

            # Calculate probability of leaving, if supported
            leave_probability = None

            if hasattr(model, "predict_proba"):
                probabilities = model.predict_proba(X)[0]
                classes = list(model.classes_)

                if 1 in classes:
                    leave_index = classes.index(1)
                    leave_probability = float(
                        probabilities[leave_index]
                    )

            # Print debugging information in the terminal
            print("\n--- Employee Prediction ---")
            print("Input sent to model:")
            print(X.to_string(index=False))
            print("Predicted class:", result)

            if leave_probability is not None:
                print(
                    "Probability of leaving:",
                    f"{leave_probability:.2%}"
                )

            # Display result on the webpage
            if result == 1:
                prediction = "Likely to leave"

                if leave_probability is not None:
                    prediction += (
                        f" (Probability of leaving: "
                        f"{leave_probability:.1%})"
                    )
            else:
                prediction = "Not predicted to leave"

                if leave_probability is not None:
                    prediction += (
                        f" (Probability of leaving: "
                        f"{leave_probability:.1%})"
                    )

        except ValueError as exc:
            error = str(exc)

        except Exception as exc:
            print("Prediction error:", repr(exc))
            error = (
                "Unable to make prediction. "
                "Please check the input values and model."
            )

    return render_template(
        "index.html",
        prediction=prediction,
        error=error
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG", "true").lower() == "true"
    app.run(host="0.0.0.0", port=port, debug=debug)