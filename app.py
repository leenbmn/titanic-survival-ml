from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)

# Load the saved model and scaler once (no retraining)
model = joblib.load("titanic_model.pkl")
scaler = joblib.load("scaler.pkl")

numeric_features = ["Pclass", "Age", "SibSp", "Parch", "Fare"]


@app.route("/", methods=["GET", "POST"])
def home():
    result = None
    if request.method == "POST":
        sex = request.form["Sex"]
        port = request.form["Embarked"]

        # Build one row with the same columns the model was trained on
        passenger = pd.DataFrame([{
            "Pclass": int(request.form["Pclass"]),
            "Age": float(request.form["Age"]),
            "SibSp": int(request.form["SibSp"]),
            "Parch": int(request.form["Parch"]),
            "Fare": float(request.form["Fare"]),
            "Sex_female": 1 if sex == "female" else 0,
            "Sex_male": 1 if sex == "male" else 0,
            "Embarked_C": 1 if port == "C" else 0,
            "Embarked_Q": 1 if port == "Q" else 0,
            "Embarked_S": 1 if port == "S" else 0,
        }])

        # Scale the numbers the same way as the training data
        passenger[numeric_features] = scaler.transform(passenger[numeric_features])

        # Send the passenger to the model
        prediction = model.predict(passenger)[0]
        result = "Survived" if prediction == 1 else "Did not survive"

    return render_template("index.html", result=result, form=request.form)


if __name__ == "__main__":
    app.run(debug=True)
