import joblib
from flask import Flask, render_template, request
from nlp import preprocess

app = Flask(__name__)
model = joblib.load("model.pkl")

@app.route("/", methods=["GET", "POST"])
def home():
    result = ""
    confidence = ""
    complaint = ""
    if request.method == "POST":
        complaint = request.form["complaint"]
        clean = preprocess(complaint)
        result = model.predict([clean])[0]
        confidence = round(model.predict_proba([clean]).max() * 100)
    return render_template("index.html", result=result, confidence=confidence, complaint=complaint)

if __name__ == "__main__":
    app.run(debug=True)