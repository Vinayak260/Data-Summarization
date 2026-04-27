from flask import Flask, render_template, request as req
from huggingface_hub import InferenceClient
import os
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__)

client = InferenceClient(api_key=os.getenv("HF_TOKEN"))

@app.route("/", methods=["GET", "POST"])
def Index():
    return render_template("index.html")

@app.route("/Summarize", methods=["GET", "POST"])
def Summarize():
    if req.method == "POST":
        data = req.form.get("data", "").strip()

        if not data:
            return render_template("index.html", result="Enter text first!")

        try:
            result = client.summarization(
                data,
                model="facebook/bart-large-cnn"
            )

            return render_template("index.html", result=result)

        except Exception as e:
            return render_template("index.html", result=f"Error: {str(e)}")

    return render_template("index.html")


if __name__ == "__main__":
    app.run(debug=True)