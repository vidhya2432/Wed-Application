from flask import Flask, request, render_template
import pandas as pd
from google import genai
from dotenv import load_dotenv
import os

# Load API key
load_dotenv()

app = Flask(__name__)

# Configure Gemini client
client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))

MODEL_NAME = "gemini-1.5-flash"

# Load CSV data
df = pd.read_csv("qa_data (1).csv")

# Build context from CSV
context_text = ""
for _, row in df.iterrows():
    context_text += f"Q: {row['question']}\nA: {row['answer']}\n\n"


def ask_gemini(query):
    prompt = f"""
You are a Q&A assistant.

Answer ONLY using the context below.
If the answer is not present, say: No relevant Q&A found.

Context:
{context_text}

Question: {query}
"""

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt
    )

    return response.text.strip()


@app.route("/", methods=["GET", "POST"])
def home():
    answer = ""
    if request.method == "POST":
        query = request.form.get("query")
        answer = ask_gemini(query)

    return render_template("index.html", answer=answer)


if __name__ == "__main__":
    app.run()
