
from flask import Flask, render_template, request, jsonify
from pathlib import Path
from dotenv import load_dotenv
from google import genai
from google.genai import types
import json
import os
import re
import time
import traceback

# =====================================
# 1. PROJECT CONFIGURATION
# =====================================

BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env", override=True)

app = Flask(__name__)

HISTORY_FILE = BASE_DIR / "chat_history.json"

MODEL_NAME = "gemini-3.5-flash-lite"

SYSTEM_INSTRUCTION = """
You are an AI Healthcare Information Assistant.

Instructions:
1. Answer health questions in simple English.
2. Explain common symptoms and possible causes.
3. Provide general health information.
4. Suggest safe home-care measures.
5. Never diagnose diseases.
6. Never prescribe medicines or tablet dosages.
7. Recommend consulting a qualified doctor.
8. For emergencies, advise immediate medical attention.
9. Never invent medical information.
10. Be polite and helpful.

You are not a replacement for a doctor.
"""


# =====================================
# 2. GEMINI AI CHATBOT
# =====================================


def gemini_chatbot(prompt, chat_history=None):

    api_key = os.getenv("GEMINI_API_KEY", "").strip()

    if not api_key:
        raise ValueError("GEMINI_API_KEY missing from .env")

    client = genai.Client(api_key=api_key)

    if chat_history is None:
        chat_history = []

    conversation = []

    for message in chat_history[-10:]:

        role = message.get("role")

        if role not in ["user", "model"]:
            continue

        content = message.get("content", "").strip()

        if content:
            conversation.append(
                types.Content(
                    role=role,
                    parts=[types.Part.from_text(text=content)]
                )
            )

    conversation.append(
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=prompt)]
        )
    )

    # Automatic retry: maximum 3 attempts
    for attempt in range(3):

        try:

            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=conversation,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_INSTRUCTION,
                    temperature=0.6,
                    max_output_tokens=500
                )
            )

            bot_response = response.text

            if not bot_response:
                raise ValueError("Gemini returned an empty response")

            chat_history.append({
                "role": "user",
                "content": prompt
            })

            chat_history.append({
                "role": "model",
                "content": bot_response
            })

            return bot_response, chat_history

        except Exception as exc:

            error_message = str(exc).upper()
            error_code = getattr(exc, "code", None)

            retryable = (
                error_code in [429, 500, 502, 503, 504]
                or any(code in error_message for code in [
                    "429", "500", "502", "503", "504",
                    "UNAVAILABLE",
                    "RESOURCE_EXHAUSTED",
                    "INTERNAL",
                    "DEADLINE_EXCEEDED"
                ])
            )

            if not retryable or attempt == 2:
                raise

            wait_time = 2 * (attempt + 1)

            print(
                f"Gemini temporarily unavailable. "
                f"Retrying in {wait_time} seconds..."
            )

            time.sleep(wait_time)

    raise RuntimeError("Gemini API failed after 3 attempts")



# =====================================
# 3. CHAT HISTORY
# =====================================

def save_chat_history(chat_history):

    with open(HISTORY_FILE, "w", encoding="utf-8") as file:

        json.dump(
            chat_history,
            file,
            indent=4,
            ensure_ascii=False
        )


def load_chat_history():

    try:

        with open(HISTORY_FILE, "r", encoding="utf-8") as file:

            history = json.load(file)

            return history if isinstance(history, list) else []

    except (FileNotFoundError, json.JSONDecodeError):

        return []


# =====================================
# 4. GEMINI API TEST ROUTE
# =====================================

@app.route("/test-gemini")
def test_gemini():

    try:

        api_key = os.getenv("GEMINI_API_KEY", "").strip()

        if not api_key:
            return "Gemini API key missing!", 503

        client = genai.Client(api_key=api_key)

        response = client.models.generate_content(
            model=MODEL_NAME,
            contents="Say Hello"
        )

        return response.text or "Empty response"

    except Exception as exc:

        app.logger.exception("Gemini test failed")

        return (
            f"Error: {type(exc).__name__}: {str(exc)}",
            503
        )


# =====================================
# 5. HOME PAGE
# =====================================

@app.route("/")
def index():

    return render_template("index.html")


# =====================================
# 6. CHAT API
# =====================================

@app.route("/chat", methods=["POST"])
def chat():

    data = request.get_json(silent=True) or {}

    user_input = str(data.get("message", "")).strip()

    if not user_input:

        return jsonify({
            "response": "Please type a message."
        }), 400

    normalized = user_input.lower()

    # Greeting response
    if re.fullmatch(
        r"(?:h+i+|h+o+i+|hello+|hey+)[!., ]*",
        normalized
    ):

        return jsonify({
            "response": "Hello! How can I help with your health concern today?"
        })

    # API key validation
    if not os.getenv("GEMINI_API_KEY", "").strip():

        return jsonify({
            "response": "Gemini API key is missing. Check your .env file."
        }), 503

    chat_history = load_chat_history()

    try:

        response, chat_history = gemini_chatbot(
            user_input,
            chat_history
        )

        save_chat_history(chat_history)

        return jsonify({
            "response": response
        })

    except Exception as exc:

        print("\n========== GEMINI API ERROR ==========")

        print("Error Type:", type(exc).__name__)
        print("Error Details:", str(exc))

        traceback.print_exc()

        print("======================================\n")

        app.logger.exception("Gemini API request failed")

        return jsonify({
            "response": "AI Service Error: "
                        + type(exc).__name__
                        + " - "
                        + str(exc)
        }), 503


# =====================================
# 7. RUN FLASK SERVER
# =====================================

if __name__ == "__main__":

    app.run(debug=True)
