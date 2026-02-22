
import os
import json
import chromadb
import requests
import whisper
import sounddevice as sd
import numpy as np
import scipy.io.wavfile as wav
import subprocess
import winsound
import time

from sentence_transformers import SentenceTransformer
from modules.intent_engine import detect_and_execute_intent


# ================= CONFIG =================

MODEL_NAME = "phi3"
PIPER_PATH = "piper.exe"
VOICE_MODEL = "en_US-ryan-medium.onnx"

VECTOR_DB_PATH = "vector_db"
MEMORY_FILE = "memory/memory.json"

MAX_LINES = 250

SLEEP_WORDS = ["sleep", "go to sleep", "shutdown", "exit", "quit"]


# ================= SETUP =================

os.makedirs("memory", exist_ok=True)

if not os.path.exists(MEMORY_FILE):
    with open(MEMORY_FILE, "w") as f:
        json.dump([], f)

# Embeddings
embed_model = SentenceTransformer("all-MiniLM-L6-v2")

# Chroma
client = chromadb.PersistentClient(path=VECTOR_DB_PATH)

knowledge_collection = client.get_or_create_collection(name="knowledge")
memory_collection = client.get_or_create_collection(name="memory")

# Whisper
whisper_model = whisper.load_model("base")


# ================= MEMORY =================

def load_memory():
    with open(MEMORY_FILE, "r") as f:
        return json.load(f)


def save_memory(data):
    with open(MEMORY_FILE, "w") as f:
        json.dump(data, f, indent=2)


def add_memory(text):
    data = load_memory()
    data.append(text)
    save_memory(data)

    embedding = embed_model.encode(text).tolist()

    memory_collection.add(
        documents=[text],
        embeddings=[embedding],
        ids=[str(len(data))]
    )


def search_memory(query):
    embedding = embed_model.encode(query).tolist()

    results = memory_collection.query(
        query_embeddings=[embedding],
        n_results=3
    )

    if results["documents"]:
        return "\n".join(results["documents"][0])

    return ""


# ================= KNOWLEDGE =================

def search_knowledge(query):
    embedding = embed_model.encode(query).tolist()

    results = knowledge_collection.query(
        query_embeddings=[embedding],
        n_results=5
    )

    if results["documents"]:
        return "\n".join(results["documents"][0])

    return ""


# ================= SAFETY =================

def safety_filter(text):
    lines = text.split("\n")

    if len(lines) > MAX_LINES:
        text = "\n".join(lines[:MAX_LINES])

    return text.strip()


# ================= LLM =================

def ask_llm(prompt):

    url = "http://localhost:11434/api/generate"

    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "stream": False
    }

    try:
        response = requests.post(url, json=payload)
        data = response.json()

        if "response" in data:
            return data["response"]

        if "error" in data:
            return f"Model Error: {data['error']}"

        return "AI returned unexpected output."

    except Exception as e:
        return f"Connection Error: {str(e)}"


# ================= VOICE =================

def listen_voice():

    fs = 16000
    duration = 5

    print("🎤 Listening...")

    audio = sd.rec(int(duration * fs), samplerate=fs, channels=1, dtype="int16")
    sd.wait()

    wav.write("input.wav", fs, audio)

    result = whisper_model.transcribe("input.wav")

    text = result["text"].strip()
    print("You:", text)

    return text


def speak(text):

    text = text.strip()

    if not text:
        return

    try:
        winsound.PlaySound(None, winsound.SND_PURGE)
    except:
        pass

    with open("tts.txt", "w", encoding="utf-8") as f:
        f.write(text)

    if os.path.exists("output.wav"):
        try:
            os.remove("output.wav")
        except:
            pass

    cmd = f'{PIPER_PATH} -m {VOICE_MODEL} -f output.wav < tts.txt'
    subprocess.run(cmd, shell=True)

    time.sleep(0.1)

    winsound.PlaySound("output.wav", winsound.SND_FILENAME)


# ================= INPUT =================

def select_input_mode():

    print("\nSelect Input Mode:")
    print("1 → Text")
    print("2 → Voice")

    return input("Choice: ").strip()


def get_input(mode):

    if mode == "2":
        return listen_voice()

    return input("You: ").strip()


# ================= SLEEP =================

def is_sleep_command(text):

    text = text.lower()

    for word in SLEEP_WORDS:
        if word in text:
            return True

    return False


# ================= MAIN =================

def main():

    print("🤖 Jarvis AI Ready (Phi3)")

    mode = select_input_mode()

    while True:

        user_text = get_input(mode)

        if not user_text:
            continue

        # ---------- SLEEP ----------
        if is_sleep_command(user_text):
            print("Jarvis: Going to sleep. Goodbye.")
            speak("Going to sleep. Goodbye.")
            break

        # ---------- INTENT ----------
        intent_response = detect_and_execute_intent(user_text)

        if intent_response:

            if isinstance(intent_response, dict):
                final_text = intent_response.get("message", "")
            else:
                final_text = str(intent_response)

            print("\nJarvis:", final_text)
            speak(final_text)

            add_memory(f"User: {user_text} | Jarvis: {final_text}")
            continue

        # ---------- MEMORY + KNOWLEDGE ----------
        memory_context = search_memory(user_text)
        knowledge_context = search_knowledge(user_text)

        prompt = f"""
You are Jarvis, an intelligent AI assistant.

Knowledge:
{knowledge_context}

Memory:
{memory_context}

User Question:
{user_text}

Instructions:
- Answer directly
- Be natural
- Maximum 2 sentences
- If unknown say you do not know

Jarvis:
"""

        response = ask_llm(prompt)
        response = safety_filter(response)

        print("DEBUG:", response)

        # ---------- INTERNET FALLBACK ----------
        unknown_patterns = [
            "do not know",
            "don't know",
            "not sure",
            "cannot",
            "no information",
            "knowledge cutoff",
            "real-time"
        ]

        text_check = response.lower() if response else ""

        needs_search = (
            not response
            or len(response.strip()) < 5
            or any(p in text_check for p in unknown_patterns)
        )

        if needs_search:

            try:
                from modules.web_search import search_web

                print("🌐 Searching internet...")

                web_result = search_web(user_text)

                if web_result:
                    response = web_result
                else:
                    response = "I could not find information online."

            except Exception as e:
                print("Web search error:", e)
                response = "Internet is not available right now."

        final_text = response.strip()

        print("\nJarvis:", final_text)
        speak(final_text)

        add_memory(f"User: {user_text} | Jarvis: {final_text}")


if __name__ == "__main__":
    main()
