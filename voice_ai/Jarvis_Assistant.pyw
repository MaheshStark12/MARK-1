import whisper
import sounddevice as sd
import numpy as np
import scipy.io.wavfile as wav
import requests
import subprocess
import winsound
import keyboard
import json
import os
import time

# ==============================
# CONFIGURATION
# ==============================

WAKE_WORD = "hey jarvis"
MEMORY_FILE = "memory.json"
MODEL_NAME = "tiny"   # CPU optimized

# ==============================
# LOAD WHISPER MODEL (CPU)
# ==============================

print("Loading Whisper model...")
model = whisper.load_model(MODEL_NAME)
print("Whisper loaded.")

# ==============================
# RECORD AUDIO
# ==============================

def record_audio(duration=3, fs=16000):
    print("🎤 Listening...")
    recording = sd.rec(int(duration * fs), samplerate=fs, channels=1, dtype='float32')
    sd.wait()
    wav.write("input.wav", fs, recording)

# ==============================
# ASK OLLAMA
# ==============================

def ask_ollama(prompt):
    url = "http://localhost:11434/api/generate"

    data = {
        "model": "tinyllama",
        "prompt": f"You are Jarvis, a smart and short voice assistant. Reply briefly.\nUser: {prompt}\nAssistant:",
        "stream": False
    }

    response = requests.post(url, json=data)
    return response.json()["response"]

# ==============================
# TEXT TO SPEECH
# ==============================

def speak(text):
    subprocess.run(
        f'echo "{text}" | piper.exe --model en_US-lessac-medium.onnx --output_file output.wav',
        shell=True
    )
    winsound.PlaySound("output.wav", winsound.SND_FILENAME)

# ==============================
# MEMORY STORAGE
# ==============================

def save_memory(user, ai):
    memory = []

    if os.path.exists(MEMORY_FILE):
        with open(MEMORY_FILE, "r") as f:
            memory = json.load(f)

    memory.append({"user": user, "ai": ai})

    with open(MEMORY_FILE, "w") as f:
        json.dump(memory, f, indent=4)

# ==============================
# HANDLE COMMAND
# ==============================

def handle_command():
    speak("Yes Mahesh, I am listening.")
    record_audio(duration=8)

    result = model.transcribe("input.wav")
    command = result["text"].strip()

    print("🧠 Command:", command)

    if not command:
        print("No command detected.")
        return

    ai_response = ask_ollama(command)
    print("🤖 AI:", ai_response)

    save_memory(command, ai_response)
    speak(ai_response)

# ==============================
# MAIN LOOP
# ==============================

print("Jarvis is running in background...")
print("Say 'Hey Jarvis' or press CTRL + J")

while True:

    # HOTKEY ACTIVATION
    if keyboard.is_pressed("ctrl+j"):
        print("⌨️ Hotkey activated")
        handle_command()
        time.sleep(1)

    # WAKE WORD LISTENING
    record_audio(duration=3)
    result = model.transcribe("input.wav")
    text = result["text"].lower().strip()

    print("Heard:", text)

    if WAKE_WORD in text:
        print("Wake word detected!")
        handle_command()

    time.sleep(0.5)
