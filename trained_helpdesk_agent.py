import tkinter as tk
from tkinter import messagebox
import speech_recognition as sr
import joblib
import pyttsx3

# Load trained model and vectorizer
vectorizer = joblib.load("vectorizer.pkl")
model = joblib.load("model.pkl")

# Text-to-speech engine
engine = pyttsx3.init()
engine.setProperty('rate', 160)

# Speech recognizer
recognizer = sr.Recognizer()

def listen_and_respond():
    with sr.Microphone() as source:
        recognizer.adjust_for_ambient_noise(source)
        status_label.config(text="🎙️ Listening...")
        try:
            audio = recognizer.listen(source, timeout=5)
            text = recognizer.recognize_google(audio)
            user_input.set(text)
            respond_to_query(text)
        except sr.WaitTimeoutError:
            status_label.config(text="⏳ No speech detected.")
            user_input.set("")
            response_output.set("No speech detected.")
        except sr.UnknownValueError:
            status_label.config(text="❌ Could not understand the audio.")
            user_input.set("")
            response_output.set("Sorry, I didn't catch that.")
        except Exception as e:
            status_label.config(text="⚠️ Error occurred.")
            response_output.set(str(e))

def respond_to_query(text):
    try:
        vec = vectorizer.transform([text])
        prediction = model.predict(vec)[0]
        response_output.set(prediction)
        engine.say(prediction)
        engine.runAndWait()
        status_label.config(text="✅ Response ready.")
    except Exception as e:
        response_output.set("Error in prediction.")
        status_label.config(text="⚠️ Prediction error.")
        print(e)

# --- UI Setup ---
root = tk.Tk()
root.title("🎧 HelpDesk Voice Agent")
root.geometry("500x300")
root.configure(bg="#1e1e2f")

tk.Label(root, text="HelpDesk Voice Assistant", font=("Helvetica", 16), bg="#1e1e2f", fg="white").pack(pady=10)

user_input = tk.StringVar()
response_output = tk.StringVar()

tk.Label(root, text="🗣️ You Said:", font=("Helvetica", 12), bg="#1e1e2f", fg="lightgreen").pack()
tk.Entry(root, textvariable=user_input, width=50, font=("Helvetica", 12)).pack(pady=5)

tk.Label(root, text="🤖 Agent Response:", font=("Helvetica", 12), bg="#1e1e2f", fg="skyblue").pack()
tk.Entry(root, textvariable=response_output, width=50, font=("Helvetica", 12)).pack(pady=5)

status_label = tk.Label(root, text="Idle", font=("Helvetica", 10), bg="#1e1e2f", fg="gray")
status_label.pack(pady=10)

listen_button = tk.Button(root, text="🎙️ Start Listening", font=("Helvetica", 12), command=listen_and_respond, bg="green", fg="white")
listen_button.pack(pady=10)

root.mainloop()
