import pyttsx3

engine = pyttsx3.init()

def speak(text):
    print("\nAI:", text)
    engine.say(text)
    engine.runAndWait()