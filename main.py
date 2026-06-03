from recorder import record_audio
from stt import transcribe_audio
from llm import ask_llm
from tts import speak

conversation_history = []
MIN_CONFIDENCE_LOGPROB = -1.2


def main():
    print("Voice Assistant Started")
    print("Say 'exit' anytime to quit.\n")

    while True:
        success = record_audio()
        if not success:
            continue

        user_text, avg_logprob = transcribe_audio()

        if not user_text:
            speak("Sorry, I did not catch that. Please repeat.")
            continue

        if avg_logprob is not None and avg_logprob < MIN_CONFIDENCE_LOGPROB:
            print(f"Low confidence transcript ({avg_logprob:.2f})")
            speak("Sorry, I did not catch that clearly. Please repeat.")
            continue

        if "exit" in user_text.lower():
            speak("Goodbye")
            break

        conversation_history.append(f"User: {user_text}")
        prompt_text = "\n".join(conversation_history[-8:])

        print("\nThinking...")
        ai_response = ask_llm(prompt_text)

        print("\nAssistant:", ai_response)
        conversation_history.append(f"Assistant: {ai_response}")

        speak(ai_response)


if __name__ == "__main__":
    main()