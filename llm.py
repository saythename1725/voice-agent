import requests

OLLAMA_URL = "http://localhost:11434/api/generate"

SYSTEM_PROMPT = """
You are a helpful voice assistant.

Rules:
- Reply in 1 or 2 short sentences only.
- Keep answers concise.
- Do not use bullet points.
- Do not give long explanations unless asked.
"""


def ask_llm(conversation_text):
    prompt = f"""{SYSTEM_PROMPT}

Conversation:
{conversation_text}

Assistant:
"""

    payload = {
        "model": "qwen2.5:3b",
        "prompt": prompt,
        "stream": False,
        "options": {
            "num_predict": 50,
            "temperature": 0.7
        }
    }

    response = requests.post(OLLAMA_URL, json=payload, timeout=120)
    response.raise_for_status()
    return response.json()["response"].strip()