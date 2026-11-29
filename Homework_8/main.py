import os
import requests
from dotenv import load_dotenv

load_dotenv()
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")

def ask_model(messages):
    try:
        r = requests.post(
            f"{OLLAMA_URL.rstrip('/')}/api/chat",
            json={"model": OLLAMA_MODEL, "messages": messages, "stream": False},
            timeout=180,
        )
        r.raise_for_status()
        return r.json().get("message", {}).get("content", "").strip()
    except requests.exceptions.ConnectionError:
        return "Cannot connect to Ollama. Make sure Ollama is running."
    except requests.exceptions.Timeout:
        return "The model took too long to respond. Try again."
    except requests.exceptions.RequestException as e:
        return f"Ollama request failed: {e}"

def main():
    print(f"Local LLM chatbot | Model: {OLLAMA_MODEL}")
    print("Type 'Bye' to end the chat.\n")
    messages = [{"role": "system", "content": "You are a helpful assistant. Answer clearly."}]
    while True:
        text = input("You: ").strip()
        if text.lower() == "bye":
            print("Bot: Bye! Have a nice day!")
            break
        if not text:
            continue
        messages.append({"role": "user", "content": text})
        answer = ask_model(messages)
        print(f"Bot: {answer}\n")
        messages.append({"role": "assistant", "content": answer})

if __name__ == "__main__":
    main()
