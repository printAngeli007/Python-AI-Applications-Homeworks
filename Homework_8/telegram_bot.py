import os
import requests
from dotenv import load_dotenv
from telegram import Update
from telegram.ext import Application, CommandHandler, MessageHandler, ContextTypes, filters

load_dotenv()
TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")
histories = {}
SYSTEM = {"role": "system", "content": "You are a helpful assistant. Answer clearly."}

def ask(messages):
    r = requests.post(
        f"{OLLAMA_URL.rstrip('/')}/api/chat",
        json={"model": MODEL, "messages": messages, "stream": False},
        timeout=180,
    )
    r.raise_for_status()
    return r.json().get("message", {}).get("content", "").strip()

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    histories[update.effective_user.id] = [SYSTEM.copy()]
    await update.message.reply_text("Hello! Chat with my local LLM. Use /reset or /bye.")

async def reset(update: Update, context: ContextTypes.DEFAULT_TYPE):
    histories[update.effective_user.id] = [SYSTEM.copy()]
    await update.message.reply_text("Chat history cleared.")

async def bye(update: Update, context: ContextTypes.DEFAULT_TYPE):
    histories.pop(update.effective_user.id, None)
    await update.message.reply_text("Bye! Chat ended. Send /start to begin again.")

async def message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    uid = update.effective_user.id
    text = (update.message.text or "").strip()
    if text.lower() == "bye":
        await bye(update, context)
        return
    history = histories.setdefault(uid, [SYSTEM.copy()])
    history.append({"role": "user", "content": text})
    await update.message.chat.send_action("typing")
    try:
        answer = ask(history)
    except requests.exceptions.RequestException as e:
        answer = f"Could not reach local Ollama: {e}"
    history.append({"role": "assistant", "content": answer})
    if len(history) > 13:
        histories[uid] = [history[0]] + history[-12:]
    await update.message.reply_text(answer)

def main():
    if not TOKEN:
        raise SystemExit("Set TELEGRAM_BOT_TOKEN in .env first.")
    app = Application.builder().token(TOKEN).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("reset", reset))
    app.add_handler(CommandHandler("bye", bye))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, message))
    print(f"Telegram bot running with local Ollama model: {MODEL}")
    app.run_polling()

if __name__ == "__main__":
    main()
