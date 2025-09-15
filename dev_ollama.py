import os

from dotenv import load_dotenv
from ollama import Client

load_dotenv()
client = Client(host=os.getenv("OLLAMA_HOST"))


def ask(prompt: str, keep_alive="5m") -> str:
    resp = client.chat(
        model="gemma3",
        messages=[{"role": "user", "content": prompt}],
        keep_alive=keep_alive,
        stream=False
    )
    return resp.message.content
