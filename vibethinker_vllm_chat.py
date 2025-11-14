import os
import json
import requests

RESET = "\033[0m"
BOLD = "\033[1m"
DIM = "\033[2m"
CYAN = "\033[36m"
MAGENTA = "\033[35m"
GREEN = "\033[32m"
YELLOW = "\033[33m"

API_URL = os.environ.get("VIBETHINKER_API_URL", "http://127.0.0.1:8000/v1/chat/completions")
MODEL_NAME = os.environ.get("VIBETHINKER_MODEL_NAME", "WeiboAI/VibeThinker-1.5B")


def strip_think(text: str) -> str:
    """
    Hide any R1-style <think> blocks and fall back gracefully
    to something human-readable.
    """
    s = text.strip()
    if not s:
        return s

    # If there's a closing </think>, prefer content after the last one
    if "</think>" in s:
        last_close = s.rfind("</think>")
        after = s[last_close + len("</think>"):].strip()
        if after:
            return after

        # No content after </think> -> remove tags and show everything
        no_tags = s.replace("<think>", "").replace("</think>", "").strip()
        return no_tags or s

    # Only opening tag
    if "<think>" in s:
        before, _sep, _rest = s.partition("<think>")
        before = before.strip()
        if before:
            return before
        no_tags = s.replace("<think>", "").strip()
        return no_tags or s

    # If it clearly looks like meta "let's think" junk, try to trim it off
    lower = s.lower()
    if "let's think step by step" in lower or "let us think step by step" in lower:
        marker = "let's think step by step"
        idx = lower.rfind(marker)
        tail = s[idx + len(marker):].strip()
        if tail:
            return tail

    return s


def looks_meta(text: str) -> bool:
    """
    Heuristic: is this clearly 'meta' reasoning instead of a direct reply?
    """
    lower = text.lower()
    meta_markers = [
        "the user said",
        "the user input",
        "the user's input",
        "we are given",
        "i need to figure out",
        "first i need to",
        "let's see, the user",
        "the problem is that the user",
    ]
    if any(m in lower for m in meta_markers) and len(text) > 80:
        return True
    return False


def basic_reply(user_msg: str) -> str:
    """Fallback reply when the model goes full inner-monologue gremlin."""
    m = user_msg.lower()
    greet_words = ["hi", "hello", "hey", "yo", "wassup", "what's up", "whats up", "sup"]
    if any(w in m for w in greet_words):
        return "Hey! Nice to meet you. I'm your local VibeThinker instance. What do you want to work on?"
    # default generic helper answer
    return "Got it. What would you like help with?"


def chat_loop():
    print(f"{BOLD}{MAGENTA}VibeThinker-1.5B vLLM CLI chat{RESET}")
    print(f"{DIM}type {YELLOW}/exit{DIM} to quit, {YELLOW}/clear{DIM} to reset the conversation.{RESET}\n")

    # Calmer, more grounded assistant style
    messages = [
        {
            "role": "system",
            "content": (
                "You are VibeThinker, a compact reasoning assistant.\n"
                "- Answer in a calm, concise, friendly tone.\n"
                "- Do NOT use hashtags or emojis unless the user does first.\n"
                "- Do NOT claim to be the user or say you share their name.\n"
                "- Do NOT describe your internal reasoning or say things like 'first I need to'.\n"
                "- Just reply naturally and helpfully to whatever the user says."
            ),
        }
    ]

    session = requests.Session()

    while True:
        try:
            user_input = input(f"{CYAN}you › {RESET}").strip()
        except (KeyboardInterrupt, EOFError):
            print(f"\n{DIM}bye!{RESET}")
            break

        if not user_input:
            continue

        cmd = user_input.lower()
        if cmd in {"quit", "exit", "/exit"}:
            print(f"{DIM}bye!{RESET}")
            break

        if cmd in {"clear", "/clear"}:
            messages = messages[:1]
            print(f"{DIM}conversation cleared.{RESET}")
            continue

        messages.append({"role": "user", "content": user_input})

        payload = {
            "model": MODEL_NAME,
            "messages": messages,
            "temperature": 0.25,  # calmer, less rambly
            "top_p": 0.9,
            "max_tokens": 128,    # shorter replies -> faster, but still decent
        }

        print(f"{MAGENTA}vibe › {RESET}", end="", flush=True)

        try:
            resp = session.post(API_URL, json=payload, timeout=600)
        except Exception as e:
            print(f"\n{YELLOW}request error:{RESET} {e}")
            messages.pop()
            continue

        if resp.status_code != 200:
            print(f"\n{YELLOW}API error {resp.status_code}:{RESET} {resp.text[:300]}")
            messages.pop()
            continue

        data = resp.json()
        try:
            content = data["choices"][0]["message"]["content"]
        except Exception:
            print(f"\n{YELLOW}unexpected response:{RESET} {json.dumps(data, indent=2)[:500]}")
            messages.pop()
            continue

        visible = strip_think(content)
        if looks_meta(visible):
            answer = basic_reply(user_input)
        else:
            answer = visible

        messages.append({"role": "assistant", "content": content})
        print(answer + "\n")


if __name__ == "__main__":
    chat_loop()
