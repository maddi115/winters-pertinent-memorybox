import os
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import requests

AUDIO_DIR = Path(__file__).parent / "audio"

API_URL = os.environ.get("VIBETHINKER_API_URL", "http://127.0.0.1:8000/v1/chat/completions")
MODEL_NAME = os.environ.get("VIBETHINKER_MODEL_NAME", "WeiboAI/VibeThinker-1-5B".replace("-", ".").replace("1.5", "1.5B"))


def log(msg: str) -> None:
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{now}] {msg}", flush=True)


def get_recent_transcripts(minutes: int) -> list[tuple[Path, str]]:
    if not AUDIO_DIR.exists():
        return []

    cutoff = time.time() - minutes * 60
    items: list[tuple[Path, str]] = []

    for path in sorted(AUDIO_DIR.glob("*.txt")):
        try:
            mtime = path.stat().st_mtime
        except OSError:
            continue
        if mtime < cutoff:
            continue
        try:
            text = path.read_text(encoding="utf-8").strip()
        except Exception:
            continue
        if not text:
            continue
        items.append((path, text))

    return items


def build_prompt(chunks: list[tuple[Path, str]]) -> str:
    lines = []
    for path, text in chunks:
        ts = path.stem  # e.g. "2025-11-13_11-24-05" or "test-10s"
        lines.append(f"[{ts}]\n{text}\n")
    return "\n".join(lines)


def call_llm(prompt: str) -> str:
    system_msg = (
        "You are a summarization assistant for a continuous personal audio log.\n"
        "You will be given timestamped transcript chunks from the last N minutes.\n"
        "Summarize what happened, focusing on:\n"
        "- key events\n"
        "- tasks or reminders\n"
        "- ideas / decisions\n"
        "Be concise but structured. If there is a clear todo/reminder, list it."
    )

    messages = [
        {"role": "system", "content": system_msg},
        {
            "role": "user",
            "content": (
                "Here are transcript snippets from the last period of time:\n\n"
                f"{prompt}\n\n"
                "Now summarize them as requested."
            ),
        },
    ]

    payload = {
        "model": "WeiboAI/VibeThinker-1.5B",
        "messages": messages,
        "temperature": 0.3,
        "top_p": 0.9,
        "max_tokens": 256,
    }

    resp = requests.post(API_URL, json=payload, timeout=600)
    resp.raise_for_status()
    data = resp.json()
    return data["choices"][0]["message"]["content"].strip()


def main():
    if len(sys.argv) >= 2:
        try:
            minutes = int(sys.argv[1])
        except ValueError:
            print("Usage: python3 summarize_recent.py [minutes]")
            return
    else:
        minutes = 30  # default

    log(f"collecting transcripts from the last {minutes} minute(s)...")
    chunks = get_recent_transcripts(minutes)
    if not chunks:
        log("no transcripts found in that time window.")
        return

    log(f"found {len(chunks)} transcript file(s).")
    prompt = build_prompt(chunks)

    log("calling local VibeThinker via vLLM API...")
    try:
        summary = call_llm(prompt)
    except Exception as e:
        log(f"ERROR calling LLM: {e}")
        return

    print("\n" + "=" * 80)
    print(f"SUMMARY OF LAST {minutes} MINUTE(S):")
    print("=" * 80)
    print(summary)
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
