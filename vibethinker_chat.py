import sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

MODEL_NAME = "WeiboAI/VibeThinker-1.5B"

# Simple ANSI colors
RESET = "\033[0m"
BOLD = "\033[1m"
DIM = "\033[2m"
CYAN = "\033[36m"
MAGENTA = "\033[35m"
GREEN = "\033[32m"
YELLOW = "\033[33m"


def load_model():
    print(f"{DIM}loading {MODEL_NAME} ...{RESET}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        dtype=torch.bfloat16,  # use dtype instead of torch_dtype (no deprecation warning)
        device_map="auto",
        low_cpu_mem_usage=True,
    )

    print(f"{GREEN}✓ model ready{RESET}", flush=True)
    return tokenizer, model


def build_inputs(tokenizer, messages, device):
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    return tokenizer([text], return_tensors="pt").to(device)


def strip_think(text: str) -> str:
    """
    VibeThinker is an R1-style model that likes to emit:
      <think> ... chain-of-thought ... </think> final answer
    We hide the <think> block from the CLI output.
    """
    if "<think>" not in text:
        return text.strip()

    start = text.find("<think>")
    end = text.find("</think>")

    if end != -1:
        # Remove the whole <think>...</think> section
        before = text[:start]
        after = text[end + len("</think>") :]
        cleaned = (before + after).strip()
    else:
        # No closing tag, just cut off from <think> onwards
        cleaned = text[:start].strip()

    return cleaned or "[no visible answer produced]"


def generate_reply(tokenizer, model, messages):
    inputs = build_inputs(tokenizer, messages, model.device)

    gen_cfg = GenerationConfig(
        max_new_tokens=768,
        do_sample=True,
        temperature=0.6,
        top_p=0.95,
        top_k=None,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.eos_token_id,
    )

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            generation_config=gen_cfg,
        )

    new_tokens = outputs[0, inputs["input_ids"].shape[-1]:]
    raw = tokenizer.decode(new_tokens, skip_special_tokens=True)
    return strip_think(raw)


def main():
    print(f"{BOLD}{MAGENTA}VibeThinker-1.5B CLI chat{RESET}")
    print(f"{DIM}type {YELLOW}/exit{DIM} to quit, {YELLOW}/clear{DIM} to reset the conversation.{RESET}\n")

    tokenizer, model = load_model()

    # You can tweak this system prompt for different vibes
    messages = [
        {
            "role": "system",
            "content": (
                "You are VibeThinker, a compact but strong reasoning model. "
                "First, think through problems carefully inside <think>...</think> tags. "
                "Then, after </think>, give a clear, friendly final answer for the user, "
                "without mentioning the tags."
            ),
        }
    ]

    while True:
        try:
            user_input = input(f"{CYAN}you › {RESET}").strip()
        except (KeyboardInterrupt, EOFError):
            print(f"\n{DIM}bye!{RESET}")
            break

        if not user_input:
            continue

        cmd = user_input.lower()
        if cmd in {"/exit", "exit", "quit"}:
            print(f"{DIM}bye!{RESET}")
            break

        if cmd in {"/clear", "clear"}:
            messages = messages[:1]  # keep only system message
            print(f"{DIM}conversation cleared.{RESET}")
            continue

        messages.append({"role": "user", "content": user_input})

        print(f"{MAGENTA}vibe › {RESET}", end="", flush=True)
        try:
            reply = generate_reply(tokenizer, model, messages)
        except RuntimeError as e:
            print(f"\n{YELLOW}runtime error:{RESET} {e}")
            if "CUDA out of memory" in str(e):
                print(
                    f"{DIM}tip: try shorter prompts, fewer tokens, "
                    f"or restart the script after a fresh GPU state.{RESET}"
                )
            messages.pop()  # drop last user msg so convo isn't poisoned
            continue

        messages.append({"role": "assistant", "content": reply})
        print(reply + "\n")


if __name__ == "__main__":
    main()
