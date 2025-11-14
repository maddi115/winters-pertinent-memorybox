import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

MODEL_NAME = "WeiboAI/VibeThinker-1.5B"


def main():
    print(f"Loading model: {MODEL_NAME} ...", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        low_cpu_mem_usage=True,
    )

    prompt = "Solve the equation x^2 - 5x + 6 = 0. Show your reasoning step by step."
    messages = [{"role": "user", "content": prompt}]

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer([text], return_tensors="pt").to(model.device)

    gen_cfg = GenerationConfig(
        max_new_tokens=512,
        do_sample=True,
        temperature=0.6,
        top_p=0.95,
        top_k=None,
    )

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            generation_config=gen_cfg,
        )

    # Drop the prompt tokens
    generated_ids = outputs[0, inputs["input_ids"].shape[-1]:]
    response = tokenizer.decode(generated_ids, skip_special_tokens=True)

    print("\n=== VibeThinker-1.5B ===")
    print(response)


if __name__ == "__main__":
    main()
