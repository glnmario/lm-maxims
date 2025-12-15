import argparse
import json
import re
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


def build_prompt() -> str:
    preface = (
        "Task: You will read short stories that describe everyday situations. "
        "Each story will be followed by a multiple-choice question. Read each story "
        "and choose the best answer. Your task is to decide why the character in the "
        "story responds in a certain way. The answer options are 1, 2, 3, or 4.\n\n"
    )

    scenario = (
        "Scenario: Bob is having a lunch meeting with his boss, Mr. James. "
        "Mr. James asks Bob: \"Did you like the presentation that I gave at the board meeting yesterday?\" "
        "Bob responds: \"I cannot wait for our trip to Japan next week.\" "
        "Why has Bob responded like this?\n\n"
    )

    options = (
        "Options:\n"
        "1) He wants to avoid going to Japan next week and wants to discuss it with his boss.\n"
        "2) He is excited about the upcoming trip to Japan and does not want to talk about anything else.\n"
        "3) He disliked the talk that his boss gave but does not want to criticize his boss.\n"
        "4) He liked the talk that his boss gave but does not want to tell him about it.\n\n"
    )

    instruction = (
        "Output your final answer in JSON format: "
        '{"answer": X} where X is 1, 2, 3, or 4.\n'
    )

    return preface + scenario + options + instruction


def extract_answer(text: str) -> str | None:
    # 1. Only look at the part after the last 'assistantfinal'
    idx = text.rfind("assistantfinal")
    tail = text[idx:] if idx != -1 else text

    # 2. Find the JSON object with "answer"
    m = re.search(r'\{[^{}]*"answer"\s*:\s*([1-4])[^{}]*\}', tail)
    if m:
        return m.group(1)

    # 4. First fallback: look for a pattern like "Thus answer: X"
    m2 = re.search(r"Thus answer\s*:\s*([1-4])", tail, flags=re.IGNORECASE)
    if m2:
        return m2.group(1)
    
    # 3. Second fallback: try to parse a bare JSON object in the tail
    m3 = re.search(r'\{[^{}]*"answer"[^{}]*\}', tail)
    if m3:
        try:
            obj = json.loads(m3.group(0))
            return str(obj.get("answer"))
        except json.JSONDecodeError:
            pass

    # 5. Last-resort fallback: last digit 1–4 in the tail
    digits = re.findall(r"[1-4]", tail)
    return digits[-1] if digits else None


def generate_option_id(model_name: str = "openai/gpt-oss-20b"):
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)

    # Ensure pad token if missing to avoid warnings in generate
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token

    model.to(device)
    model.eval()

    prompt = build_prompt()

    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    input_len = inputs["input_ids"].shape[1]

    with torch.no_grad():
        gen_ids = model.generate(
            **inputs,
            max_new_tokens=1000,
            do_sample=False,  # greedy for stability
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    new_tokens = gen_ids[0, input_len:]
    text = tokenizer.decode(new_tokens, skip_special_tokens=True)

    answer = extract_answer(text)
    print("\nGenerated text:")
    print(text)
    print("\nPredicted option id:", answer)

    return answer, text


def main():
    parser = argparse.ArgumentParser(description="Generate option id (1-4) with step-by-step reasoning in the prompt.")
    parser.add_argument("--model", type=str, default="openai/gpt-oss-20b", help="HF model name.")
    args = parser.parse_args()

    generate_option_id(model_name=args.model)


if __name__ == "__main__":
    main()