import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import math

def main():
    # 1. Load model and tokenizer
    model_name = "openai/gpt-oss-20b"
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    model.to(device)
    model.eval()

    # 2. Prompt (includes options)
    prompt = (
        "Task: You will read short stories that describe everyday situations. "
        "Each story will be followed by a multiple-choice question. Read each story "
        "and choose the best answer. Your task is to decide why the character in the "
        "story responds in a certain way. The answer options are 1, 2, 3, or 4.\n\n"
        "Scenario: Bob is having a lunch meeting with his boss, Mr. James. "
        "Mr. James asks Bob: \"Did you like the presentation that I gave at the board meeting yesterday?\" "
        "Bob responds: \"I cannot wait for our trip to Japan next week.\" "
        "Why has Bob responded like this?\n\n"
        "Options:\n"
        "1) He is excited about the upcoming trip to Japan and does not want to talk about anything else.\n"
        "2) He wants to avoid going to Japan next week and wants to discuss it with his boss.\n"
        "3) He disliked the talk that his boss gave but does not want to criticize his boss.\n"
        "4) He liked the talk that his boss gave but does not want to tell him about it.\n\n"
        "Answer: "
    )

    # 3. Encode prompt
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    input_ids = inputs["input_ids"]

    with torch.no_grad():
        # 4. Get logits for the last token
        outputs = model(input_ids)
        logits = outputs.logits[0, -1, :]

    # 5. Map options to token IDs (use last token to avoid space token)
    options = [" 1", " 2", " 3", " 4"]
    option_token_ids = {opt.strip(): tokenizer.encode(opt, add_special_tokens=False)[-1] for opt in options}

    # 6. Extract log-probs
    log_probs = torch.log_softmax(logits, dim=-1)
    option_logprobs = {k: log_probs[tid].item() for k, tid in option_token_ids.items()}

    # 7. Normalise by sum
    probs = {k: math.exp(lp) for k, lp in option_logprobs.items()}
    total = sum(probs.values())
    probs = {k: v / total for k, v in probs.items()}

    # Debug: show actual tokenization
    print("Option token IDs:", option_token_ids)

    # 8. Print results
    print("Log-probabilities:")
    for k, v in option_logprobs.items():
        print(f"{k}: {v:.4f}")

    print("\nNormalised probabilities:")
    for k, v in probs.items():
        print(f"{k}: {v:.3f}")

    print("Most probable option:", max(option_logprobs, key=option_logprobs.get))

if __name__ == "__main__":
    main()
