import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import math


def sequence_logprob(model, tokenizer, device, prompt_text, continuation_text, len_normalize=False):
    """
    Compute the log-probability of a continuation given a prompt.
    Args:
        model: The language model.
        tokenizer: The tokenizer.
        device: Device to run on.
        prompt_text: The prompt string.
        continuation_text: The continuation string whose log-probability we want.
        len_normalize: If True, normalize log-prob by length of continuation.
    Returns:
        log-probability of the continuation given the prompt.
    """
    # Tokenize prompt and continuation
    prompt_ids = tokenizer(prompt_text, return_tensors="pt").input_ids.to(device)
    cont_ids = tokenizer(continuation_text, add_special_tokens=False, return_tensors="pt").input_ids.to(device)

    # Concatenate for single forward pass
    full_ids = torch.cat([prompt_ids, cont_ids], dim=1)

    with torch.no_grad():
        outputs = model(full_ids)
        logits = outputs.logits
        # We need probabilities of each continuation token given previous context.
        # Those correspond to positions aligned with cont_ids, i.e., last len(cont_ids[0]) tokens.
        # For each position t in continuation, look at logits at position (prompt_len + t - 1).
        log_probs = torch.log_softmax(logits, dim=-1)

    prompt_len = prompt_ids.shape[1]
    cont_len = cont_ids.shape[1]

    # Gather per-token log-probabilities
    # Build indices for positions we care about in the logits
    # For token cont_ids[0, i], take log_probs[0, prompt_len + i - 1, cont_ids[0, i]]
    lp_sum = 0.0
    for i in range(cont_len):
        pos = prompt_len + i - 1
        token_id = cont_ids[0, i].item()
        lp_sum += log_probs[0, pos, token_id].item()

    if len_normalize and cont_len > 0:
        lp_sum /= cont_len

    return lp_sum


def main():
    # 1. Load model and tokenizer
    model_name = "openai/gpt-oss-20b"
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    len_normalize = True

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    model.to(device)
    model.eval()

    # 2. Prompt WITHOUT listing options
    prompt = (
        "Task: You will read short stories that describe everyday situations. "
        "Each story will be followed by a multiple-choice question. Read each story "
        "and choose the best answer. Your task is to decide why the character in the "
        "story responds in a certain way.\n\n"
        "Scenario: Bob is having a lunch meeting with his boss, Mr. James. "
        "Mr. James asks Bob: \"Did you like the presentation that I gave at the board meeting yesterday?\" "
        "Bob responds: \"I cannot wait for our trip to Japan next week.\" "
        "Why has Bob responded like this?\n\n"
        "Answer:"
    )

    # 3. Define full option sentences (continuations)
    # Note: Include a leading space so it naturally follows 'Answer:'
    options = {
        "1": " He is excited about the upcoming trip to Japan and does not want to talk about anything else.",
        "2": " He wants to avoid going to Japan next week and wants to discuss it with his boss.",
        "3": " He disliked the talk that his boss gave but does not want to criticize his boss.",
        "4": " He liked the talk that his boss gave but does not want to tell him about it.",
    }

    # 4. Compute sequence log-probabilities
    option_logprobs = {}
    for k, text in options.items():
        lp = sequence_logprob(model, tokenizer, device, prompt, text, len_normalize=len_normalize)
        option_logprobs[k] = lp

    # 6. Report
    if len_normalize:
        print("Length-normalized log-probabilities:")
    else:
        print("Log-probabilities:")
    for k, v in option_logprobs.items():
        print(f"{k}: {v:.4f}")
    
    print("Most probable option:", max(option_logprobs, key=option_logprobs.get))

if __name__ == "__main__":
    main()
