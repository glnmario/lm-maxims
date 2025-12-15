# LM Maxims: Pragmatic Reasoning Tests with GPT-OSS-20B

This repository contains a few small scripts for probing a language model (by default, `openai/gpt-oss-20b`) on a simple multiple-choice pragmatic reasoning task.

All scripts use the Hugging Face `transformers` library and PyTorch.

## Installation

```bash
git clone https://github.com/glnmario/lm-maxims.git
cd lm-maxims
python3 -m venv .venv        # optional but recommended
source .venv/bin/activate    # macOS / Linux
pip install -r requirements.txt
```

If needed, authenticate with the Hugging Face Hub so you can load the model (shouldn't be necessary with `openai/gpt-oss-20b`):

```bash
huggingface-cli login
```

## Usage

- `gptoss20b_generate_option_id.py`
  - Asks the model (with a built-in example scenario and options) to think step by step and output reasoning plus a final answer ID (1–4).

  ```bash
  python gptoss20b_generate_option_id.py
  # or with a different model
  python gptoss20b_generate_option_id.py --model org/model-name
  ```

- `gptoss20b_prob_option_id.py`
  - Computes next-token log-probabilities over the four option IDs (1–4) given a prompt that already lists the options.

  ```bash
  python gptoss20b_prob_option_id.py
  ```

- `gptoss20b_prob_option_seq.py`
  - Computes (optionally length-normalized) log-probabilities for full answer sentences, given a prompt that ends in `Answer:`.

  ```bash
  python gptoss20b_prob_option_seq.py
  ```

## Configuration

- All scripts automatically use `mps` on macOS if available, otherwise CPU.
- To change the model, either pass `--model` to `gptoss20b_generate_option_id.py` or edit `model_name` in the other scripts.
- To use your own stories or options, edit the prompt strings directly in each script.
