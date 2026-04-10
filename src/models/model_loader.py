import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_model(model_name="unsloth/Meta-Llama-3.1-8B-Instruct", dtype=torch.bfloat16, device_map="auto"):
    """Load model and tokenizer."""
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype,
        device_map=device_map,
        trust_remote_code=True,
    )
    model.eval()
    model.requires_grad_(False)

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    return model, tokenizer


def format_prompt(tokenizer, instruction: str) -> str:
    """Format an instruction using the model's chat template."""
    messages = [{"role": "user", "content": instruction}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def tokenize_prompt(tokenizer, instruction: str, device="cuda"):
    """Format and tokenize a prompt, returning input_ids tensor."""
    text = format_prompt(tokenizer, instruction)
    return tokenizer(text, return_tensors="pt").input_ids.to(device)
