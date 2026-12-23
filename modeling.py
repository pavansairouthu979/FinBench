import os, torch
from transformers import AutoTokenizer, AutoModelForCausalLM

torch.set_num_threads(2)


def load_model():
    source = os.getenv("LOCAL_MODEL", "HuggingFaceTB/SmolLM2-135M-Instruct")
    tokenizer = AutoTokenizer.from_pretrained(source)
    model = AutoModelForCausalLM.from_pretrained(source).eval()
    return model, tokenizer


def prompt(q, evidence, demo=""):
    return f"Answer with a number only. Express percentages as fractions.\n{demo}Evidence: {evidence}\nQuestion: {q}\nAnswer:"
