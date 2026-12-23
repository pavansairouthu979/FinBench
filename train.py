from peft import LoraConfig, get_peft_model
import torch
from modeling import load_model, prompt
from dataset import prepared


def train(n=8):
    torch.manual_seed(21)
    base, tok = load_model()
    model = get_peft_model(
        base,
        LoraConfig(
            r=4,
            lora_alpha=8,
            target_modules=["q_proj", "v_proj"],
            task_type="CAUSAL_LM",
        ),
    )
    model.train()
    model.print_trainable_parameters()
    opt = torch.optim.AdamW(model.parameters(), lr=0.0003)
    for i, (q, context, answer) in enumerate(prepared("train", n)):
        prefix = tok.encode(prompt(q, context))
        ids = torch.tensor(
            [
                prefix
                + tok.encode(" " + answer, add_special_tokens=False)
                + [tok.eos_token_id]
            ]
        )
        labels = ids.clone()
        labels[:, : len(prefix)] = -100
        opt.zero_grad()
        loss = model(input_ids=ids, labels=labels, use_cache=False).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        print(i + 1, round(loss.item(), 4), flush=True)
    model.save_pretrained("adapter")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=8)
    train(parser.parse_args().limit)
