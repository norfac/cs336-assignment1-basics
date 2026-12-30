import torch

@torch.no_grad()
def generate_text(model, prompt, max_new_tokens=200,
             temperature=1.0, device="cpu"):

    model.eval()

    tokens = torch.tensor(
        list(prompt.encode("utf-8")),
        dtype=torch.long,
        device=device
    ).unsqueeze(0)

    for _ in range(max_new_tokens):
        # 1. Restrict input to context window
        context = tokens[:, -model.max_seq_len:]
        # 2. Forward pass
        logits = model(context)
        # 3. Extract last-position logits
        last_logits = logits[:, -1, :]
        # 4. Apply temperature and softmax
        scaled_logits = last_logits / temperature
        probs = torch.softmax(scaled_logits, dim=-1)
        # 5. Sample using torch.multinomial
        next_token = torch.multinomial(probs, num_samples=1)
        # 6. Append to complete history using torch.cat
        tokens = torch.cat((tokens, next_token), dim=1)

    model.train()

    return bytes(tokens[0].tolist()).decode(
        "utf-8", errors="replace"
    )