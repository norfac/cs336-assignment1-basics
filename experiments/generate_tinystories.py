import torch
from cs336_basics.config import TrainConfig, ROOT_DIR
from cs336_basics.model import build_model
from cs336_basics.tokenizer import Tokenizer

from cs336_basics.inference import generate_text

from pathlib import Path

import json 

RUN_DIR = ROOT_DIR / "checkpoints/bpe_debug"
TOKENIZER_DIR = ROOT_DIR / "data/tokenizers/tinystories_10k"

tokenizer = Tokenizer.from_files(
            TOKENIZER_DIR / "vocab.json",
            TOKENIZER_DIR / "merges.json",
            special_tokens=["<|endoftext|>"],

        )

config = TrainConfig.from_json(RUN_DIR / "config.json")
config.device = "cpu"
model = build_model(config)

checkpoint = torch.load(
    RUN_DIR / "model_step_1000.pt",
    map_location="cpu",
    weights_only=True,
)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()


prompt = "Once upon a time, there was a little girl named Lily."

for temperature in [0.2, 0.5, 0.8, 1.0, 1.5]:
    torch.manual_seed(42)

    text = generate_text(
        model, tokenizer, prompt,
        max_new_tokens=256,
        temperature=temperature,
    )

    print(f"\nTemperature = {temperature}")
    print(text)