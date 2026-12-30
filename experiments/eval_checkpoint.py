import torch
from cs336_basics.model import TransformerLM
from cs336_basics.data import load_checkpoint
from cs336_basics.inference import generate_text
from cs336_basics.eval import evaluate

from pathlib import Path
import numpy as np


DATA_DIR = Path(__file__).resolve().parents[1] / "data"
INPUT_DATA_PATH = DATA_DIR / "TinyStoriesV2-GPT4-valid.txt"
CHECKPOINT_DIR = Path(__file__).resolve().parents[1] / "checkpoints"
MODEL_NAME = "model_step_2000.pt"

# load model checkpoint

## cofig
vocab_size = 256
context_length = 128
batch_size = 16
num_layers = 4
num_steps = 2000
model = TransformerLM(
    vocab_size=vocab_size,
    context_length=context_length,
    d_model=128,
    num_layers=num_layers,
    num_heads=4,
    d_ff=344,
    rope_theta=10000,
)

optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

current_iteration = load_checkpoint(CHECKPOINT_DIR / MODEL_NAME, model, optimizer)

#current_model = load_checkpoint(CHECKPOINT_DIR / MODEL_NAME, model, optimizer)
assert current_iteration == 2000, f"Expected iteration 2000, but got {current_iteration}"  
# print(model.state_dict())
# evaluate the validation loss of the model
val_data = np.fromfile(
    DATA_DIR / "TinyStoriesV2-GPT4-valid.txt",
    dtype=np.uint8,
    count=100_000,
)
val_loss = evaluate(model, val_data, batch_size, context_length, device='cpu', num_batches=20)
print(f"Validation loss after loading checkpoint {MODEL_NAME}: {val_loss:.4f}")

# generate 200 new tokens from the Lily prompt
prompt = "Once upon a time, there was a little girl named Lily."

generated_text = generate_text(
            model, prompt, max_new_tokens=200,
            temperature=1.0, device='cpu'
            )

print(f"Generated text after loading checkpoint {MODEL_NAME}:\n{generated_text}")