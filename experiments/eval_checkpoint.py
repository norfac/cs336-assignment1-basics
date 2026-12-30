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

# load model checkpoint

def eval_checkpoint(model_step, batch_size=50, device='cpu', test_prompt=False):
    vocab_size = 256
    context_length = 128
    batch_size = batch_size
    num_layers = 4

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

    MODEL_NAME = f"model_step_{model_step}.pt"
    current_iteration = load_checkpoint(CHECKPOINT_DIR / MODEL_NAME, model, optimizer)
    assert current_iteration == model_step, f"Expected iteration {model_step}, but got {current_iteration}"

    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    current_iteration = load_checkpoint(CHECKPOINT_DIR / MODEL_NAME, model, optimizer)

    #current_model = load_checkpoint(CHECKPOINT_DIR / MODEL_NAME, model, optimizer)
    assert current_iteration == model_step, f"Expected iteration {model_step}, but got {current_iteration}"
    # print(model.state_dict())
    # evaluate the validation loss of the model
    val_data = np.fromfile(
        DATA_DIR / "TinyStoriesV2-GPT4-valid.txt",
        dtype=np.uint8,
        count=100_000,
    )

    # set the random seed for ensuring every checkpoint sees identical validation batches
    np.random.seed(42)
    val_loss = evaluate(model, val_data, batch_size, context_length, device='cpu', num_batches=20)
    print(f"Validation loss loading checkpoint {MODEL_NAME}: {val_loss:.6f}")

    # generate 200 new tokens from the Lily prompt
    if test_prompt:
        prompt = "Once upon a time, there was a little girl named Lily."
        generated_text = generate_text(
                    model, prompt, max_new_tokens=200,
                    temperature=1.0, device='cpu'
                    )
        print(f"Generated text after loading checkpoint {MODEL_NAME}:\n{generated_text}")


    return val_loss


test_steps = [500, 1000, 2000]
heldout_steps = [1500]


l_500 = eval_checkpoint(500)
l_1000 = eval_checkpoint(1000)
l_2000 = eval_checkpoint(2000)

beta_eff = np.log2((l_500 - l_1000) / (l_1000 - l_2000))
print(f"Effective beta: {beta_eff}")

l_1500_est = l_1000 + (l_1000 - l_500) / (2 ** beta_eff - 1)
print(f"Estimated validation loss at step 1500: {l_1500_est:.6f}")
print(f"Actual validation loss at step 1500: {eval_checkpoint(1500):.6f}")