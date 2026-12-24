
import cs336_basics.model, cs336_basics.data, cs336_basics.training
import torch
from cs336_basics.model import TransformerLM
from cs336_basics.optimizer import gradient_clipping



INPUT_DATA_PATH = "/Users/ada/cs336/assignment1-basics/data/TinyStoriesV2-GPT4-valid.txt"

# vocab, merges = train_bpe(input_path, vocab_size, special_tokens)
# # tokenizer = cs336_basics.tokenizer.Tokenizer(vocab, merges, special_tokens)

def training_together():
    # How you construct the model and initialize its parameters.
    # Tokenizer


    model = TransformerLM(
        vocab_size=1000,
        context_length=64,
        d_model=128,
        num_layers=2,
        num_heads=4,
        d_ff=344,
        rope_theta=10000,
    )



    # How you prepare the fixed input/target batch.
    ## train the tokenizer
    ## use tokenizer to encode the raw input
    ## get samples using data_loading on encoded input
    
    # The order of operations in each training step.

    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    for step in range(200):
        # 1. Clear gradients
        optimizer.zero_grad()
        
        # 2. Forward pass
        logits = model(x)
        
        # 3. Compute scalar cross-entropy loss
        loss = cs336_basics.training.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1)).mean()

        # 4. Backpropagation
        loss.backward()

        # 5. Gradient clipping
        gradient_clipping(model.parameters(), max_l2_norm=1.0)
        
        # 6. Optimizer step
        optimizer.step()
        # 7. Print loss every 10 steps
        if step % 10 == 0:
            print(f"Step {step}, Loss: {loss.item()}")
    
    # What you’ll measure to confirm learning.
    # we need to plot the loss vs iteration and we should expect seeing the decreasing loss
    # loss = cross_entropy(logits, targets)

    return



# script should support
# Ability to configure and control the various model and optimizer hyperparameters.
# Memory-efficient loading of large training and validation datasets with np.memmap.
# Serializing checkpoints to a user-provided path.


from pathlib import Path
import numpy as np

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

train_data = np.fromfile(
    DATA_DIR / "TinyStoriesV2-GPT4-train.txt",
    dtype=np.uint8,
    count=2_000_000,
)

val_data = np.fromfile(
    DATA_DIR / "TinyStoriesV2-GPT4-valid.txt",
    dtype=np.uint8,
    count=100_000,
)

np.save(DATA_DIR / "train_bytes.npy", train_data)
np.save(DATA_DIR / "val_bytes.npy", val_data)

print(train_data.shape, train_data.dtype)
print(val_data.shape, val_data.dtype)

print(train_data[:500].tobytes().decode("utf-8", errors="replace"))