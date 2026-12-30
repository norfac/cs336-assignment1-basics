
import cs336_basics.training
import torch
from cs336_basics.model import TransformerLM
from cs336_basics.optimizer import gradient_clipping
from cs336_basics.data import data_loading, save_checkpoint, load_checkpoint
from cs336_basics.inference import generate_text
from cs336_basics.eval import evaluate

from pathlib import Path
import numpy as np

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

INPUT_DATA_PATH = DATA_DIR / "TinyStoriesV2-GPT4-valid.txt"

CHECKPOINT_DIR = Path(__file__).resolve().parents[1] / "checkpoints"
CHECKPOINT_DIR.mkdir(exist_ok=True)
# vocab, merges = train_bpe(input_path, vocab_size, special_tokens)
# tokenizer = cs336_basics.tokenizer.Tokenizer(vocab, merges, special_tokens)


def training_together(train_data, val_data, checkpoint=None, device='cpu', verbose=False):

    # How you prepare the fixed input/target batch.
    ### train the tokenizer
    ## use tokenizer to encode the raw input
    ## get samples using data_loading on encoded input

    ## cofig
    vocab_size = 256
    context_length = 128
    batch_size = 16
    num_layers = 4
    num_steps = 2000
    # data loading
    
    # How you construct the model and initialize its parameters.
    # Tokenizer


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
    if checkpoint is not None:
        curr_step = load_checkpoint(checkpoint, model, optimizer)
    else:
        curr_step = 0

    for step in range(curr_step, curr_step + num_steps):
        x, y = data_loading(
                train_data,
                batch_size,
                context_length,
                device=device,
            )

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

        # 7. Print loss every 50 steps
        if verbose:
            if step % 500 == 0:
                val_loss = evaluate(
                    model, val_data, batch_size,
                    context_length, device
                )

                print(
                    f"Step {step} | "
                    f"Train: {loss.item():.4f} | "
                    f"Val: {val_loss:.4f}"
                )

            
        if (step + 1) % 500 == 0 or step + 1 == num_steps:
            save_checkpoint(
                model,
                optimizer,
                step + 1,
                CHECKPOINT_DIR / f"model_step_{step + 1}.pt"
            )
        
            #prompt = "Once upon a time, there was a little girl named Lily."
            #generated_text = generate_text(
            #    model, prompt, max_new_tokens=200,
            #    temperature=1.0, device=device
            #)
            # print(f"Step {step} | Generated text:\n{generated_text}\n")

        if step == 3000 or step == 4000:
            curr_val_loss = evaluate(model, val_data, batch_size, context_length, device=device)
            print(f"validation loss at step {step}: {curr_val_loss:.6f}")

    return



# script should support
# Ability to configure and control the various model and optimizer hyperparameters.
# Memory-efficient loading of large training and validation datasets with np.memmap.
# Serializing checkpoints to a user-provided path.
# For our first real training run, use byte-level tokenization without BPE. You've already implemented the necessary preprocessing in train_tiny.py.
# Every byte is already a token ID between 0 and 255. No additional tokenizer is needed.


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

#print(train_data.shape, train_data.dtype)
#print(val_data.shape, val_data.dtype)

training_together(train_data, val_data, checkpoint=CHECKPOINT_DIR / "model_step_2000.pt", device='cpu', verbose=True)