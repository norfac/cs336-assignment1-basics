
import time
import torch
from pathlib import Path
import numpy as np
import json
from dataclasses import asdict

import cs336_basics.training
from cs336_basics.model import build_model
from cs336_basics.optimizer import gradient_clipping
from cs336_basics.data import data_loading, save_checkpoint, load_checkpoint
from cs336_basics.inference import generate_text
from cs336_basics.eval import evaluate
from cs336_basics.optimizer import AdamW, learning_rate_schedule
from cs336_basics.config import TrainConfig


ROOT_DIR = Path(__file__).resolve().parents[1]

def load_datasets(data_dir: Path) -> tuple[np.memmap, np.memmap]:
    train_data = np.memmap(data_dir / "train.bin", dtype=np.uint16, mode="r")
    val_data = np.memmap(data_dir / "valid.bin", dtype=np.uint16, mode="r")

    return train_data, val_data



def log_metrics(metrics, output_dir):
    none_val_formatter = lambda v: f"{v:.4f}" if v is not None else "—"
    val_str = none_val_formatter(metrics['val_loss'])
    train_str = none_val_formatter(metrics['train_loss'])

    print(
        f"Step {metrics["step"]} | "
        f"Train: {train_str} | "
        f"Val: {val_str} | "
        f"LR : {metrics['lr']:.3e} | "
        f"{metrics['speed']:.2f}k tok/s "
    )
     # Save to disk
    with open(output_dir / "metrics.jsonl", "a") as f:
        f.write(json.dumps(metrics, allow_nan=False) + "\n")


def train(config, stop_at_step: int | None = None):

    output_dir = ROOT_DIR / config.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
      
    # 1. Set random seeds
    train_rng = np.random.default_rng(config.seed)
    torch.manual_seed(config.seed)
    
    # 2. Load datasets
    train_data, val_data = load_datasets(config.data_dir)

    # 3. Build model
    model = build_model(config)

    # 4. Initialize AdamW

    optimizer = AdamW(
        model.parameters(),
        lr=config.lr_max,
        betas=config.adam_betas,
        eps=config.adam_eps,
        weight_decay=config.weight_decay,
    )
    # 5. Resume from checkpoint if applicable
    if config.resume_from is not None:
        checkpoint = ROOT_DIR / config.resume_from
        start_step = load_checkpoint(checkpoint, model, optimizer, train_rng=train_rng)
    else:
        start_step = 0
        # save_config(config, output_dir)
        config.save_json(output_dir / "config.json")

    # 6. Training loop
    loss_sum = torch.zeros((), device=config.device)
    loss_count = 0

    start_time = curr_time = time.perf_counter()

    for step in range(start_step, config.num_steps):

        # Compute learning rate
        lr = learning_rate_schedule(step, config.lr_max, config.lr_min, config.warmup_steps, config.num_steps)
        
        # Update optimizer learning rate
        for group in optimizer.param_groups:
            group["lr"] = lr

        # Sample batch
        x, y = data_loading(
                    train_data,
                    config.batch_size,
                    config.context_length,
                    device=config.device,
                    rng=train_rng,
                )

        # Clear gradients
        optimizer.zero_grad()
        # Forward pass
        logits = model(x)
        # Compute loss
        loss = cs336_basics.training.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1)).mean()
        # Backpropagation
        loss.backward()
        # Gradient clipping
        gradient_clipping(model.parameters(), max_l2_norm=config.max_l2_norm)
        # Optimizer step
        optimizer.step()

        # Logging
        loss_sum += loss.detach()
        loss_count += 1
        is_final = step + 1 == config.num_steps
        should_log = (step + 1) % config.log_interval == 0 or is_final
        should_eval = (step + 1) % config.eval_interval == 0 or is_final

        if should_log or should_eval:
            curr_time = time.perf_counter()
            elapsed_sec = curr_time - start_time
            
            metrics = {
                "step": step + 1,
                "tokens": (step + 1) * config.tokens_per_step,
                "lr": float(lr),
                "tokens_per_sec": (loss_count * config.tokens_per_step / elapsed_sec),
            }

            metrics["speed"] = metrics["tokens_per_sec"] / 1_000  # unit = k tokens/sec
            metrics["train_loss"] = None
            metrics["val_loss"] = None

            if should_log:
                metrics["train_loss"] = (loss_sum / loss_count).item()
                loss_sum.zero_()
                loss_count = 0

            if should_eval:
                val_rng = np.random.default_rng(config.val_seed)
                metrics["val_loss"] = evaluate(
                    model,
                    val_data,
                    config.eval_batch_size,
                    config.context_length,
                    config.device,
                    num_batches=config.eval_batches,
                    rng=val_rng,
                )

            # Write a single log entry
            log_metrics(metrics, output_dir)

            loss_sum.zero_()
            loss_count = 0
            start_time = time.perf_counter()

    
        # Checkpointing
        if (step + 1) % config.checkpoint_interval == 0 or step + 1 == config.num_steps:
                save_checkpoint(
                    model,
                    optimizer,
                    step + 1,
                    output_dir / f"model_step_{step + 1}.pt",
                    train_rng=train_rng,
                )

        if step + 1 == stop_at_step:
            break

    return


def save_config(config: TrainConfig, output_dir: Path):
    config_dict = asdict(config)
    config_dict["data_dir"] = str(config.data_dir)
    with open(output_dir / "config.json", "w") as f:
        json.dump(config_dict, f, indent=4)


if __name__ == "__main__":

    config = TrainConfig(
    d_model=128,
    num_layers=2,
    num_heads=4,
    d_ff=344,
    batch_size=4,
    total_tokens=100 * 4 * 256,
    checkpoint_interval=50,
    eval_interval=50,
    output_dir="checkpoints/repro_A",
    )
    

    # Run A
    train(config)

    # Run B
     
    config_B = TrainConfig(
        d_model=128,
        num_layers=2,
        num_heads=4,
        d_ff=344,
        batch_size=4,
        total_tokens=100 * 4 * 256,
        checkpoint_interval=50,
        eval_interval=50,
        output_dir="checkpoints/repro_B",
        resume_from="checkpoints/repro_A/model_step_50.pt",
        )
    train(config_B)


    ### sanity check
    #print(f"data_dir = ", config.data_dir)
    #train_data, val_data = load_datasets(config.data_dir)
    #print(train_data.shape)
    #print(val_data.shape)
    #model = build_model(config)
    #print(model)
    #print(sum(p.numel() for p in model.parameters()))
    #x, y = data_loading(
    #    train_data,
    #    batch_size=4,
    #    context_length=config.context_length,
    #    device=config.device,
    #)

    #with torch.no_grad():
    #    logits = model(x)

    #print(logits.shape) # should be batch_size, seq_len, vocab_size
    #assert torch.isfinite(logits).all()
