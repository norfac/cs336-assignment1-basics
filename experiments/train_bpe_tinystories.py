
from time import time

from cs336_basics.bpe import train_bpe
from cs336_basics.tokenizer import Tokenizer

from pathlib import Path
import numpy as np

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

INPUT_DATA_PATH = DATA_DIR / "TinyStoriesV2-GPT4-train.txt"

CHECKPOINT_DIR = Path(__file__).resolve().parents[1] / "checkpoints"
CHECKPOINT_DIR.mkdir(exist_ok=True)


if __name__ == "__main__":

    start_time = time.perf_counter()
    print(f"Training BPE tokenizer on {INPUT_DATA_PATH}...")
    print(f"start time: {start_time:.2f} seconds")

    vocab_size = 270
    special_tokens = ["<|endoftext|>"]

    vocab, merges = train_bpe(INPUT_DATA_PATH, vocab_size, special_tokens)

    Tokenizer(vocab, merges, special_tokens).save_tokenizer(
        CHECKPOINT_DIR / "tokenizer_vocab.json",
        CHECKPOINT_DIR / "tokenizer_merges.json"
    )

    saved_tokenizer = Tokenizer.from_files(
        CHECKPOINT_DIR / "tokenizer_vocab.json",
        CHECKPOINT_DIR / "tokenizer_merges.json",
        special_tokens=special_tokens
    )