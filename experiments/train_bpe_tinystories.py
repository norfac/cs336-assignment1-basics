
import time

from cs336_basics.bpe import train_bpe
from cs336_basics.tokenizer import Tokenizer

from pathlib import Path
import numpy as np

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

INPUT_DATA_PATH = DATA_DIR / "TinyStoriesV2-GPT4-train.txt"

CHECKPOINT_DIR = Path(__file__).resolve().parents[1] / "data/tokenizers/tinystories_10k/"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":

    start_time = time.perf_counter()
    print(f"Training BPE tokenizer on {INPUT_DATA_PATH}...")
    print(f"start time: {start_time:.2f} seconds")

    vocab_size = 10_000
    special_tokens = ["<|endoftext|>"]

    vocab, merges = train_bpe(INPUT_DATA_PATH, vocab_size, special_tokens, verbose=True)

    print(f"Training completed in {time.perf_counter() - start_time:.2f} seconds")
    print(f"Vocabulary size: {len(vocab)}")
    print(f"Number of merges: {len(merges)}")

    Tokenizer(vocab, merges, special_tokens).save_tokenizer(
        CHECKPOINT_DIR / "vocab.json",
        CHECKPOINT_DIR / "merges.json"
    )
    
    saved_tokenizer = Tokenizer.from_files(
        CHECKPOINT_DIR / "vocab.json",
        CHECKPOINT_DIR / "merges.json",
        special_tokens=special_tokens
    )
