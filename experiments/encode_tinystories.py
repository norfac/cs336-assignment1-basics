
import time

from cs336_basics.bpe import train_bpe
from cs336_basics.tokenizer import Tokenizer

from pathlib import Path
import numpy as np

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

INPUT_DATA_PATH = DATA_DIR / "TinyStoriesV2-GPT4-train.txt"



TOKENIZER_DIR = DATA_DIR / "tokenizers/tinystories_10k"

if __name__ == "__main__":
    
    vocab_size = 10_000
    special_tokens = ["<|endoftext|>"]  
    saved_tokenizer = Tokenizer.from_files(
            TOKENIZER_DIR / "vocab.json",
            TOKENIZER_DIR / "merges.json",
            special_tokens=special_tokens
        )

    with open(INPUT_DATA_PATH, 'rb') as f:
        raw = f.read(1024 * 1024)

    start_time = time.perf_counter()
    print(f"start time: {start_time:.2f} seconds")

    saved_tokenizer.encode(raw.decode("utf-8"))

    elapsed = time.perf_counter() - start_time
    minutes, seconds = divmod(int(elapsed), 60)
    print(f"[{minutes:02d}:{seconds:02d}] Encoding completed")



