
import time

from cs336_basics.bpe import train_bpe
from cs336_basics.tokenizer import Tokenizer
from cs336_basics.pretokenization_example import find_chunk_boundaries
from pathlib import Path
import numpy as np

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

INPUT_DATA_PATH = DATA_DIR / "TinyStoriesV2-GPT4-valid.txt"

TOKENIZER_DIR = DATA_DIR / "tokenizers/tinystories_10k"


def log_time(start_time):
    elapsed = time.perf_counter() - start_time
    minutes, seconds = divmod(int(elapsed), 60)
    return f"[{minutes:02d}:{seconds:02d}]"

if __name__ == "__main__":
    
    vocab_size = 10_000
    special_tokens = ["<|endoftext|>"]  
    saved_tokenizer = Tokenizer.from_files(
            TOKENIZER_DIR / "vocab.json",
            TOKENIZER_DIR / "merges.json",
            special_tokens=special_tokens
        )

    start_time = time.perf_counter()
    print(f"start time: {start_time:.2f} seconds")
    with open(INPUT_DATA_PATH, 'rb') as f:
        boundaries = find_chunk_boundaries(f, 5, b"<|endoftext|>")
        
        for i, (start, end) in enumerate(zip(boundaries[:-1], boundaries[1:])):
            f.seek(start)
            chunk = f.read(end - start).decode("utf-8", errors="ignore")
      
            
            print(f"{log_time(start_time)} iter{i} Read raw")
            encoded_tokens = saved_tokenizer.encode(chunk)
            decoded_txt = saved_tokenizer.decode(encoded_tokens)
            assert chunk == decoded_txt, f"roundtrip test failed at iter{i}"
            print(f"{log_time(start_time)} iter{i} Encoding completed")




