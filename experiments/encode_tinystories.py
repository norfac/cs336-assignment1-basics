
import time

from cs336_basics.bpe import train_bpe
from cs336_basics.tokenizer import Tokenizer
from cs336_basics.bpe import find_chunk_boundaries
from pathlib import Path
import numpy as np

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

INPUT_TRAIN_DATA_PATH = DATA_DIR / "TinyStoriesV2-GPT4-train.txt"
INPUT_VALID_DATA_PATH = DATA_DIR / "TinyStoriesV2-GPT4-valid.txt"

TOKENIZER_DIR = DATA_DIR / "tokenizers/tinystories_10k"

OUTPUT_TRAIN_PATH = DATA_DIR / "encoded/tinystories_10k/train.bin"
OUTPUT_VALID_PATH = DATA_DIR / "encoded/tinystories_10k/valid.bin"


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

    
    for input_path, output_path, num_chunks in [
            (INPUT_VALID_DATA_PATH, OUTPUT_VALID_PATH, 5),
            (INPUT_TRAIN_DATA_PATH, OUTPUT_TRAIN_PATH, 512),
        ]:

        output_size = 0
        with open(output_path, 'wb') as g:
            with open(input_path, 'rb') as f:
                boundaries = find_chunk_boundaries(f, num_chunks, b"<|endoftext|>")
                
                for i, (start, end) in enumerate(zip(boundaries[:-1], boundaries[1:])):
                    f.seek(start)
                    chunk = f.read(end - start).decode("utf-8")
            
                    print(f"{log_time(start_time)} iter{i} Read raw training data")
                    encoded_tokens = saved_tokenizer.encode(chunk)
                    decoded_txt = saved_tokenizer.decode(encoded_tokens)
                    assert chunk == decoded_txt, f"roundtrip test failed at iter{i}"
                    print(f"{log_time(start_time)} iter{i} Encoding completed")

                    output_size += 2 * len(encoded_tokens)
                    encoded_tokens = np.asanyarray(encoded_tokens, dtype=np.uint16)
                    encoded_tokens.tofile(g)
                    

            assert output_size == OUTPUT_VALID_PATH.stat().st_size, f"output size = {output_size}, on disk saved size = {OUTPUT_VALID_PATH.stat().st_size}"


