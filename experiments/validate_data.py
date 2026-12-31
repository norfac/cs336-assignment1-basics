from pathlib import Path
import numpy as np
import torch
from cs336_basics.tokenizer import Tokenizer
from cs336_basics.data import data_loading


DATA_DIR = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "encoded"
    / "tinystories_10k"
)


TOKENIZER_DIR = Path(__file__).resolve().parents[1] / "data/tokenizers/tinystories_10k"
vocab_size = 10_000
special_tokens = ["<|endoftext|>"]  
saved_tokenizer = Tokenizer.from_files(
    TOKENIZER_DIR / "vocab.json",
    TOKENIZER_DIR / "merges.json",
    special_tokens=special_tokens
    )


for split in ["train", "valid"]:
    path = DATA_DIR / f"{split}.bin"

    # each uint16 occupies 16 bits = 2 bytes
    # np.memmap defaults to a flat, one-dimensional array when no shape is specified.
    data = np.memmap(path, dtype=np.uint16, mode="r")
    print(f"Split: {split}")
    print(f"Shape: {data.shape}")
    print(f"Dtype: {data.dtype}")
    print(f"File size: {path.stat().st_size:,} bytes")
    print(f"First 20 tokens: {data[:20]}")

    raw_path = DATA_DIR.parents[1] / f"TinyStoriesV2-GPT4-{split}.txt"
    with open(raw_path, "rb") as f:
        raw = f.read(1024 * 1024)

        eot = b"<|endoftext|>"
        first_doc, separator, _ = raw.partition(eot)
        assert separator == eot

        text = (first_doc + separator).decode("utf-8")
        expected_ids = saved_tokenizer.encode(text)

        assert np.array_equal(data[:len(expected_ids)], expected_ids)

        print(f"{split} first document matches!")


    min_id = data.min()
    max_id = data.max()

    print(f"Min token ID: {min_id}")
    print(f"Max token ID: {max_id}")

    assert max_id < 10000

    sample = data[:100].tolist()
    decoded = saved_tokenizer.decode(sample)

    print(f"Decoded text:\n{decoded}")

    batch_size = 4
    context_length = 256

    x, y = data_loading(
        data,
        batch_size=batch_size,
        context_length=context_length,
        device="cpu",
    )

    print(f"x: {x.shape}, {x.dtype}")
    print(f"y: {y.shape}, {y.dtype}")

    assert x.shape == y.shape == (batch_size, context_length)
    assert x.dtype == y.dtype == torch.long
    assert torch.equal(x[:, 1:], y[:, :-1])

    print(f"{split} batch sampling passed!")



