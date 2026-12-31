

from typing import Iterable, Iterator
import json
import regex as re
from cs336_basics.bpe import merge_pair


class Tokenizer:
    def __init__(self, vocab: dict[int, bytes], merges: list[tuple[bytes, bytes]], special_tokens: list[str] | None = None):
        self.vocab = vocab # token_id -> token
        self.merges = merges
        self.merges_dict = {pair: i for i, pair in enumerate(merges)}
        self.special_tokens = special_tokens if special_tokens is not None else []
        self.encoded_pretokens = {}

        self.reverse_vocab = {}
        for k, v in vocab.items():
            self.reverse_vocab[v] = k
        
    @classmethod
    def from_files(cls, vocab_filepath, merges_filepath, special_tokens=None):
        # Load vocab from JSON file
        with open(vocab_filepath, "r", encoding="utf-8") as f:
            vocab = json.load(f)
            # Convert keys to integers and values to bytes
            # vocab = {int(k): bytes(v, "utf-8") for k, v in vocab.items()}
            vocab = {int(k): bytes.fromhex(v) for k, v in vocab.items()}
        # Load merges from JSON file
        with open(merges_filepath, "r", encoding="utf-8") as f:
            merges = json.load(f)
            # Convert pairs to bytes
            # merges = [(bytes(a, "utf-8"), bytes(b, "utf-8")) for a, b in merges]
            merges = [(bytes.fromhex(a), bytes.fromhex(b)) for a, b in merges]

        return cls(vocab, merges, special_tokens)

    
    def save_tokenizer(self, vocab_filepath, merges_filepath):
        # Save vocab to JSON file
        with open(vocab_filepath, "w", encoding="utf-8") as f:
            vocab_hex = {k: v.hex() for k, v in self.vocab.items()}
            json.dump(vocab_hex, f)
        # Save merges to JSON file
        with open(merges_filepath, "w", encoding="utf-8") as f:
            merges_hex = [(a.hex(), b.hex()) for a, b in self.merges]
            json.dump(merges_hex, f)

    def pretokenize(self, text: str, num_processes: int = 1) -> list[str]:
        
        PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
        
        if (self.special_tokens is None) or (self.special_tokens == []):
            pieces = re.findall(PAT, text)
            return pieces
        else:       
            alternatives = "|".join(
                re.escape(token)
                for token in sorted(self.special_tokens, key=len, reverse=True)
                )
            pattern = "(" + alternatives + ")"
            pieces = re.split(pattern, text)
            res = []
            for pc in pieces:
                if pc in self.special_tokens:
                    res.append(pc)
                elif pc == '':
                    continue
                else:
                    res.extend(re.findall(PAT, pc))
            
            return res

    
    def encode(self, text: str) -> list[int]:
        # Convert the input text to a sequence of token IDs using the vocab and merges
        # first pre tokenize
        words = self.pretokenize(text, self.vocab) # list[str]
        token_ids = []
        # before applying merges, we need to convert words to bytes since we want list[list[bytes]]
        # words = [[bytes([value]) for value in word.encode("utf-8")] if word not in self.special_tokens else [word.encode("utf-8")] for word in words]

        for word in words:
            if word in self.encoded_pretokens:
                token_id = self.encoded_pretokens[word]
            else:
                # first check if the word is a special token
                if word in self.special_tokens:
                    # token_id = next(k for k, v in self.vocab.items() if v == word.encode("utf-8"))
                    token_id = self.reverse_vocab[word.encode("utf-8")]
                    self.encoded_pretokens[word] = tuple([token_id])
                else:
                    word_bytes = [bytes([v]) for v in word.encode("utf-8")] 
                    for m in self.merges:
                        word_bytes = merge_pair(word_bytes, m)
                        
                    self.encoded_pretokens[word] = tuple([self.reverse_vocab[v] for v in word_bytes])
                    

        for word in words:
            token_ids.extend(self.encoded_pretokens[word])
      
        return token_ids
    
    
    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        for text in iterable:
            yield from self.encode(text)

    def decode(self, token_ids: list[int]) -> str:
        # Convert token IDs back to their corresponding byte sequences using the vocab

        byte_sequence = b"".join(self.vocab[id] for id in token_ids)
        
        # Decode the byte sequence back to a string
        return byte_sequence.decode("utf-8", errors="ignore")