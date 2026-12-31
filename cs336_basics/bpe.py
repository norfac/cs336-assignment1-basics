
import os
import time 
from typing import BinaryIO


def find_chunk_boundaries(
    file: BinaryIO,
    desired_num_chunks: int,
    split_special_token: bytes,
) -> list[int]:
    """
    Chunk the file into parts that can be counted independently.
    May return fewer chunks if the boundaries end up overlapping.
    """
    assert isinstance(split_special_token, bytes), "Must represent special token as a bytestring"

    # Get total file size in bytes
    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)
    chunk_size = file_size // desired_num_chunks
    # Initial guesses for chunk boundary locations, uniformly spaced
    # Chunks start on previous index, don't include last index
    chunk_boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
    chunk_boundaries[-1] = file_size
    mini_chunk_size = 4096  # Read ahead by 4k bytes at a time

    for bi in range(1, len(chunk_boundaries) - 1):
        initial_position = chunk_boundaries[bi]
        file.seek(initial_position)  # Start at boundary guess
        while True:
            mini_chunk = file.read(mini_chunk_size)  # Read a mini chunk
            # If EOF, this boundary should be at the end of the file
            if mini_chunk == b"":
                chunk_boundaries[bi] = file_size
                break
            # Find the special token in the mini chunk
            found_at = mini_chunk.find(split_special_token)
            if found_at != -1:
                chunk_boundaries[bi] = initial_position + found_at
                break
            initial_position += mini_chunk_size

    # Make sure all boundaries are unique, but might be fewer than desired_num_chunks
    return sorted(set(chunk_boundaries))


###### BPE #########
'''
| Stage | Recommended representation |
|---|---|
| Read file from disk | `bytes` |
| Decode text | `str` |
| Regex pre-tokenization | `str` |
| Aggregate identical pre-tokens | `dict[str, int]` |
| Convert unique pre-tokens to UTF-8 | `bytes` |
| Initialize BPE token sequences | `list[bytes]` |
| Perform BPE merges | `list[bytes]` |
| Final vocabulary | `dict[int, bytes]` |
'''
def pre_tokenize(input_path, verbose=False, start_time=None) -> dict[str, int]:
    import regex as re
    PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

    word_count = {}
    with open(input_path, "rb") as f:
        num_processes = 128
        boundaries = find_chunk_boundaries(f, num_processes, b"<|endoftext|>")
        # The following is a serial implementation, but you can parallelize this
        # by sending each start/end pair to a set of processes.
        for i, (start, end) in enumerate(zip(boundaries[:-1], boundaries[1:]), start=1):
            f.seek(start)
            chunk = f.read(end - start).decode("utf-8", errors="ignore").split("<|endoftext|>")
            if verbose and start_time is not None:
                print(f"{log_time(start_time)} Processed {i}/{num_processes} chunks")
                                
            for doc in chunk:
                txt = re.findall(PAT, doc) 
                for word in txt:
                    word_count[word] = word_count.get(word, 0) + 1

                
    return word_count

def initialize_bpe(word_cnt, vocab):
    words = [([vocab[b] for b in word.encode("utf-8")], freq) for word, freq in word_cnt.items()] # list[tuple[list[bytes], int]]
    inverted_index = {} # token pair -> set of word IDs, dict[tuple[bytes, bytes], set[int]]
    pair_count = {} # token pair -> count of occurrences across all words, dict[tuple[bytes, bytes], int]

    for word_id, (tokens, freq) in enumerate(words):
        for i in range(len(tokens)-1):
            pair = (tokens[i], tokens[i+1])
            if pair not in inverted_index:
                inverted_index[pair] = set()
            inverted_index[pair].add(word_id)
            pair_count[pair] = pair_count.get(pair, 0) + freq

    return words, inverted_index, pair_count

def count_pairs(words):
    # words should not contain special token
    cnt = {}
    for word, freq in words:
        tokens = list(word)
        for i in range(len(tokens)-1):
            pair = (tokens[i], tokens[i+1])
            cnt[pair] = cnt.get(pair, 0) + freq
    return cnt 

def get_most_frequent_pair(cnt: dict[tuple[bytes, bytes], int]): 
    if not cnt:
        return None
   
    return max(cnt.items(), key=lambda item: (item[1], item[0]))[0]

def merge_pair(word: list[bytes], pair:tuple[bytes, bytes]):
    
    if pair is None:
        return word
    bigram = pair[0] + pair[1]
    new_word = []
    i = 0
    while i < len(word):
        if (i < len(word) - 1) and (word[i]==pair[0] and word[i+1] == pair[1]):
            new_word.append(bigram)
            #print("add new_tokens: ", bigram)
            i += 2
        else:
            new_word.append(word[i])
            i += 1

    return new_word

def update_bpe(words, pair, inverted_index, pair_count):
    '''
    	Perform incremental bookkeeping for a selected pair, mutable global BPE state
        For each affected word, we need to maintain three invariants:
        - words contains the latest tokenization at the same word ID.
        - pair_count contains the correct weighted pair frequencies.
        - inverted_index contains exactly the word IDs in which each pair occurs.
    '''

    # shallow copy needed for safe iteration
    affected_word_ids = inverted_index.get(pair, set()).copy()

    for word_id in affected_word_ids:
        cnt_before = count_pairs([words[word_id]])
        word, freq = words[word_id]

        new_word = merge_pair(word, pair)
       
        words[word_id] = (new_word, freq)
        cnt_after = count_pairs([words[word_id]])

        for k in cnt_before.keys() | cnt_after.keys():
            pair_count[k] = pair_count.get(k, 0) - (cnt_before.get(k, 0) - cnt_after.get(k, 0))
            if pair_count[k] == 0:
                pair_count.pop(k, None)

        for k in cnt_before.keys() ^ cnt_after.keys(): # set symmetric difference
            if k in cnt_after:
                inverted_index.setdefault(k, set()).add(word_id)
            else:
                inverted_index[k].discard(word_id)
                if not inverted_index[k]:
                    inverted_index.pop(k, None)
            
    return words, inverted_index, pair_count

#### main runner ######
# pre_tokenize() — raw file → Unicode strings → regex splitting → word frequencies.
# initialize_bpe() — unique words → UTF-8 bytes → initial token sequences and pair statistics.
# train_bpe() — iteratively merge byte tokens.

def log_time(start_time):
    elapsed = time.perf_counter() - start_time
    minutes, seconds = divmod(int(elapsed), 60)

    return f"[{minutes:02d}:{seconds:02d}]"

def train_bpe(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: list[str],
    verbose=False,
    **kwargs,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:

    # vocab is the tokenizer's inventory of tokens it can represnt, each assigned a unique interger ID
    # A token ID is an assigned vocabulary label. Initially, IDs 0–255 are deliberately matched to byte values. Added tokens receive new IDs whose meanings come from the vocabulary.
    curr_vocab_size = 256
    vocab = {n: bytes([n]) for n in range(256)}

    if verbose:
        start_time = time.perf_counter()
        print(f"{log_time(start_time)} Start pre-tokenization")
    else:
        start_time = None

    word_cnt = pre_tokenize(input_path, verbose=verbose, start_time=start_time)

    if verbose:
        print(f"{log_time(start_time)} Pre-tokenization completed")
        print(f"{log_time(start_time)} Unique pre-tokens: {len(word_cnt.keys())}")


    words, inverted_index, pair_count = initialize_bpe(word_cnt, vocab)

    if verbose:
        print(f"{log_time(start_time)} BPE initialization completed")

    merges = []
    n_steps = vocab_size - curr_vocab_size - len(special_tokens)  
    
    for i in range(n_steps):
        pair = get_most_frequent_pair(pair_count)
        if pair is None:
            break

        words, inverted_index, pair_count = update_bpe(words, pair, inverted_index, pair_count)
        merges.append(pair)
        vocab[curr_vocab_size] = pair[0] + pair[1]
        curr_vocab_size += 1

        if i % 500 == 0 and verbose:
            print(f"{log_time(start_time)} Merge {i}/{n_steps}   | Active pairs: {len(pair_count.keys())}")


    # append special tokens
    for i in range(len(special_tokens)):
        vocab[curr_vocab_size+i] = special_tokens[i].encode("utf-8")

    if verbose:
        print(f"{log_time(start_time)} Training completed")

    return vocab, merges



if __name__ == "__main__":

    #input_path = '/Users/ada/cs336/assignment1-basics/data/TinyStoriesV2-GPT4-valid.txt'
    input_path = '/Users/ada/cs336/assignment1-basics/data/debug.txt'

    vocab_size = 270
    special_tokens = ["<|endoftext|>"]

    #print(vocab_size)

    vocab, merges = train_bpe(input_path, vocab_size, special_tokens)

    #print("merges: ", merges)

    #print("vocab after merge: ", vocab)