from __future__ import annotations
import json
import regex as re
from typing import Dict, List, Tuple, Union

# Default GPT-4 style regex pattern for splitting text before BPE
GPT4_SPLIT_PATTERN = r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""


def get_stats(ids: List[int], counts: Dict[Tuple[int, int], int] = None) -> Dict[Tuple[int, int], int]:
    """Count frequency of consecutive pairs of integers in a sequence."""
    counts = counts if counts is not None else {}
    for p1, p2 in zip(ids, ids[1:]):
        counts[(p1, p2)] = counts.get((p1, p2), 0) + 1
    return counts


def merge(ids: List[int], pair: Tuple[int, int], idx: int) -> List[int]:
    """Replace all consecutive occurrences of `pair` in `ids` with `idx`."""
    newids = []
    i = 0
    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            newids.append(idx)
            i += 2
        else:
            newids.append(ids[i])
            i += 1
    return newids


class Tokenizer:
    def __init__(self, pattern: str = None):
        self.pattern = pattern or GPT4_SPLIT_PATTERN
        self.compiled_pattern = re.compile(self.pattern)
        
        # Base vocabulary maps byte values (0-255) to bytes
        self.vocab: Dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        # Merge mappings: (token1, token2) -> new_token_id
        self.merges: Dict[Tuple[int, int], int] = {}
        # Special tokens: label string -> token_id
        self.special_tokens: Dict[str, int] = {}
        self.inverse_special_tokens: Dict[int, str] = {}

    def train(self, text: str, vocab_size: int, verbose: bool = False) -> None:
        """Train BPE vocabulary up to target vocab_size on input text."""
        assert vocab_size >= 256, "Vocab size must be at least 256"
        num_merges = vocab_size - 256

        # Split text into chunks using regex pattern
        text_chunks = re.findall(self.compiled_pattern, text)
        # Convert chunks to list of byte sequences (represented as lists of ints)
        ids_list = [list(ch.encode("utf-8")) for ch in text_chunks]

        for i in range(num_merges):
            stats: Dict[Tuple[int, int], int] = {}
            for chunk_ids in ids_list:
                get_stats(chunk_ids, stats)

            if not stats:
                break  # No more adjacent pairs to merge

            # Find the most frequent pair
            best_pair = max(stats, key=stats.get)
            idx = 256 + i

            # Apply merge across all chunks
            ids_list = [merge(chunk_ids, best_pair, idx) for chunk_ids in ids_list]

            self.merges[best_pair] = idx
            self.vocab[idx] = self.vocab[best_pair[0]] + self.vocab[best_pair[1]]

            if verbose:
                print(f"Merge {i+1}/{num_merges}: {best_pair} -> {idx} ({self.vocab[idx]})")

    def register_special_tokens(self, special_tokens: Dict[str, int]) -> None:
        """Register custom special tokens (e.g. {'<|endoftext|>': 10001})."""
        self.special_tokens = special_tokens
        self.inverse_special_tokens = {v: k for k, v in special_tokens.items()}

    def encode_ordinary(self, text: str) -> List[int]:
        """Encode string using BPE without considering special tokens."""
        text_chunks = re.findall(self.compiled_pattern, text)
        ids = []
        for chunk in text_chunks:
            chunk_bytes = chunk.encode("utf-8")
            chunk_ids = list(chunk_bytes)
            
            while len(chunk_ids) >= 2:
                # Find pair present in merges that appeared earliest during training
                stats = get_stats(chunk_ids)
                pair = min(stats, key=lambda p: self.merges.get(p, float("inf")))
                if pair not in self.merges:
                    break  # No more eligible merges
                idx = self.merges[pair]
                chunk_ids = merge(chunk_ids, pair, idx)
                
            ids.extend(chunk_ids)
        return ids

    def encode(self, text: str, allowed_special: Union[str, set] = "all") -> List[int]:
        """Encode text including handling of special tokens."""
        if allowed_special == "all":
            special_set = set(self.special_tokens.keys())
        elif allowed_special == "none":
            special_set = set()
        elif isinstance(allowed_special, set):
            special_set = allowed_special
        else:
            raise ValueError(f"Invalid allowed_special argument: {allowed_special}")

        if not special_set:
            return self.encode_ordinary(text)

        # Regex pattern to match any active special token
        special_pattern = "(" + "|".join(re.escape(tok) for tok in special_set) + ")"
        special_chunks = re.split(special_pattern, text)

        ids = []
        for part in special_chunks:
            if part in self.special_tokens:
                ids.append(self.special_tokens[part])
            elif part:
                ids.extend(self.encode_ordinary(part))
        return ids

    def decode(self, ids: List[int]) -> str:
        """Decode list of token integer IDs back to string."""
        byte_parts = []
        for token_id in ids:
            if token_id in self.vocab:
                byte_parts.append(self.vocab[token_id])
            elif token_id in self.inverse_special_tokens:
                byte_parts.append(self.inverse_special_tokens[token_id].encode("utf-8"))
            else:
                raise ValueError(f"Invalid token ID: {token_id}")

        return b"".join(byte_parts).decode("utf-8", errors="replace")

    def count_tokens(self, text: str) -> int:
        """Fast utility method to return total token count for a piece of text."""
        return len(self.encode(text))

    def save(self, filepath: str) -> None:
        """Save vocabulary, merges, and configuration to disk."""
        data = {
            "version": "0.1.0",
            "pattern": self.pattern,
            "merges": [f"{p1} {p2}" for (p1, p2) in self.merges.keys()],
            "special_tokens": self.special_tokens,
        }
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    @classmethod
    def load(cls, filepath: str) -> Tokenizer:
        """Load tokenizer instance from saved model JSON file."""
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)

        tokenizer = cls(pattern=data.get("pattern"))
        tokenizer.special_tokens = data.get("special_tokens", {})
        tokenizer.inverse_special_tokens = {v: k for k, v in tokenizer.special_tokens.items()}

        merges = {}
        vocab = {i: bytes([i]) for i in range(256)}
        
        idx = 256
        for line in data.get("merges", []):
            p1, p2 = map(int, line.split())
            merges[(p1, p2)] = idx
            vocab[idx] = vocab[p1] + vocab[p2]
            idx += 1

        tokenizer.merges = merges
        tokenizer.vocab = vocab
        return tokenizer
