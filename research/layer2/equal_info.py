"""Static 16-bit Equal-Info Windows (Empirical V2F / Tunstall-with-fallback) tokenizer.

Builds a strictly lossless ``<= 65,536``-entry ``uint16`` byte-string vocabulary by
iteratively splitting the highest-frequency leaf in the training corpus (Tunstall's
variable-to-fixed equal-information rule), retaining parent leaves as fallbacks so
every arbitrary UTF-8 byte sequence encodes deterministically via greedy longest-match
and decodes in O(1) per token with bit-exact SHA-256 fidelity.
"""

from __future__ import annotations

import array
import heapq
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(slots=True)
class EqualInfoCodec:
    """Lossless ``uint16`` variable-to-fixed Equal-Info Windows codec."""

    vocab: list[bytes]
    # Compact trie stored as list of dicts: node_id -> {byte_val: child_node_id}
    _children: list[dict[int, int]]
    # node_id -> token_id (or -1 if internal node without token)
    _tok_at_node: list[int]

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    @classmethod
    def from_vocab(cls, vocab: list[bytes]) -> EqualInfoCodec:
        if len(vocab) < 256 or len(vocab) > 65536:
            raise ValueError(f"vocab_size must be in [256, 65536], got {len(vocab)}")
        for b in range(256):
            if vocab[b] != bytes([b]):
                raise ValueError(f"first 256 vocab entries must be raw single bytes; mismatch at {b}")

        children: list[dict[int, int]] = [{}]
        tok_at_node: list[int] = [-1]
        for tok_id, seq in enumerate(vocab):
            node = 0
            for byte_val in seq:
                nxt = children[node].get(byte_val)
                if nxt is None:
                    nxt = len(children)
                    children[node][byte_val] = nxt
                    children.append({})
                    tok_at_node.append(-1)
                node = nxt
            tok_at_node[node] = tok_id

        return cls(vocab=list(vocab), _children=children, _tok_at_node=tok_at_node)

    @classmethod
    def train(
        cls,
        train_bytes: bytes | memoryview,
        *,
        vocab_size: int = 65536,
        min_child_count: int = 4,
        max_token_bytes: int = 16,
    ) -> EqualInfoCodec:
        """Train an Empirical Equal-Info V2F vocabulary on ``train_bytes``."""
        if vocab_size < 256 or vocab_size > 65536:
            raise ValueError(f"vocab_size must be in [256, 65536], got {vocab_size}")
        if min_child_count < 1:
            raise ValueError(f"min_child_count must be >= 1, got {min_child_count}")
        if max_token_bytes < 1:
            raise ValueError(f"max_token_bytes must be >= 1, got {max_token_bytes}")

        data = bytes(train_bytes)
        n = len(data)
        vocab: list[bytes] = [bytes([b]) for b in range(256)]
        if n == 0 or vocab_size == 256:
            return cls.from_vocab(vocab)

        # Group initial single-byte positions into compact uint32 arrays
        init_pos: list[array.array[int]] = [array.array("I") for _ in range(256)]
        for i, b in enumerate(data):
            init_pos[b].append(i)

        occ: dict[int, array.array[int]] = {}
        heap: list[tuple[int, int]] = []
        for b in range(256):
            cnt = len(init_pos[b])
            if cnt >= min_child_count:
                occ[b] = init_pos[b]
                heap.append((-cnt, b))
        heapq.heapify(heap)

        # Iteratively expand the highest-frequency leaf (Tunstall equal-info rule).
        # Each parent remains in `vocab` as a lossless fallback for unseen continuations.
        while heap and len(vocab) < vocab_size:
            neg_cnt, tok_id = heapq.heappop(heap)
            positions = occ.pop(tok_id, None)
            if positions is None:
                continue
            prefix = vocab[tok_id]
            plen = len(prefix)
            if plen >= max_token_bytes:
                continue

            buckets: dict[int, array.array[int]] = {}
            limit = n - plen
            for pos in positions:
                if pos < limit:
                    nb = data[pos + plen]
                    arr = buckets.get(nb)
                    if arr is None:
                        arr = array.array("I")
                        buckets[nb] = arr
                    arr.append(pos)

            # Sort candidate extensions by descending frequency so budget exhaustion
            # keeps the highest-probability children.
            candidates = sorted(
                ((len(arr), nb, arr) for nb, arr in buckets.items() if len(arr) >= min_child_count),
                key=lambda item: (-item[0], item[1]),
            )
            if not candidates:
                continue

            for child_cnt, nb, child_arr in candidates:
                if len(vocab) >= vocab_size:
                    break
                child_id = len(vocab)
                vocab.append(prefix + bytes([nb]))
                if plen + 1 < max_token_bytes and child_cnt >= min_child_count:
                    occ[child_id] = child_arr
                    heapq.heappush(heap, (-child_cnt, child_id))

        return cls.from_vocab(vocab)

    def encode(self, data: bytes | bytearray | memoryview) -> np.ndarray:
        """Encode raw bytes into a 1-D little-endian ``uint16`` NumPy array."""
        raw = bytes(data) if not isinstance(data, (bytes, bytearray)) else data
        n = len(raw)
        if n == 0:
            return np.empty(0, dtype="<u2")

        children = self._children
        tok_at_node = self._tok_at_node
        root_children = children[0]
        out = array.array("H")

        i = 0
        while i < n:
            node = root_children[raw[i]]
            best_tok = tok_at_node[node]
            best_end = i + 1
            j = i + 1
            while j < n:
                nxt = children[node].get(raw[j])
                if nxt is None:
                    break
                node = nxt
                j += 1
                tok = tok_at_node[node]
                if tok >= 0:
                    best_tok = tok
                    best_end = j
            out.append(best_tok)
            i = best_end

        return np.frombuffer(out, dtype="<u2").copy()

    def decode(self, tokens: np.ndarray | list[int] | tuple[int, ...]) -> bytes:
        """Decode ``uint16`` token IDs back to exact UTF-8/raw bytes."""
        vocab = self.vocab
        if isinstance(tokens, np.ndarray):
            tok_list = tokens.tolist()
        else:
            tok_list = tokens
        return b"".join(vocab[t] for t in tok_list)

    def save(self, path: str | Path) -> None:
        """Persist vocabulary in a compact JSON file (latin-1 byte strings)."""
        payload: dict[str, Any] = {
            "format": "tokpack_equal_info_v1",
            "vocab_size": len(self.vocab),
            "tokens_latin1": [tok.decode("latin-1") for tok in self.vocab],
        }
        Path(path).write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> EqualInfoCodec:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("format") != "tokpack_equal_info_v1":
            raise ValueError(f"unsupported equal-info vocab format: {payload.get('format')!r}")
        vocab = [s.encode("latin-1") for s in payload["tokens_latin1"]]
        return cls.from_vocab(vocab)
