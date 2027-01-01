"""Phase 1 matched-65k uint16 tokenizers for Layer 2 research.

Implements three strictly lossless ``<= 65,536``-vocab ``uint16`` arms:
- ``BPECodec`` (Arm A control): Byte-Level BPE with GPT-2 whitespace pre-tokenization.
- ``SuperBPECodec`` (Arm C): Two-stage SuperBPE — pre-tokenized BPE up to
  ``stage1_vocab``, then cross-whitespace BPE merges up to ``vocab_size``.
- ``EIWv2Codec`` (Arm B-v2): Boundary-aligned 16-bit Equal-Info Windows
  (Tunstall variable-to-fixed trie) rooted only at pre-token boundaries so
  vocab budget is not wasted on phase-shifted mid-word substrings.
"""

from __future__ import annotations

import array
import heapq
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import regex

GPT2_PAT = regex.compile(
    r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
)


def split_utf8_bytes(data: bytes | bytearray | memoryview) -> list[bytes]:
    """Partition arbitrary bytes into GPT-2 pre-token segments losslessly.

    Valid UTF-8 is split directly via ``GPT2_PAT``. If invalid UTF-8 byte sequences
    appear, they are emitted as single-byte segments so concatenation always equals
    the original bytes exactly.
    """
    raw = bytes(data) if not isinstance(data, bytes) else data
    if not raw:
        return []
    try:
        text = raw.decode("utf-8")
        return [m.encode("utf-8") for m in GPT2_PAT.findall(text)]
    except UnicodeDecodeError:
        out: list[bytes] = []
        n = len(raw)
        i = 0
        while i < n:
            j = i
            while j < n:
                # Decode longest valid UTF-8 chunk starting at i
                b = raw[j]
                if b < 0x80:
                    j += 1
                    continue
                if 0xC2 <= b <= 0xDF:
                    step = 2
                elif 0xE0 <= b <= 0xEF:
                    step = 3
                elif 0xF0 <= b <= 0xF4:
                    step = 4
                else:
                    break
                if j + step > n:
                    break
                try:
                    raw[j : j + step].decode("utf-8")
                except UnicodeDecodeError:
                    break
                j += step
            if j > i:
                chunk_text = raw[i:j].decode("utf-8")
                out.extend(m.encode("utf-8") for m in GPT2_PAT.findall(chunk_text))
                i = j
            else:
                out.append(raw[i : i + 1])
                i += 1
        return out


def _pair_key(a: int, b: int) -> int:
    return (a << 16) | b


def _unpack_pair(key: int) -> tuple[int, int]:
    return key >> 16, key & 0xFFFF


def _word_pair_counts(word: list[int]) -> dict[int, int]:
    pc: dict[int, int] = {}
    for i in range(len(word) - 1):
        k = _pair_key(word[i], word[i + 1])
        pc[k] = pc.get(k, 0) + 1
    return pc


def _merge_word(word: list[int], a: int, b: int, new_id: int) -> list[int]:
    out: list[int] = []
    i = 0
    n = len(word)
    while i < n:
        if i + 1 < n and word[i] == a and word[i + 1] == b:
            out.append(new_id)
            i += 2
        else:
            out.append(word[i])
            i += 1
    return out


def _train_bpe_on_word_counts(
    word_counts: dict[tuple[int, ...], int],
    *,
    start_vocab_size: int,
    target_vocab_size: int,
    min_pair_count: int = 2,
) -> tuple[list[tuple[int, int]], dict[tuple[int, ...], list[int]]]:
    """Run exact heap-accelerated BPE merges over a multiset of token-id tuples."""
    words: list[list[int]] = [list(w) for w in word_counts]
    counts: list[int] = list(word_counts.values())
    orig_keys: list[tuple[int, ...]] = list(word_counts)

    pair_counts: dict[int, int] = {}
    pair_words: dict[int, set[int]] = {}
    for wid, (w, cnt) in enumerate(zip(words, counts)):
        if len(w) < 2:
            continue
        for i in range(len(w) - 1):
            k = _pair_key(w[i], w[i + 1])
            pair_counts[k] = pair_counts.get(k, 0) + cnt
            s = pair_words.get(k)
            if s is None:
                pair_words[k] = {wid}
            else:
                s.add(wid)

    heap: list[tuple[int, int]] = [
        (-cnt, k) for k, cnt in pair_counts.items() if cnt >= min_pair_count
    ]
    heapq.heapify(heap)

    merges: list[tuple[int, int]] = []
    next_id = start_vocab_size
    while heap and next_id < target_vocab_size:
        neg_cnt, key = heapq.heappop(heap)
        cur_cnt = pair_counts.get(key, 0)
        if cur_cnt != -neg_cnt or cur_cnt < min_pair_count:
            continue

        a, b = _unpack_pair(key)
        merges.append((a, b))
        wids = pair_words.pop(key, None)
        pair_counts[key] = 0
        if not wids:
            next_id += 1
            continue

        changed_keys: set[int] = set()
        for wid in wids:
            w = words[wid]
            if len(w) < 2:
                continue
            # Check if (a, b) is still present before paying update cost
            found = False
            for i in range(len(w) - 1):
                if w[i] == a and w[i + 1] == b:
                    found = True
                    break
            if not found:
                continue

            cnt = counts[wid]
            old_pc = _word_pair_counts(w)
            for ok, oc in old_pc.items():
                pair_counts[ok] = pair_counts.get(ok, 0) - oc * cnt
                if ok != key:
                    changed_keys.add(ok)
                    ws = pair_words.get(ok)
                    if ws is not None:
                        ws.discard(wid)

            new_w = _merge_word(w, a, b, next_id)
            words[wid] = new_w

            new_pc = _word_pair_counts(new_w)
            for nk, nc in new_pc.items():
                pair_counts[nk] = pair_counts.get(nk, 0) + nc * cnt
                changed_keys.add(nk)
                ws = pair_words.get(nk)
                if ws is None:
                    pair_words[nk] = {wid}
                else:
                    ws.add(wid)

        for ck in changed_keys:
            cc = pair_counts.get(ck, 0)
            if cc >= min_pair_count:
                heapq.heappush(heap, (-cc, ck))

        next_id += 1

    encoded_map = {orig_keys[i]: words[i] for i in range(len(orig_keys))}
    return merges, encoded_map


def _encode_seq_bpe(seq: list[int], merges_rank: dict[int, int]) -> list[int]:
    """Apply BPE merges to a short token sequence in exact merge-rank order."""
    if len(seq) < 2:
        return seq
    toks = list(seq)
    while len(toks) >= 2:
        best_rank = 1 << 30
        best_key = -1
        for i in range(len(toks) - 1):
            k = _pair_key(toks[i], toks[i + 1])
            r = merges_rank.get(k)
            if r is not None and r < best_rank:
                best_rank = r
                best_key = k
        if best_key < 0:
            break
        a, b = _unpack_pair(best_key)
        new_id = best_rank
        out: list[int] = []
        i = 0
        n = len(toks)
        while i < n:
            if i + 1 < n and toks[i] == a and toks[i + 1] == b:
                out.append(new_id)
                i += 2
            else:
                out.append(toks[i])
                i += 1
        toks = out
    return toks


def _encode_stream_bpe_heap(stream: list[int], merges_rank: dict[int, int]) -> list[int]:
    """Apply BPE merges across a long flat token stream in exact merge-rank order.

    Uses an array-backed doubly-linked list plus a min-heap keyed by merge rank.
    """
    n = len(stream)
    if n < 2 or not merges_rank:
        return list(stream)

    toks = list(stream)
    prev_idx = [-1] + list(range(n - 1))
    next_idx = list(range(1, n)) + [-1]

    heap: list[tuple[int, int, int, int]] = []
    for i in range(n - 1):
        a = toks[i]
        b = toks[i + 1]
        r = merges_rank.get(_pair_key(a, b))
        if r is not None:
            heap.append((r, i, a, b))
    heapq.heapify(heap)

    while heap:
        new_id, pos, a, b = heapq.heappop(heap)
        if toks[pos] != a:
            continue
        nxt = next_idx[pos]
        if nxt == -1 or toks[nxt] != b:
            continue

        # Merge pos + nxt -> new_id
        toks[pos] = new_id
        toks[nxt] = -1
        r_idx = next_idx[nxt]
        next_idx[pos] = r_idx
        if r_idx != -1:
            prev_idx[r_idx] = pos

        l_idx = prev_idx[pos]
        if l_idx != -1:
            la = toks[l_idx]
            lr = merges_rank.get(_pair_key(la, new_id))
            if lr is not None:
                heapq.heappush(heap, (lr, l_idx, la, new_id))

        if r_idx != -1:
            rb = toks[r_idx]
            rr = merges_rank.get(_pair_key(new_id, rb))
            if rr is not None:
                heapq.heappush(heap, (rr, pos, new_id, rb))

    return [t for t in toks if t != -1]


def _build_vocab_from_merges(merges: list[tuple[int, int]]) -> list[bytes]:
    vocab: list[bytes] = [bytes([b]) for b in range(256)]
    for a, b in merges:
        vocab.append(vocab[a] + vocab[b])
    return vocab


@dataclass(slots=True)
class BPECodec:
    """Arm A control: Byte-Level BPE with GPT-2 whitespace pre-tokenization."""

    merges: list[tuple[int, int]]
    vocab: list[bytes]
    _merges_rank: dict[int, int]
    _seg_cache: dict[bytes, tuple[int, ...]]

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    @classmethod
    def from_merges(cls, merges: list[tuple[int, int]]) -> BPECodec:
        if 256 + len(merges) > 65536:
            raise ValueError(f"vocab_size must be <= 65536, got {256 + len(merges)}")
        vocab = _build_vocab_from_merges(merges)
        merges_rank = {_pair_key(a, b): 256 + idx for idx, (a, b) in enumerate(merges)}
        return cls(merges=list(merges), vocab=vocab, _merges_rank=merges_rank, _seg_cache={})

    @classmethod
    def train(
        cls,
        train_bytes: bytes | memoryview,
        *,
        vocab_size: int = 65536,
        min_pair_count: int = 2,
    ) -> BPECodec:
        if vocab_size < 256 or vocab_size > 65536:
            raise ValueError(f"vocab_size must be in [256, 65536], got {vocab_size}")
        raw = bytes(train_bytes)
        if not raw or vocab_size == 256:
            return cls.from_merges([])

        word_counts: dict[tuple[int, ...], int] = {}
        for seg in split_utf8_bytes(raw):
            k = tuple(seg)
            word_counts[k] = word_counts.get(k, 0) + 1

        merges, _ = _train_bpe_on_word_counts(
            word_counts,
            start_vocab_size=256,
            target_vocab_size=vocab_size,
            min_pair_count=min_pair_count,
        )
        return cls.from_merges(merges)

    def _encode_segment(self, seg: bytes) -> tuple[int, ...]:
        cached = self._seg_cache.get(seg)
        if cached is not None:
            return cached
        res = tuple(_encode_seq_bpe(list(seg), self._merges_rank))
        if len(self._seg_cache) < 250_000:
            self._seg_cache[seg] = res
        return res

    def encode(self, data: bytes | bytearray | memoryview) -> np.ndarray:
        raw = bytes(data) if not isinstance(data, bytes) else data
        if not raw:
            return np.empty(0, dtype="<u2")
        out = array.array("H")
        for seg in split_utf8_bytes(raw):
            out.extend(self._encode_segment(seg))
        return np.frombuffer(out, dtype="<u2").copy()

    def decode(self, tokens: np.ndarray | list[int] | tuple[int, ...]) -> bytes:
        vocab = self.vocab
        tok_list = tokens.tolist() if isinstance(tokens, np.ndarray) else tokens
        return b"".join(vocab[t] for t in tok_list)

    def save(self, path: str | Path) -> None:
        payload: dict[str, Any] = {
            "format": "tokpack_l2_bpe_v1",
            "vocab_size": len(self.vocab),
            "merges": self.merges,
        }
        Path(path).write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> BPECodec:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("format") != "tokpack_l2_bpe_v1":
            raise ValueError(f"unsupported BPE format: {payload.get('format')!r}")
        merges = [(int(a), int(b)) for a, b in payload["merges"]]
        return cls.from_merges(merges)


def _train_stage2_stream_bpe(
    docs: list[list[int]],
    *,
    start_vocab_size: int,
    target_vocab_size: int,
    min_pair_count: int = 2,
) -> list[tuple[int, int]]:
    """Stage 2 SuperBPE: cross-whitespace BPE merges across a pre-tokenized stream.

    Document boundaries are represented as sentinel ``-1`` gaps so merges never
    cross unrelated documents.
    """
    toks: list[int] = []
    prev_idx: list[int] = []
    next_idx: list[int] = []

    for doc in docs:
        if not doc:
            continue
        base = len(toks)
        dlen = len(doc)
        toks.extend(doc)
        prev_idx.append(-1)
        prev_idx.extend(range(base, base + dlen - 1))
        next_idx.extend(range(base + 1, base + dlen))
        next_idx.append(-1)

    n = len(toks)
    if n < 2 or start_vocab_size >= target_vocab_size:
        return []

    pair_counts: dict[int, int] = {}
    pair_pos: dict[int, set[int]] = {}
    for i in range(n):
        nxt = next_idx[i]
        if nxt == -1:
            continue
        k = _pair_key(toks[i], toks[nxt])
        pair_counts[k] = pair_counts.get(k, 0) + 1
        s = pair_pos.get(k)
        if s is None:
            pair_pos[k] = {i}
        else:
            s.add(i)

    heap: list[tuple[int, int]] = [
        (-cnt, k) for k, cnt in pair_counts.items() if cnt >= min_pair_count
    ]
    heapq.heapify(heap)

    merges: list[tuple[int, int]] = []
    next_id = start_vocab_size
    while heap and next_id < target_vocab_size:
        neg_cnt, key = heapq.heappop(heap)
        cur_cnt = pair_counts.get(key, 0)
        if cur_cnt != -neg_cnt or cur_cnt < min_pair_count:
            continue

        a, b = _unpack_pair(key)
        merges.append((a, b))
        positions = pair_pos.pop(key, None)
        pair_counts[key] = 0
        if not positions:
            next_id += 1
            continue

        changed_keys: set[int] = set()
        for pos in sorted(positions):
            if toks[pos] != a:
                continue
            nxt = next_idx[pos]
            if nxt == -1 or toks[nxt] != b:
                continue

            l_idx = prev_idx[pos]
            r_idx = next_idx[nxt]

            if l_idx != -1:
                la = toks[l_idx]
                old_lk = _pair_key(la, a)
                if old_lk != key:
                    pair_counts[old_lk] = pair_counts.get(old_lk, 0) - 1
                    changed_keys.add(old_lk)

            if r_idx != -1:
                rb = toks[r_idx]
                old_rk = _pair_key(b, rb)
                if old_rk != key:
                    pair_counts[old_rk] = pair_counts.get(old_rk, 0) - 1
                    changed_keys.add(old_rk)

            # Perform merge: pos takes new_id, nxt is removed
            toks[pos] = next_id
            toks[nxt] = -1
            next_idx[pos] = r_idx
            if r_idx != -1:
                prev_idx[r_idx] = pos

            if l_idx != -1:
                la = toks[l_idx]
                new_lk = _pair_key(la, next_id)
                pair_counts[new_lk] = pair_counts.get(new_lk, 0) + 1
                changed_keys.add(new_lk)
                s = pair_pos.get(new_lk)
                if s is None:
                    pair_pos[new_lk] = {l_idx}
                else:
                    s.add(l_idx)

            if r_idx != -1:
                rb = toks[r_idx]
                new_rk = _pair_key(next_id, rb)
                pair_counts[new_rk] = pair_counts.get(new_rk, 0) + 1
                changed_keys.add(new_rk)
                s = pair_pos.get(new_rk)
                if s is None:
                    pair_pos[new_rk] = {pos}
                else:
                    s.add(pos)

        for ck in changed_keys:
            cc = pair_counts.get(ck, 0)
            if cc >= min_pair_count:
                heapq.heappush(heap, (-cc, ck))

        next_id += 1

    return merges


@dataclass(slots=True)
class SuperBPECodec:
    """Arm C: Two-stage SuperBPE with cross-whitespace merges in Stage 2."""

    stage1_vocab: int
    merges: list[tuple[int, int]]
    vocab: list[bytes]
    _stage1_rank: dict[int, int]
    _stage2_rank: dict[int, int]
    _stage1_cache: dict[bytes, tuple[int, ...]]

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    @classmethod
    def from_merges(cls, merges: list[tuple[int, int]], *, stage1_vocab: int) -> SuperBPECodec:
        total = 256 + len(merges)
        if total > 65536:
            raise ValueError(f"vocab_size must be <= 65536, got {total}")
        if stage1_vocab < 256 or stage1_vocab > total:
            raise ValueError(f"stage1_vocab must be in [256, {total}], got {stage1_vocab}")
        s1_count = stage1_vocab - 256
        vocab = _build_vocab_from_merges(merges)
        s1_rank = {_pair_key(a, b): 256 + idx for idx, (a, b) in enumerate(merges[:s1_count])}
        s2_rank = {
            _pair_key(a, b): stage1_vocab + idx for idx, (a, b) in enumerate(merges[s1_count:])
        }
        return cls(
            stage1_vocab=stage1_vocab,
            merges=list(merges),
            vocab=vocab,
            _stage1_rank=s1_rank,
            _stage2_rank=s2_rank,
            _stage1_cache={},
        )

    @classmethod
    def train(
        cls,
        train_bytes: bytes | memoryview,
        *,
        vocab_size: int = 65536,
        stage1_vocab: int = 45000,
        min_pair_count: int = 2,
        stage1_merges: list[tuple[int, int]] | None = None,
    ) -> SuperBPECodec:
        if vocab_size < 256 or vocab_size > 65536:
            raise ValueError(f"vocab_size must be in [256, 65536], got {vocab_size}")
        if stage1_vocab < 256 or stage1_vocab > vocab_size:
            raise ValueError(f"stage1_vocab must be in [256, {vocab_size}], got {stage1_vocab}")

        raw = bytes(train_bytes)
        if not raw or vocab_size == 256:
            return cls.from_merges([], stage1_vocab=256)

        segs = split_utf8_bytes(raw)
        if stage1_merges is not None:
            needed = stage1_vocab - 256
            if len(stage1_merges) < needed:
                raise ValueError(
                    f"stage1_merges has {len(stage1_merges)} merges, need >= {needed}"
                )
            s1_merges = list(stage1_merges[:needed])
            s1_rank = {_pair_key(a, b): 256 + idx for idx, (a, b) in enumerate(s1_merges)}
            s1_cache: dict[tuple[int, ...], list[int]] = {}
            for seg in segs:
                k = tuple(seg)
                if k not in s1_cache:
                    s1_cache[k] = _encode_seq_bpe(list(k), s1_rank)
        else:
            word_counts: dict[tuple[int, ...], int] = {}
            for seg in segs:
                k = tuple(seg)
                word_counts[k] = word_counts.get(k, 0) + 1
            s1_merges, s1_cache = _train_bpe_on_word_counts(
                word_counts,
                start_vocab_size=256,
                target_vocab_size=stage1_vocab,
                min_pair_count=min_pair_count,
            )

        actual_s1_vocab = 256 + len(s1_merges)
        stream: list[int] = []
        for seg in segs:
            stream.extend(s1_cache[tuple(seg)])

        s2_merges = _train_stage2_stream_bpe(
            [stream],
            start_vocab_size=actual_s1_vocab,
            target_vocab_size=vocab_size,
            min_pair_count=min_pair_count,
        )
        return cls.from_merges(s1_merges + s2_merges, stage1_vocab=actual_s1_vocab)

    def _encode_stage1_seg(self, seg: bytes) -> tuple[int, ...]:
        cached = self._stage1_cache.get(seg)
        if cached is not None:
            return cached
        res = tuple(_encode_seq_bpe(list(seg), self._stage1_rank))
        if len(self._stage1_cache) < 250_000:
            self._stage1_cache[seg] = res
        return res

    def encode(self, data: bytes | bytearray | memoryview) -> np.ndarray:
        raw = bytes(data) if not isinstance(data, bytes) else data
        if not raw:
            return np.empty(0, dtype="<u2")
        stream: list[int] = []
        for seg in split_utf8_bytes(raw):
            stream.extend(self._encode_stage1_seg(seg))
        merged = _encode_stream_bpe_heap(stream, self._stage2_rank)
        return np.asarray(merged, dtype="<u2")

    def decode(self, tokens: np.ndarray | list[int] | tuple[int, ...]) -> bytes:
        vocab = self.vocab
        tok_list = tokens.tolist() if isinstance(tokens, np.ndarray) else tokens
        return b"".join(vocab[t] for t in tok_list)

    def save(self, path: str | Path) -> None:
        payload: dict[str, Any] = {
            "format": "tokpack_l2_superbpe_v1",
            "stage1_vocab": self.stage1_vocab,
            "vocab_size": len(self.vocab),
            "merges": self.merges,
        }
        Path(path).write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> SuperBPECodec:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("format") != "tokpack_l2_superbpe_v1":
            raise ValueError(f"unsupported SuperBPE format: {payload.get('format')!r}")
        merges = [(int(a), int(b)) for a, b in payload["merges"]]
        return cls.from_merges(merges, stage1_vocab=int(payload["stage1_vocab"]))


@dataclass(slots=True)
class EIWv2Codec:
    """Arm B-v2: Boundary-aligned 16-bit Equal-Info Windows (Tunstall V2F).

    Root occurrences start strictly at GPT-2 pre-token boundaries, eliminating
    Phase 0's phase-shifted mid-word substring fragmentation while retaining the
    Tunstall highest-frequency leaf-split equal-information rule and 100%
    lossless single-byte fallbacks.
    """

    vocab: list[bytes]
    allow_cross_word: bool
    _children: list[dict[int, int]]
    _tok_at_node: list[int]

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    @classmethod
    def from_vocab(cls, vocab: list[bytes], *, allow_cross_word: bool = True) -> EIWv2Codec:
        if len(vocab) < 256 or len(vocab) > 65536:
            raise ValueError(f"vocab_size must be in [256, 65536], got {len(vocab)}")
        for b in range(256):
            if vocab[b] != bytes([b]):
                raise ValueError(f"first 256 vocab entries must be raw bytes; mismatch at {b}")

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

        return cls(
            vocab=list(vocab),
            allow_cross_word=allow_cross_word,
            _children=children,
            _tok_at_node=tok_at_node,
        )

    @classmethod
    def train(
        cls,
        train_bytes: bytes | memoryview,
        *,
        vocab_size: int = 65536,
        min_child_count: int = 4,
        max_token_bytes: int = 24,
        allow_cross_word: bool = True,
    ) -> EIWv2Codec:
        if vocab_size < 256 or vocab_size > 65536:
            raise ValueError(f"vocab_size must be in [256, 65536], got {vocab_size}")
        if min_child_count < 1:
            raise ValueError(f"min_child_count must be >= 1, got {min_child_count}")
        if max_token_bytes < 1:
            raise ValueError(f"max_token_bytes must be >= 1, got {max_token_bytes}")

        raw = bytes(train_bytes)
        vocab: list[bytes] = [bytes([b]) for b in range(256)]
        if not raw or vocab_size == 256:
            return cls.from_vocab(vocab, allow_cross_word=allow_cross_word)

        segs = split_utf8_bytes(raw)
        init_pos: list[array.array[int]] = [array.array("I") for _ in range(256)]

        if allow_cross_word:
            # Flat byte buffer, but roots ONLY start at pre-token boundaries.
            corpus = b"".join(segs)
            n = len(corpus)
            offset = 0
            for seg in segs:
                if seg:
                    init_pos[seg[0]].append(offset)
                    offset += len(seg)
            data_buf = corpus
            end_limits = None
        else:
            # Strict word-aligned: track per-segment end offset so leaves never cross words.
            corpus_parts: list[bytes] = []
            seg_ends: array.array[int] = array.array("I")
            offset = 0
            for seg in segs:
                if seg:
                    slen = len(seg)
                    corpus_parts.append(seg)
                    init_pos[seg[0]].append(offset)
                    seg_ends.append(offset + slen)
                    offset += slen
            data_buf = b"".join(corpus_parts)
            n = len(data_buf)
            # Map start_offset -> segment end offset
            end_limits = {}
            off = 0
            for seg, se in zip(corpus_parts, seg_ends):
                end_limits[off] = se
                off = se

        occ: dict[int, array.array[int]] = {}
        heap: list[tuple[int, int]] = []
        for b in range(256):
            cnt = len(init_pos[b])
            if cnt >= min_child_count:
                occ[b] = init_pos[b]
                heap.append((-cnt, b))
        heapq.heapify(heap)

        while heap and len(vocab) < vocab_size:
            _, tok_id = heapq.heappop(heap)
            positions = occ.pop(tok_id, None)
            if positions is None:
                continue
            prefix = vocab[tok_id]
            plen = len(prefix)
            if plen >= max_token_bytes:
                continue

            buckets: dict[int, array.array[int]] = {}
            if end_limits is None:
                limit = n - plen
                for pos in positions:
                    if pos < limit:
                        nb = data_buf[pos + plen]
                        arr = buckets.get(nb)
                        if arr is None:
                            arr = array.array("I")
                            buckets[nb] = arr
                        arr.append(pos)
            else:
                for pos in positions:
                    seg_end = end_limits[pos]
                    if pos + plen < seg_end:
                        nb = data_buf[pos + plen]
                        arr = buckets.get(nb)
                        if arr is None:
                            arr = array.array("I")
                            buckets[nb] = arr
                        arr.append(pos)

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

        return cls.from_vocab(vocab, allow_cross_word=allow_cross_word)

    def encode(self, data: bytes | bytearray | memoryview) -> np.ndarray:
        raw = bytes(data) if not isinstance(data, bytes) else data
        if not raw:
            return np.empty(0, dtype="<u2")

        children = self._children
        tok_at_node = self._tok_at_node
        root_children = children[0]
        out = array.array("H")

        if not self.allow_cross_word:
            for seg in split_utf8_bytes(raw):
                slen = len(seg)
                i = 0
                while i < slen:
                    node = root_children[seg[i]]
                    best_tok = tok_at_node[node]
                    best_end = i + 1
                    j = i + 1
                    while j < slen:
                        nxt = children[node].get(seg[j])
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
        else:
            # Cross-word greedy longest-match over the boundary-trained trie.
            n = len(raw)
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
        vocab = self.vocab
        tok_list = tokens.tolist() if isinstance(tokens, np.ndarray) else tokens
        return b"".join(vocab[t] for t in tok_list)

    def save(self, path: str | Path) -> None:
        payload: dict[str, Any] = {
            "format": "tokpack_l2_eiw_v2",
            "allow_cross_word": self.allow_cross_word,
            "vocab_size": len(self.vocab),
            "tokens_latin1": [tok.decode("latin-1") for tok in self.vocab],
        }
        Path(path).write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> EIWv2Codec:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("format") != "tokpack_l2_eiw_v2":
            raise ValueError(f"unsupported EIW-v2 format: {payload.get('format')!r}")
        vocab = [s.encode("latin-1") for s in payload["tokens_latin1"]]
        return cls.from_vocab(vocab, allow_cross_word=bool(payload["allow_cross_word"]))
