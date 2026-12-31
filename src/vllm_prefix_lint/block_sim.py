"""vLLM V1 chained KV-cache block-hash simulator (Oracle vs. LRU)."""

from __future__ import annotations

import hashlib
import struct
from collections import OrderedDict
from collections.abc import Sequence

from vllm_prefix_lint.models import (
    BlockRecord,
    CacheSimSummary,
    RenderedRequest,
    RequestSimResult,
)

_SALT_DELIMITER = b"\x00SALT\x00"


def resolve_hash_algo(hash_algo: str = "sha256") -> tuple[str, bool]:
    """Resolve requested hash algorithm, falling back from xxhash to sha256 if unavailable.

    Returns ``(effective_algo, fallback_used)``.
    """
    algo = (hash_algo or "sha256").strip().lower()
    if algo == "sha256":
        return "sha256", False
    if algo == "xxhash":
        try:
            import xxhash  # noqa: F401  # lazy optional dependency
        except ImportError:
            return "sha256", True
        return "xxhash", False
    raise ValueError(f"Unsupported hash_algo '{hash_algo}'. Expected 'sha256' or 'xxhash'.")


def compute_block_digest(
    parent_digest: bytes,
    block_tokens: Sequence[int],
    hash_algo: str = "sha256",
    block_index: int = 0,
    cache_salt: str | None = None,
) -> bytes:
    """Compute a chained digest mirroring vLLM V1's ``KVCacheManager``.

    Layout: ``hash(parent_hash || packed_uint32_block_tokens || optional_salt)``.
    ``cache_salt`` is injected into **block 0 only**; subsequent blocks inherit
    it through ``parent_digest``.
    """
    packed = struct.pack(
        f"<{len(block_tokens)}I",
        *(int(tok) & 0xFFFFFFFF for tok in block_tokens),
    )

    if hash_algo == "xxhash":
        import xxhash  # lazy optional dependency

        hasher = xxhash.xxh128()
    else:
        hasher = hashlib.sha256()

    hasher.update(parent_digest)
    hasher.update(packed)
    if block_index == 0 and cache_salt is not None and cache_salt != "":
        salt_bytes = cache_salt.encode("utf-8")
        hasher.update(_SALT_DELIMITER)
        hasher.update(struct.pack("<I", len(salt_bytes)))
        hasher.update(salt_bytes)

    return hasher.digest()


def hash_prompt_blocks(
    token_ids: Sequence[int],
    block_size: int = 16,
    hash_algo: str = "sha256",
    cache_salt: str | None = None,
) -> list[tuple[tuple[int, ...], bool, str | None]]:
    """Partition tokens into blocks and compute chained hashes for full blocks.

    Trailing partial blocks (``len < block_size``) receive ``block_hash=None``
    and ``is_full=False``.
    """
    if block_size <= 0:
        raise ValueError(f"block_size must be >= 1, got {block_size}")

    effective_algo, _ = resolve_hash_algo(hash_algo)
    result: list[tuple[tuple[int, ...], bool, str | None]] = []
    parent_digest = b""
    total = len(token_ids)

    for block_idx, start in enumerate(range(0, total, block_size)):
        chunk = tuple(token_ids[start : start + block_size])
        if len(chunk) < block_size:
            result.append((chunk, False, None))
            continue
        digest = compute_block_digest(
            parent_digest=parent_digest,
            block_tokens=chunk,
            hash_algo=effective_algo,
            block_index=block_idx,
            cache_salt=cache_salt,
        )
        parent_digest = digest
        result.append((chunk, True, digest.hex()))

    return result


def simulate_cache(
    requests: Sequence[RenderedRequest],
    block_size: int = 16,
    hash_algo: str = "sha256",
    max_kv_blocks: int | None = None,
    ignore_salt: bool = False,
) -> CacheSimSummary:
    """Simulate infinite Oracle and bounded LRU KV-cache pools simultaneously."""
    if block_size <= 0:
        raise ValueError(f"block_size must be >= 1, got {block_size}")
    if max_kv_blocks is not None and max_kv_blocks < 0:
        raise ValueError(f"max_kv_blocks must be >= 0 or None, got {max_kv_blocks}")

    requested_algo = (hash_algo or "sha256").strip().lower()
    effective_algo, fallback_used = resolve_hash_algo(requested_algo)

    oracle_pool: set[str] = set()
    lru_pool: OrderedDict[str, None] = OrderedDict()

    sim_requests: list[RequestSimResult] = []
    total_tokens = 0
    total_full_blocks = 0
    total_partial_tokens = 0
    total_oracle_hit_blocks = 0
    total_oracle_hit_tokens = 0
    total_lru_hit_blocks = 0
    total_lru_hit_tokens = 0
    total_evicted_blocks = 0
    total_evicted_tokens = 0

    for req_idx, req in enumerate(requests):
        salt = None if ignore_salt else req.cache_salt
        hashed_blocks = hash_prompt_blocks(
            req.token_ids,
            block_size=block_size,
            hash_algo=effective_algo,
            cache_salt=salt,
        )

        oracle_alive = True
        lru_alive = max_kv_blocks is not None
        block_records: list[BlockRecord] = []
        req_full = 0
        req_partial = 0
        req_oracle_hits = 0
        req_lru_hits = 0
        req_evicted = 0

        for b_idx, (chunk, is_full, b_hash) in enumerate(hashed_blocks):
            if not is_full or b_hash is None:
                req_partial += len(chunk)
                block_records.append(
                    BlockRecord(
                        index=b_idx,
                        token_ids=chunk,
                        is_full=False,
                        block_hash=None,
                        hit=False,
                        oracle_hit=False,
                        lru_hit=False,
                        evicted=False,
                    )
                )
                continue

            req_full += 1

            # Oracle cache: contiguous prefix reuse from block 0.
            if oracle_alive and b_hash in oracle_pool:
                oracle_hit = True
                req_oracle_hits += 1
            else:
                oracle_hit = False
                oracle_alive = False
                oracle_pool.add(b_hash)

            # Bounded LRU cache: contiguous prefix reuse from block 0.
            if max_kv_blocks is None:
                lru_hit = oracle_hit
                evicted = False
                if lru_hit:
                    req_lru_hits += 1
            else:
                if lru_alive and b_hash in lru_pool:
                    lru_hit = True
                    req_lru_hits += 1
                    lru_pool.move_to_end(b_hash)
                else:
                    lru_hit = False
                    lru_alive = False
                    if max_kv_blocks > 0:
                        if b_hash in lru_pool:
                            lru_pool.move_to_end(b_hash)
                        else:
                            lru_pool[b_hash] = None
                            while len(lru_pool) > max_kv_blocks:
                                lru_pool.popitem(last=False)

                evicted = oracle_hit and not lru_hit
                if evicted:
                    req_evicted += 1

            block_records.append(
                BlockRecord(
                    index=b_idx,
                    token_ids=chunk,
                    is_full=True,
                    block_hash=b_hash,
                    hit=oracle_hit,
                    oracle_hit=oracle_hit,
                    lru_hit=lru_hit,
                    evicted=evicted,
                )
            )

        req_len = len(req.token_ids)
        total_tokens += req_len
        total_full_blocks += req_full
        total_partial_tokens += req_partial
        total_oracle_hit_blocks += req_oracle_hits
        total_oracle_hit_tokens += req_oracle_hits * block_size
        total_lru_hit_blocks += req_lru_hits
        total_lru_hit_tokens += req_lru_hits * block_size
        total_evicted_blocks += req_evicted
        total_evicted_tokens += req_evicted * block_size

        sim_requests.append(
            RequestSimResult(
                request_id=req.request_id,
                request_index=req_idx,
                total_tokens=req_len,
                full_blocks=req_full,
                partial_tail_tokens=req_partial,
                oracle_hit_blocks=req_oracle_hits,
                lru_hit_blocks=req_lru_hits,
                evicted_blocks=req_evicted,
                cache_salt=salt,
                blocks=block_records,
            )
        )

    theoretical_hit_rate = (total_oracle_hit_tokens / total_tokens) if total_tokens > 0 else 0.0
    lru_hit_rate = (
        (total_lru_hit_tokens / total_tokens) if (max_kv_blocks is not None and total_tokens > 0)
        else (0.0 if max_kv_blocks is not None else None)
    )

    return CacheSimSummary(
        block_size=block_size,
        hash_algo=effective_algo,
        max_kv_blocks=max_kv_blocks,
        total_requests=len(requests),
        total_tokens=total_tokens,
        total_full_blocks=total_full_blocks,
        total_partial_tokens=total_partial_tokens,
        oracle_hit_blocks=total_oracle_hit_blocks,
        oracle_hit_tokens=total_oracle_hit_tokens,
        lru_hit_blocks=total_lru_hit_blocks,
        lru_hit_tokens=total_lru_hit_tokens,
        eviction_lost_blocks=total_evicted_blocks,
        eviction_lost_tokens=total_evicted_tokens,
        theoretical_hit_rate=theoretical_hit_rate,
        lru_hit_rate=lru_hit_rate,
        unique_oracle_blocks=len(oracle_pool),
        requests=sim_requests,
        requested_hash_algo=requested_algo,
        hash_fallback_used=fallback_used,
    )
