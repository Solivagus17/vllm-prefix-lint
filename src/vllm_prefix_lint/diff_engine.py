"""Two-pass LCP divergence and post-divergence recovery alignment engine."""

from __future__ import annotations

import difflib
from collections.abc import Sequence

from vllm_prefix_lint.models import PairwiseDiff, RecoverySpan, RenderedRequest
from vllm_prefix_lint.tokenizer import TokenizerBackend, find_field_path


def _longest_common_prefix(seq_a: Sequence[int], seq_b: Sequence[int]) -> int:
    limit = min(len(seq_a), len(seq_b))
    idx = 0
    while idx < limit and seq_a[idx] == seq_b[idx]:
        idx += 1
    return idx


def _jaccard(set_a: set[int], set_b: set[int]) -> float:
    if not set_a and not set_b:
        return 1.0
    union = len(set_a | set_b)
    if union == 0:
        return 0.0
    return len(set_a & set_b) / union


def _select_closest_neighbor(
    current: RenderedRequest,
    candidates: Sequence[tuple[int, RenderedRequest]],
    early_window: int,
) -> tuple[int, RenderedRequest, float, int]:
    """Select the closest prior request using early-token Jaccard + LCP score."""
    curr_tokens = current.token_ids
    curr_early = set(curr_tokens[:early_window])

    best_idx = candidates[-1][0]
    best_req = candidates[-1][1]
    best_score = -1.0
    best_lcp = -1

    for cand_idx, cand_req in candidates:
        cand_tokens = cand_req.token_ids
        cand_early = set(cand_tokens[:early_window])
        jaccard = _jaccard(curr_early, cand_early)
        lcp = _longest_common_prefix(cand_tokens, curr_tokens)
        denom = max(1, min(len(cand_tokens), len(curr_tokens)))
        norm_lcp = lcp / denom
        # Weight early-token Jaccard higher so requests diverging at token 0-5 still pair up.
        score = 0.6 * jaccard + 0.4 * norm_lcp
        if (
            score > best_score
            or (score == best_score and lcp > best_lcp)
            or (score == best_score and lcp == best_lcp and cand_idx > best_idx)
        ):
            best_score = score
            best_lcp = lcp
            best_idx = cand_idx
            best_req = cand_req

    return best_idx, best_req, max(0.0, best_score), max(0, best_lcp)


def _content_end_token(req: RenderedRequest) -> int:
    """Return the token index just after the last substantive field (excluding chat suffix)."""
    if not req.field_spans:
        return len(req.token_ids)
    substantive = [
        sp.token_end
        for sp in req.field_spans
        if sp.field_path not in {"generation_prompt", "tools"}
        and not sp.field_path.endswith(".role")
    ]
    if not substantive:
        return len(req.token_ids)
    return min(len(req.token_ids), max(substantive))


def _extract_snippet(
    tokenizer: TokenizerBackend,
    tokens: Sequence[int],
    center: int,
    before: int = 8,
    after: int = 24,
) -> str:
    start = max(0, center - before)
    end = min(len(tokens), center + after)
    return tokenizer.decode(tokens[start:end]).replace("\r", "\\r").replace("\n", "\\n")


def _extract_context_window(
    tokenizer: TokenizerBackend,
    tokens: Sequence[int],
    diff_start: int,
    diff_end: int,
    limit_end: int,
    pad: int = 32,
) -> tuple[str, int, int]:
    """Decode a padded window around ``[diff_start, diff_end)`` and mark the diff char range."""
    win_start = max(0, diff_start - pad)
    win_end = min(limit_end, max(diff_end, diff_start) + pad)
    left = tokenizer.decode(tokens[win_start:diff_start])
    mid = tokenizer.decode(tokens[diff_start:diff_end])
    right = tokenizer.decode(tokens[diff_end:win_end])
    return left + mid + right, len(left), len(left) + len(mid)


def compute_diffs(
    requests: Sequence[RenderedRequest],
    tokenizer: TokenizerBackend,
    block_size: int = 16,
    lookback_window: int = 40,
    max_recovery_tail: int = 2048,
    min_recovery_span: int = 8,
) -> list[PairwiseDiff]:
    """Run two-pass LCP + post-divergence recovery alignment across requests."""
    if len(requests) < 2:
        return []

    early_window = min(256, max(block_size * 4, 128))
    diffs: list[PairwiseDiff] = []

    for idx in range(1, len(requests)):
        curr = requests[idx]
        start = max(0, idx - max(1, lookback_window))
        candidates = [(i, requests[i]) for i in range(start, idx)]

        prev_idx, prev, score, lcp = _select_closest_neighbor(
            curr, candidates, early_window=early_window
        )

        # Pass 1: exact LCP divergence point.
        divergence_token = lcp
        divergence_block = lcp // block_size if block_size > 0 else 0

        # Trim trailing generation prompt / closing chat wrapper so identical chat suffixes
        # after the final user message are not miscounted as recoverable prefix tokens.
        end_a = max(lcp, _content_end_token(prev))
        end_b = max(lcp, _content_end_token(curr))

        # Pass 2: post-divergence recovery alignment via SequenceMatcher.
        tail_a = prev.token_ids[lcp : min(end_a, lcp + max_recovery_tail)]
        tail_b = curr.token_ids[lcp : min(end_b, lcp + max_recovery_tail)]

        recovery_spans: list[RecoverySpan] = []
        raw_matching_tail_tokens = 0
        divergent_spans_a: list[str] = []
        divergent_spans_b: list[str] = []
        divergent_context_a: list[tuple[str, int, int]] = []
        divergent_context_b: list[tuple[str, int, int]] = []
        divergent_fields: list[str] = []
        divergent_text_a = ""
        divergent_text_b = ""

        if tail_a or tail_b:
            matcher = difflib.SequenceMatcher(None, tail_a, tail_b, autojunk=False)
            opcodes = matcher.get_opcodes()
            matching_blocks = matcher.get_matching_blocks()

            # Collect matching spans >= min_recovery_span occurring after first differing span.
            for match in matching_blocks:
                if match.size >= min_recovery_span and (match.a > 0 or match.b > 0):
                    raw_matching_tail_tokens += match.size
                    recovery_spans.append(
                        RecoverySpan(
                            offset_a=lcp + match.a,
                            offset_b=lcp + match.b,
                            length=match.size,
                        )
                    )

            # Determine end of last recovery span so trailing dynamic content isn't treated
            # as a prefix buster span during regex inspection.
            last_rec_a = max((sp.offset_a - lcp for sp in recovery_spans), default=-1)
            last_rec_b = max((sp.offset_b - lcp for sp in recovery_spans), default=-1)

            first_diff_captured = False
            for tag, i1, i2, j1, j2 in opcodes:
                if tag == "equal":
                    continue
                seg_a = tokenizer.decode(tail_a[i1:i2]) if i2 > i1 else ""
                seg_b = tokenizer.decode(tail_b[j1:j2]) if j2 > j1 else ""
                if not first_diff_captured:
                    divergent_text_a = seg_a
                    divergent_text_b = seg_b
                    first_diff_captured = True
                # Include diffs before the last recovery span, or the very first diff if
                # no recovery span exists (e.g. short prefix or mutated header).
                before_recovery = (
                    (last_rec_a >= 0 and i1 < last_rec_a)
                    or (last_rec_b >= 0 and j1 < last_rec_b)
                )
                if before_recovery or not divergent_context_a:
                    ctx_a = _extract_context_window(
                        tokenizer, prev.token_ids, lcp + i1, lcp + i2, end_a
                    )
                    ctx_b = _extract_context_window(
                        tokenizer, curr.token_ids, lcp + j1, lcp + j2, end_b
                    )
                    divergent_context_a.append(ctx_a)
                    divergent_context_b.append(ctx_b)
                    divergent_spans_a.append(ctx_a[0])
                    divergent_spans_b.append(ctx_b[0])
                    span_tok = lcp + j1 if lcp + j1 < len(curr.token_ids) else lcp
                    span_src = (
                        curr.field_spans if lcp + j1 < len(curr.token_ids) else prev.field_spans
                    )
                    divergent_fields.append(find_field_path(span_src, span_tok))

        reclaimable_blocks = raw_matching_tail_tokens // block_size if block_size > 0 else 0
        reclaimable_tokens = reclaimable_blocks * block_size

        # Map divergence token back to OpenAI JSON field path.
        span_source = curr.field_spans if lcp < len(curr.token_ids) else prev.field_spans
        field_path = find_field_path(span_source, lcp)

        sample_a = _extract_snippet(tokenizer, prev.token_ids, lcp)
        sample_b = _extract_snippet(tokenizer, curr.token_ids, lcp)

        diffs.append(
            PairwiseDiff(
                request_index=idx,
                request_id=curr.request_id,
                matched_request_index=prev_idx,
                matched_request_id=prev.request_id,
                similarity_score=score,
                divergence_token=divergence_token,
                divergence_block=divergence_block,
                common_prefix_tokens=lcp,
                reclaimable_tokens=reclaimable_tokens,
                reclaimable_blocks=reclaimable_blocks,
                raw_matching_tail_tokens=raw_matching_tail_tokens,
                field_path=field_path,
                sample_a=sample_a,
                sample_b=sample_b,
                divergent_text_a=divergent_text_a,
                divergent_text_b=divergent_text_b,
                divergent_spans_a=divergent_spans_a,
                divergent_spans_b=divergent_spans_b,
                divergent_context_a=divergent_context_a,
                divergent_context_b=divergent_context_b,
                divergent_fields=divergent_fields,
                recovery_spans=recovery_spans,
            )
        )

    return diffs
