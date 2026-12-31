"""Tokenizer backends and OpenAI payload field-provenance tracking."""

from __future__ import annotations

import bisect
import codecs
import hashlib
import json
import re
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any

from vllm_prefix_lint.models import FieldSpan, RenderedRequest

_APPROX_TOKEN_RE = re.compile(
    r"\s?[A-Za-z]{1,6}|\s?[0-9]{1,4}|[ \t]+|\r\n|\n|[^\sA-Za-z0-9]"
)


class TokenizerBackend(ABC):
    """Abstract tokenizer interface supporting char offset mapping and decoding."""

    name: str

    @abstractmethod
    def encode_with_offsets(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        """Encode text to token IDs along with exact (char_start, char_end) offsets."""

    @abstractmethod
    def decode(self, token_ids: Sequence[int]) -> str:
        """Decode token IDs back into human-readable text."""

    def supports_chat_template(self) -> bool:
        return False

    def render_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> str | None:
        return None


class ApproxTokenizer(TokenizerBackend):
    """Zero-dependency deterministic regex subword tokenizer (~4 chars/token).

    Uses a stable 32-bit BLAKE2b hash per piece with an in-memory reverse table
    for deterministic IDs across runs and reversible ID-to-piece decoding.
    """

    def __init__(self, name: str = "approx") -> None:
        self.name = name
        self._id_to_piece: dict[int, str] = {}
        self._piece_to_id: dict[str, int] = {}

    def _intern(self, piece: str) -> int:
        existing = self._piece_to_id.get(piece)
        if existing is not None:
            return existing
        digest = hashlib.blake2b(piece.encode("utf-8"), digest_size=4).digest()
        token_id = int.from_bytes(digest, byteorder="little", signed=False)
        # Deterministic linear probe on the rare chance of a 32-bit collision.
        while token_id in self._id_to_piece and self._id_to_piece[token_id] != piece:
            token_id = (token_id + 1) & 0xFFFFFFFF
        self._piece_to_id[piece] = token_id
        self._id_to_piece[token_id] = piece
        return token_id

    def encode_with_offsets(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        if not text:
            return [], []
        token_ids: list[int] = []
        offsets: list[tuple[int, int]] = []
        for match in _APPROX_TOKEN_RE.finditer(text):
            piece = match.group(0)
            token_ids.append(self._intern(piece))
            offsets.append((match.start(), match.end()))
        return token_ids, offsets

    def decode(self, token_ids: Sequence[int]) -> str:
        parts: list[str] = []
        for tid in token_ids:
            piece = self._id_to_piece.get(tid)
            parts.append(piece if piece is not None else f"<tok:{tid}>")
        return "".join(parts)


class TiktokenTokenizer(TokenizerBackend):
    """Local BPE tokenizer backed by tiktoken (lazy-imported)."""

    def __init__(self, encoding_name: str = "cl100k_base") -> None:
        import tiktoken  # lazy optional dependency

        self.encoding_name = encoding_name
        self.name = f"tiktoken:{encoding_name}"
        self._enc = tiktoken.get_encoding(encoding_name)

    def encode_with_offsets(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        if not text:
            return [], []
        token_ids = self._enc.encode(text, disallowed_special=())
        offsets: list[tuple[int, int]] = []
        decoder = codecs.getincrementaldecoder("utf-8")("replace")
        char_cursor = 0
        for tid in token_ids:
            raw_bytes = self._enc.decode_single_token_bytes(tid)
            piece = decoder.decode(raw_bytes, final=False)
            start = char_cursor
            char_cursor += len(piece)
            offsets.append((start, char_cursor))
        tail = decoder.decode(b"", final=True)
        if tail and offsets:
            last_start, last_end = offsets[-1]
            offsets[-1] = (last_start, last_end + len(tail))
        return token_ids, offsets

    def decode(self, token_ids: Sequence[int]) -> str:
        return self._enc.decode(list(token_ids))


class HuggingFaceTokenizer(TokenizerBackend):
    """Hugging Face AutoTokenizer backend with chat_template and offset mapping."""

    def __init__(self, model: str, trust_remote_code: bool = False) -> None:
        from transformers import AutoTokenizer  # lazy optional dependency

        self.name = model
        self._tok = AutoTokenizer.from_pretrained(model, trust_remote_code=trust_remote_code)

    def supports_chat_template(self) -> bool:
        return bool(getattr(self._tok, "chat_template", None))

    def render_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> str | None:
        if not self.supports_chat_template():
            return None
        kwargs: dict[str, Any] = {
            "tokenize": False,
            "add_generation_prompt": True,
        }
        if tools:
            try:
                return self._tok.apply_chat_template(messages, tools=tools, **kwargs)
            except TypeError:
                return None
        try:
            return self._tok.apply_chat_template(messages, **kwargs)
        except Exception:
            return None

    def encode_with_offsets(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        if not text:
            return [], []
        if getattr(self._tok, "is_fast", False):
            encoded = self._tok(
                text,
                add_special_tokens=False,
                return_offsets_mapping=True,
            )
            token_ids = list(encoded["input_ids"])
            offsets = [(int(s), int(e)) for s, e in encoded["offset_mapping"]]
            return token_ids, offsets

        token_ids = list(self._tok.encode(text, add_special_tokens=False))
        offsets = []
        cursor = 0
        for tid in token_ids:
            piece = self._tok.decode([tid], skip_special_tokens=False)
            pos = text.find(piece, cursor) if piece else cursor
            if pos == -1:
                pos = cursor
            end = min(len(text), pos + len(piece))
            offsets.append((pos, end))
            cursor = end
        return token_ids, offsets

    def decode(self, token_ids: Sequence[int]) -> str:
        return self._tok.decode(list(token_ids), skip_special_tokens=False)


def load_tokenizer(model: str = "approx", trust_remote_code: bool = False) -> TokenizerBackend:
    """Load the requested tokenizer backend.

    Supported specs:
    - ``"approx"`` (default): zero-dependency deterministic regex tokenizer.
    - ``"tiktoken"`` or ``"tiktoken:<encoding>"``: local tiktoken BPE encoder.
    - Any Hugging Face model ID: ``AutoTokenizer.from_pretrained``.
    """
    spec = (model or "approx").strip()
    if spec.lower() == "approx":
        return ApproxTokenizer()
    if spec.lower() == "tiktoken":
        return TiktokenTokenizer("cl100k_base")
    if spec.lower().startswith("tiktoken:"):
        encoding = spec.split(":", 1)[1].strip() or "cl100k_base"
        return TiktokenTokenizer(encoding)
    return HuggingFaceTokenizer(spec, trust_remote_code=trust_remote_code)


def extract_cache_salt(payload: dict[str, Any]) -> str | None:
    """Extract vLLM ``cache_salt`` from top-level payload or ``extra_body``."""
    raw = payload.get("cache_salt")
    if raw is None:
        extra = payload.get("extra_body")
        if isinstance(extra, dict):
            raw = extra.get("cache_salt")
    if raw is None:
        return None
    salt = str(raw)
    return salt if salt != "" else None


def _extract_tool_name(tool: Any) -> str:
    if isinstance(tool, dict):
        fn = tool.get("function")
        if isinstance(fn, dict) and "name" in fn:
            return str(fn["name"])
        if "name" in tool:
            return str(tool["name"])
    return ""


def serialize_tools_raw(tools: Sequence[Any]) -> str:
    """Serialize ``tools[]`` preserving caller's exact list order and JSON key order.

    CRITICAL: Never pass ``sort_keys=True`` here so non-deterministic schemas
    diverge just as they do inside vLLM prompt rendering.
    """
    return json.dumps(list(tools), ensure_ascii=False)


def canonicalize_tools(tools: Sequence[Any]) -> str:
    """Serialize ``tools[]`` canonically (sorted by function name and JSON keys)."""
    ordered = sorted(
        list(tools),
        key=lambda t: (
            _extract_tool_name(t),
            json.dumps(t, sort_keys=True, ensure_ascii=False),
        ),
    )
    return json.dumps(ordered, sort_keys=True, ensure_ascii=False)


def _content_to_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if "text" in item and isinstance(item["text"], str):
                    parts.append(item["text"])
                else:
                    parts.append(json.dumps(item, ensure_ascii=False))
            else:
                parts.append(str(item))
        return "\n".join(parts)
    if isinstance(content, dict):
        return json.dumps(content, ensure_ascii=False)
    return str(content)


def _build_segments(
    payload: dict[str, Any],
) -> tuple[list[tuple[str, str]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Build ordered ``(field_path, text)`` segments preserving exact caller ordering."""
    segments: list[tuple[str, str]] = []
    messages_raw = payload.get("messages")
    tools_raw = payload.get("tools")

    messages: list[dict[str, Any]] = (
        [m for m in messages_raw if isinstance(m, dict)] if isinstance(messages_raw, list) else []
    )
    tools: list[dict[str, Any]] = (
        [t for t in tools_raw if isinstance(t, dict)] if isinstance(tools_raw, list) else []
    )

    if messages or tools:
        if tools:
            segments.append(("tools", "<|tools|>\n"))
            for i, tool in enumerate(tools):
                # CRITICAL: never pass sort_keys=True.
                tool_json = json.dumps(tool, ensure_ascii=False)
                segments.append((f"tools[{i}]", tool_json + "\n"))
            segments.append(("tools", "<|/tools|>\n"))

        for i, msg in enumerate(messages):
            role = str(msg.get("role", "user"))
            segments.append((f"messages[{i}].role", f"<|im_start|>{role}\n"))
            content_text = _content_to_text(msg.get("content"))
            if content_text:
                segments.append((f"messages[{i}].content", content_text))
            tool_calls = msg.get("tool_calls")
            if tool_calls is not None:
                if content_text:
                    segments.append((f"messages[{i}].tool_calls", "\n"))
                # CRITICAL: never pass sort_keys=True.
                tc_json = json.dumps(tool_calls, ensure_ascii=False)
                segments.append((f"messages[{i}].tool_calls", tc_json))
            segments.append((f"messages[{i}].role", "<|im_end|>\n"))

        segments.append(("generation_prompt", "<|im_start|>assistant\n"))
        return segments, messages, tools

    prompt = payload.get("prompt")
    if isinstance(prompt, str):
        segments.append(("prompt", prompt))
    elif isinstance(prompt, list):
        for i, item in enumerate(prompt):
            if isinstance(item, str):
                segments.append((f"prompt[{i}]", item))
            else:
                segments.append((f"prompt[{i}]", str(item)))
    elif prompt is not None:
        segments.append(("prompt", str(prompt)))

    return segments, messages, tools


def _map_char_spans_to_tokens(
    raw_spans: list[tuple[str, int, int, str]],
    offsets: list[tuple[int, int]],
) -> list[FieldSpan]:
    if not raw_spans:
        return []
    if not offsets:
        return [
            FieldSpan(
                field_path=fp,
                char_start=cs,
                char_end=ce,
                token_start=0,
                token_end=0,
                text=txt,
            )
            for fp, cs, ce, txt in raw_spans
        ]

    tok_starts = [s for s, _ in offsets]
    tok_ends = [e for _, e in offsets]
    result: list[FieldSpan] = []

    for field_path, char_start, char_end, text in raw_spans:
        if char_end <= char_start:
            continue
        # First token whose end > char_start
        t_start = bisect.bisect_right(tok_ends, char_start)
        # First token whose start >= char_end
        t_end = bisect.bisect_left(tok_starts, char_end)
        if t_start >= len(offsets):
            t_start = len(offsets) - 1
        if t_end < t_start:
            t_end = t_start
        result.append(
            FieldSpan(
                field_path=field_path,
                char_start=char_start,
                char_end=char_end,
                token_start=t_start,
                token_end=t_end,
                text=text,
            )
        )
    return result


def _locate_spans_in_rendered_template(
    rendered_text: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
) -> list[tuple[str, int, int, str]]:
    """Locate field spans sequentially inside an HF chat-template rendered string."""
    located: list[tuple[str, int, int, str]] = []
    cursor = 0

    for i, tool in enumerate(tools):
        candidates = [
            json.dumps(tool, ensure_ascii=False),
            str(_extract_tool_name(tool)),
        ]
        for needle in candidates:
            if not needle:
                continue
            pos = rendered_text.find(needle, cursor)
            if pos != -1:
                located.append((f"tools[{i}]", pos, pos + len(needle), needle))
                cursor = pos + len(needle)
                break

    for i, msg in enumerate(messages):
        content_text = _content_to_text(msg.get("content"))
        if content_text:
            pos = rendered_text.find(content_text, cursor)
            if pos != -1:
                located.append(
                    (f"messages[{i}].content", pos, pos + len(content_text), content_text)
                )
                cursor = pos + len(content_text)
        tool_calls = msg.get("tool_calls")
        if tool_calls is not None:
            tc_json = json.dumps(tool_calls, ensure_ascii=False)
            pos = rendered_text.find(tc_json, cursor)
            if pos != -1:
                located.append((f"messages[{i}].tool_calls", pos, pos + len(tc_json), tc_json))
                cursor = pos + len(tc_json)

    return located


def find_field_path(spans: Sequence[FieldSpan], token_index: int) -> str:
    """Resolve the OpenAI JSON field path covering ``token_index``."""
    if not spans:
        return "prompt"

    # Prefer substantive fields over structural wrappers when spans overlap.
    wrapper_suffixes = (".role",)
    exact_matches = [
        sp for sp in spans if sp.token_start <= token_index < sp.token_end
    ]
    if exact_matches:
        non_wrappers = [
            sp
            for sp in exact_matches
            if sp.field_path not in {"tools", "generation_prompt"}
            and not sp.field_path.endswith(wrapper_suffixes)
        ]
        chosen = non_wrappers[0] if non_wrappers else exact_matches[0]
        return chosen.field_path

    # Fall back to the nearest preceding span.
    preceding = [sp for sp in spans if sp.token_start <= token_index]
    if preceding:
        return preceding[-1].field_path
    return spans[0].field_path


def render_request(
    payload: dict[str, Any],
    tokenizer: TokenizerBackend,
    request_id: str,
) -> RenderedRequest:
    """Render an OpenAI-compatible request payload to tokens with field spans."""
    cache_salt = extract_cache_salt(payload)
    timestamp = payload.get("timestamp")
    ts_float = float(timestamp) if isinstance(timestamp, (int, float)) else None

    segments, messages, tools = _build_segments(payload)
    raw_tools_json = serialize_tools_raw(tools) if tools else None
    canonical_tools_json = canonicalize_tools(tools) if tools else None

    # Pre-tokenized integer prompt support for /v1/completions.
    raw_prompt = payload.get("prompt")
    if (
        not messages
        and not tools
        and isinstance(raw_prompt, list)
        and raw_prompt
        and all(isinstance(x, int) for x in raw_prompt)
    ):
        token_ids = [int(x) for x in raw_prompt]
        rendered_text = tokenizer.decode(token_ids)
        spans = [
            FieldSpan(
                field_path="prompt",
                char_start=0,
                char_end=len(rendered_text),
                token_start=0,
                token_end=len(token_ids),
                text=rendered_text,
            )
        ]
        return RenderedRequest(
            request_id=request_id,
            rendered_text=rendered_text,
            token_ids=token_ids,
            field_spans=spans,
            cache_salt=cache_salt,
            raw_payload=payload,
            raw_tools_json=raw_tools_json,
            canonical_tools_json=canonical_tools_json,
            messages=messages,
            tools=tools,
            timestamp=ts_float,
        )

    rendered_text: str
    raw_spans: list[tuple[str, int, int, str]] = []

    used_chat_template = False
    if messages and tokenizer.supports_chat_template():
        templated = tokenizer.render_chat(messages, tools=tools or None)
        if templated is not None:
            rendered_text = templated
            raw_spans = _locate_spans_in_rendered_template(rendered_text, messages, tools)
            used_chat_template = True

    if not used_chat_template:
        parts: list[str] = []
        cursor = 0
        for field_path, text in segments:
            start = cursor
            parts.append(text)
            cursor += len(text)
            raw_spans.append((field_path, start, cursor, text))
        rendered_text = "".join(parts)

    token_ids, offsets = tokenizer.encode_with_offsets(rendered_text)
    field_spans = _map_char_spans_to_tokens(raw_spans, offsets)

    return RenderedRequest(
        request_id=request_id,
        rendered_text=rendered_text,
        token_ids=token_ids,
        field_spans=field_spans,
        cache_salt=cache_salt,
        raw_payload=payload,
        raw_tools_json=raw_tools_json,
        canonical_tools_json=canonical_tools_json,
        messages=messages,
        tools=tools,
        timestamp=ts_float,
    )
