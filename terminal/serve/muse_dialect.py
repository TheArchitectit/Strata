"""Muse Glimmer's channel spelling (Meta's Llama-4-style chat format as the pack's template writes it), translated for serve's OutputParser.

The generation prompt ends at `<|start|>assistant`, so the reply starts in a channel header of its own:

     to=self<|message|>reasoning<|eom|> to=user<|message|>answer<|eot|>
     to=self<|message|>reasoning<|eom|> to=commentary<|message|>body<|eom|> to=NAME<|message|><atem:function_calls>...</atem:function_calls><|eot|>

`to=self` is the reasoning channel, `to=user` / `to=commentary` are the answer, any other recipient is a tool call whose name is the recipient.  A turn's end is `<|eot|>` (the tokenizer's eot
token, a stop for serve); `<|eom|>` is one channel's end and the next channel follows.  A tool call is Meta's own ATEM spelling, `<atem:invoke name="F"><atem:parameter name="K">V</atem:parameter></atem:invoke>`
(parameters: scalars as written, booleans true/false, lists and objects as JSON).

`MuseDialect.feed_channels()` turns the stream into typed chunks, ("reasoning", text) and ("content", text); a whole tool call is a content chunk in the XML form OutputParser reads,
`<tool_call>\\n<function=NAME>\\n<arguments>{json}</arguments>\\n</function>\\n</tool_call>`, and the chunks of one call are held until `</atem:function_calls>` (a half-written call is never run).
A literal ` to=...<|message|>` that is not at a channel boundary is text: the dialect only reads a header after the start of the reply or after a `<|eom|>`.
"""
from __future__ import annotations

import json
import re

MSG = "<|message|>"
EOM, EOT = "<|eom|>", "<|eot|>"
LEAD = " to="
_START = "<|start|>assistant"
CALLS_OPEN, CALLS_CLOSE = "<atem:function_calls>", "</atem:function_calls>"
MAX_HEADER = 256             # a "recipient" longer than this is not one: the header was prose
_INVOKE = re.compile(r'<atem:invoke name="([^"]*)"\s*>(.*?)</atem:invoke>', re.S)
_PARAM = re.compile(r'<atem:parameter name="([^"]*)"\s*>(.*?)</atem:parameter>', re.S)


def _typed(value: str):
    """A parameter's text as the value it means: true / false / null literal, JSON for a list or object, else the text itself."""
    s = value.strip()
    if s == "true":
        return True
    if s == "false":
        return False
    if s == "null":
        return None
    if s[:1] in ("[", "{"):
        try:
            return json.loads(s)
        except ValueError:
            pass
    return value


def call_text(name: str, args: str) -> str:
    """One whole call in the form OutputParser reads."""
    return f"<tool_call>\n<function={name.strip()}>\n<arguments>{args}</arguments>\n</function>\n</tool_call>"


def calls_of(body: str) -> list[str]:
    """The ATEM call block `body` as the XML call texts it spells (one per invoke; [] when there is none)."""
    out: list[str] = []
    for name, inner in _INVOKE.findall(body):
        params = {k: _typed(v) for k, v in _PARAM.findall(inner)}
        out.append(call_text(name, json.dumps(params, ensure_ascii=False)))
    return out


def _earliest(buf: str, tags: tuple[str, ...]) -> tuple[int, str | None]:
    best, which = -1, None
    for t in tags:
        i = buf.find(t)
        if i >= 0 and (best < 0 or i < best):
            best, which = i, t
    return best, which


def _hold(buf: str, tags: tuple[str, ...]) -> int:
    """The index where a proper prefix of one of `tags` starts at the end of `buf` (-1: none): that tail waits for more text."""
    longest = max(len(t) for t in tags)
    for i in range(max(0, len(buf) - longest + 1), len(buf)):
        tail = buf[i:]
        if any(t.startswith(tail) and t != tail for t in tags):
            return i
    return -1


def _header_ok(b: str) -> bool:
    """`b` can still become a channel header (`<|start|>assistant to=NAME<|message|>`, sometimes without the `<|start|>assistant` part)."""
    if _START.startswith(b):
        return True
    h = (b[len(_START):] if b.startswith(_START) else b).lstrip()
    return h == "" or "to=".startswith(h) or h.startswith("to=") or "assistant".startswith(h) or h.startswith("assistant")


class MuseDialect:
    """Stateful: one per reply."""

    def __init__(self):
        self.state = "lead"          # lead | reasoning | content | tool | end
        self.buf = ""
        self.recipient = ""

    @property
    def in_reasoning(self) -> bool:
        return self.state == "reasoning"

    def feed_channels(self, text: str = "", final: bool = False, reason=None) -> list[tuple[str, str]]:
        self.buf += text
        out: list[tuple[str, str]] = []
        while self._step(out):
            pass
        if final:
            self._flush(out)
        return [(k, t) for k, t in out if t]

    # ------------------------------------------------------------------ the stream
    def _pass(self, out: list, kind: str, tags: tuple[str, ...]) -> bool:
        """Emit `buf` up to the next tag (its unclosed tail waits): True when something moved."""
        i, tag = _earliest(self.buf, tags)
        if tag is None:
            cut = _hold(self.buf, tags)
            if cut < 0:
                if self.buf:
                    out.append((kind, self.buf))
                    self.buf = ""
                    return True
                return False
            if cut:
                out.append((kind, self.buf[:cut]))
                self.buf = self.buf[cut:]
                return True
            return False
        if i:
            out.append((kind, self.buf[:i]))
        self.buf = self.buf[i + len(tag):]
        if tag in (EOM, EOT):
            self.state = "lead" if tag == EOM else "end"
        return True

    def _step(self, out: list) -> bool:
        if self.state == "end":
            self.buf = ""
            return False
        if self.state == "lead":
            if not self.buf:
                return False
            i = self.buf.find(MSG)
            if i >= 0:
                head = self.buf[:i]
                self.buf = self.buf[i + len(MSG):]
                k = head.rfind("to=")
                self.recipient = head[k + 3:].strip() if k >= 0 else ""
                self.state = ("reasoning" if self.recipient == "self" else
                              "tool" if self.recipient and self.recipient not in ("user", "commentary") else "content")
                return True
            if len(self.buf) <= MAX_HEADER and _header_ok(self.buf):
                return False                                     # the header is still arriving
            out.append(("content", self.buf))                    # no header: the reply is plain content
            self.buf = ""
            self.state = "content"
            return True
        if self.state == "reasoning":
            return self._pass(out, "reasoning", (EOM, EOT))
        if self.state == "content":
            return self._pass(out, "content", (EOM, EOT))
        if self.state == "tool":
            i = self.buf.find(CALLS_OPEN)
            _, tag = _earliest(self.buf, (EOM, EOT))
            if tag is not None and (i < 0 or self.buf.find(tag) < i):        # prose before any call block: it is content
                return self._pass(out, "content", (EOM, EOT))
            if i < 0:
                return False
            if i:
                self.buf = self.buf[i:]
            j = self.buf.find(CALLS_CLOSE)
            if j < 0:
                return False
            body = self.buf[:j + len(CALLS_CLOSE)]
            self.buf = self.buf[j + len(CALLS_CLOSE):]
            calls = calls_of(body)
            for c in calls:
                out.append(("content", c))
            if not calls:
                out.append(("content", body))                    # a call block nothing could read: text, as written
            return True
        return False

    def _flush(self, out: list) -> None:
        if not self.buf or self.state == "end":
            self.buf = ""
            return
        if self.state == "reasoning":
            out.append(("reasoning", self.buf))
        else:
            out.append(("content", self.buf))
        self.buf = ""
