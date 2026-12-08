"""serve/test_tool_markup_split.py - two tool-call markup cases upstream fixed in its own server (b0dfd3792 and the
serve part of 461eeedf3), against this server's OutputParser and its streaming path:

1. an opener (`<tool_call>`, or a bare `<function=` with tool_call_recovery) split across two streaming chunks, at
   every place, also with a stop string held by the StopMatcher: the call is the call and no part of the opener
   reaches the client as text;
2. an inline `<tool_call>` that is not a call: inside a quotation on its line ("<tool_call><function=exec>" as an
   example in prose).  It must stay the reply's text - before, it opened a call that never ended, which ate the rest
   of the reply and announced a call named after the quoted example.  Inline calls that are calls keep working.

    python -m unittest serve.test_tool_markup_split -v
"""
from __future__ import annotations

import json
import sys
import unittest
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import ChatTemplate, OutputParser  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, serve  # noqa: E402

QWEN4_TPL = Path(__file__).resolve().parent / "fixtures" / "qwen4_chat_template.jinja"
SCHEMA = {"type": "object", "properties": {"command": {"type": "string"}}}
TOOLS = [{"name": n, "parameters": SCHEMA} for n in ("pwsh", "read")]
OPENAI_TOOLS = [{"type": "function", "function": t} for t in TOOLS]
CALL = "<tool_call><function=pwsh><parameter=command>ls</parameter></function></tool_call>"
CALL_NL = "<tool_call>\n<function=pwsh>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>"
BARE = "<function=pwsh>\n<parameter=command>\nls\n</parameter>\n</function>"


def run(raw, chunks=None, **kw):
    """-> (content text, [(name, arguments)], tool_start names) after the parser reads `raw` in `chunks`."""
    args = dict(thinking=False, tools=TOOLS, stream_tools=True, compact_think=True)
    args.update(kw)
    p = OutputParser(**args)
    evs = []
    for c in chunks if chunks is not None else [raw]:
        evs += p.feed(c)
    evs += p.finish("stop")
    content = "".join(e.text or "" for e in evs if e.kind == "content")
    calls = [(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"]
    starts = [e.call.name for e in evs if e.kind == "tool_start"]
    return content, calls, starts


def splits(raw, tag):
    """Every two-chunk split of `raw` inside (or at either end of) the last `tag`, then one character a chunk."""
    at = raw.rindex(tag)
    for k in range(at, at + len(tag) + 1):
        yield f"split@{k - at}", [raw[:k], raw[k:]]
    yield "char1", list(raw)


class SplitOpener(unittest.TestCase):
    def test_tool_call_opener_split_anywhere(self):
        for lead in ("好的。", "Checking: ", "Done.\n", ""):
            for call in (CALL, CALL_NL):
                raw = lead + call
                for recover in (False, True):
                    for mode, chunks in splits(raw, "<tool_call>"):
                        with self.subTest(raw=raw, recover=recover, mode=mode):
                            content, calls, starts = run(raw, chunks, recover=recover)
                            self.assertEqual(content, lead.rstrip("\n"))
                            self.assertEqual(calls, [("pwsh", {"command": "ls"})])
                            self.assertEqual(starts, ["pwsh"])

    def test_bare_function_opener_split_anywhere(self):
        # tool_call_recovery: a bare <function=NAME> at a line start is the call
        for lead in ("Running it.\n", ""):
            raw = lead + BARE
            for mode, chunks in splits(raw, "<function="):
                with self.subTest(raw=raw, mode=mode):
                    content, calls, _ = run(raw, chunks, recover=True)
                    self.assertEqual(content, lead.rstrip("\n"))
                    self.assertEqual(calls, [("pwsh", {"command": "ls"})])

    def test_partial_opener_that_is_text_is_not_lost(self):
        for raw in ("Use <tool_box and <", "a <function", "x <tool_call", "ends with <"):
            for mode, chunks in [("whole", None)] + list(splits(raw, "<")):
                with self.subTest(raw=raw, mode=mode):
                    content, calls, starts = run(raw, chunks, recover=True)
                    self.assertEqual(content, raw)
                    self.assertEqual((calls, starts), ([], []))


class InlineNotACall(unittest.TestCase):
    QUOTED = [
        'The tag is "<tool_call><function=exec>"',
        'The tag is "<tool_call><function=exec>" in the docs.',
        "The tag is '<tool_call><function=exec>'",
        "标签是“<tool_call><function=exec>”",
        "标签是「<tool_call><function=exec>」",
        "print('don\\'t <tool_call><function=exec></function></tool_call>')",
        'Say "use <tool_call><function=pwsh><parameter=command>ls</parameter></function></tool_call>" to run it.',
    ]
    PROSE = [
        "Write `<tool_call>` to call a tool.",
        "The tag is `<tool_call>`",
        "Use `<tool_call><function=exec></function></tool_call>`",
        "I'll use a <tool_call> block to run it.",
        "The opening tag is <tool_call>.",
        "Every call starts with <tool_call> and ends with </tool_call>",
    ]

    def test_quoted_and_prose_openers_stay_text(self):
        for raw in self.QUOTED + self.PROSE:
            for recover in (False, True):
                for mode, chunks in [("whole", None)] + list(splits(raw, "<tool_call>")):
                    with self.subTest(raw=raw, recover=recover, mode=mode):
                        content, calls, starts = run(raw, chunks, recover=recover)
                        self.assertEqual(content, raw)
                        self.assertEqual((calls, starts), ([], []))

    def test_inline_calls_are_still_calls(self):
        for lead in ("我来查看一下。", "It's done.", 'I will check "config.json"', "Run `a` now.",
                     "Checking: ", '他说“好”。', "```\nexample\n```\nDone."):
            raw = lead + CALL
            for mode, chunks in [("whole", None)] + list(splits(raw, "<tool_call>")):
                with self.subTest(raw=raw, mode=mode):
                    content, calls, _ = run(raw, chunks)
                    self.assertEqual(content, lead)
                    self.assertEqual(calls, [("pwsh", {"command": "ls"})])

    def test_malformed_inline_markup_keeps_the_text(self):
        # not a call the parser can read: the reply's text, all of it
        for raw in ("我来查看一下。<tool_call>", "我来查看一下。<tool_call><function=pw",
                    "我来查看一下。<tool_call>\n<=>\n</function>\n</tool_call>", "Checking: <tool_call></tool_call>"):
            for mode, chunks in [("whole", None)] + list(splits(raw, "<tool_call>")):
                with self.subTest(raw=raw, mode=mode):
                    content, calls, starts = run(raw, chunks)
                    self.assertEqual(content, raw)
                    self.assertEqual((calls, starts), ([], []))


class Served(unittest.TestCase):
    """The same through the server's streaming and non-streaming answers (Qwen4's template, a stop string)."""

    def chat(self, script, stream, stop=None):
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, script), tok, ChatTemplate(QWEN4_TPL))
        httpd = serve(svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        body = {"model": "m", "messages": [{"role": "user", "content": "hi"}], "tools": OPENAI_TOOLS,
                "stream": stream}
        if stop:
            body["stop"] = stop
        req = urllib.request.Request(f"http://127.0.0.1:{httpd.server_address[1]}/v1/chat/completions",
                                     data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            raw = r.read().decode()
        if not stream:
            b = json.loads(raw)
            m = b["choices"][0]["message"]
            return (b["choices"][0]["finish_reason"], m.get("content") or "",
                    [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in m.get("tool_calls") or []])
        text, calls, finish = "", {}, None
        for line in raw.splitlines():
            if not line.startswith("data: {"):
                continue
            c = json.loads(line[6:])
            if not c["choices"]:
                continue
            finish = c["choices"][0].get("finish_reason") or finish
            text += c["choices"][0]["delta"].get("content") or ""
            for tc in c["choices"][0]["delta"].get("tool_calls") or []:
                d = calls.setdefault(tc["index"], ["", ""])
                f = tc.get("function") or {}
                d[0] = f.get("name") or d[0]
                d[1] += f.get("arguments") or ""
        return finish, text, [(n, json.loads(a)) for n, a in calls.values()]

    def test_split_opener_with_a_stop_string(self):
        for stop in ([">>>"], ["<tool"], None):
            for stream in (False, True):
                with self.subTest(stop=stop, stream=stream):
                    got = self.chat("plan</think>好的。" + CALL, stream, stop)
                    self.assertEqual(got, ("tool_calls", "好的。", [("pwsh", {"command": "ls"})]))

    def test_quoted_opener_is_the_answer(self):
        for answer in ('The tag is "<tool_call><function=exec>" in the docs.', "标签是“<tool_call><function=exec>”"):
            for stream in (False, True):
                with self.subTest(answer=answer, stream=stream):
                    self.assertEqual(self.chat("plan</think>" + answer, stream), ("stop", answer, []))


if __name__ == "__main__":
    unittest.main()
