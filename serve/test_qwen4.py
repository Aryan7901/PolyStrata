"""serve/test_qwen4.py - Qwen4-35B-A3B's chat format: its own effort levels (xhigh, high = its default, low, off), the
compact reasoning "<think>...</think>answer" with no line breaks (llama.cpp #33626), and the budget's close in that
form.  The template is the GGUF's (serve/fixtures/qwen4_chat_template.jinja).

    python -m unittest serve.test_qwen4 -v
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import ChatTemplate, OutputParser, effort_kwargs  # noqa: E402
from serve.server import REASONING_CLOSE, REASONING_WRAP_UP, closed_with  # noqa: E402

TPL = Path(__file__).resolve().parent / "fixtures" / "qwen4_chat_template.jinja"
USER = [{"role": "user", "content": "hi"}]


def effort_line(tpl, **kw):
    prompt = tpl.render(USER, enable_thinking=kw.pop("enable_thinking", True), **kw)
    return prompt.split("\n", 2)[1].replace("<|im_end|>", ""), prompt


class Qwen4Template(unittest.TestCase):
    def setUp(self):
        self.tpl = ChatTemplate(TPL)

    def test_levels_and_compact(self):
        self.assertEqual(self.tpl.effort_levels, ("xhigh", "high", "low", "off"))
        self.assertTrue(self.tpl.compact_think)

    def test_efforts(self):
        for asked, want in (("low", "low"), ("medium", "high"), ("high", "high"), ("xhigh", "xhigh"),
                            ("max", "xhigh")):
            line, prompt = effort_line(self.tpl, **effort_kwargs(asked))
            self.assertEqual(line, f"Reasoning effort is set to {want}.", asked)
            self.assertTrue(prompt.endswith("<|im_start|>assistant\n<think>"), asked)
        line, prompt = effort_line(self.tpl, **effort_kwargs("off"))
        self.assertEqual(line, "Reasoning effort is set to off.")
        self.assertTrue(prompt.endswith("<think></think>"))
        line, _ = effort_line(self.tpl)
        self.assertEqual(line, "Reasoning effort is set to high.")

    def test_other_templates_keep_high_as_xhigh(self):
        flash = ChatTemplate(Path(__file__).resolve().parent / "chat_template.jinja")
        self.assertNotIn("high", flash.effort_levels)
        self.assertIn("Reasoning effort is set to xhigh.", flash.render(USER, **effort_kwargs("high")))


class Qwen4Parser(unittest.TestCase):
    def parse(self, text, **kw):
        p = OutputParser(thinking=True, compact_think=True, **kw)
        evs = p.feed(text) + p.finish()
        out = {}
        for e in evs:
            out[e.kind] = out.get(e.kind, "") + (e.text or "")
        return out

    def test_answer_right_after_think_end(self):
        out = self.parse("17*23 = 391.</think>391")
        self.assertEqual(out.get("reasoning"), "17*23 = 391.")
        self.assertEqual(out.get("content"), "391")

    def test_close_is_compact(self):
        self.assertEqual(closed_with(REASONING_CLOSE, "</think>", compact=True), "</think>")
        self.assertTrue(closed_with(REASONING_WRAP_UP, "</think>", compact=True).endswith("answer.</think>"))
        self.assertEqual(closed_with(REASONING_CLOSE, "</think>"), REASONING_CLOSE)


if __name__ == "__main__":
    unittest.main()
