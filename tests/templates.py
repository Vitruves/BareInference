# BareInference. Copyright (c) 2026 Johan H.G. Natter. All rights reserved.
# This file is public so that it can be read. It is not open source: without a prior written permission, the
# BareInference License, version 1 (see LICENSE) forbids any commercial use, any modification, any redistribution,
# any reuse of this code in another project, and its use to train, tune or evaluate a machine learning model.
# The chat templates of a folder through build/templates and through Python's jinja2, set up as in transformers:
# python3 tests/templates.py FOLDER
import json, subprocess, sys, pathlib
from datetime import datetime
from jinja2 import nodes
from jinja2.ext import Extension, loopcontrols
from jinja2.sandbox import ImmutableSandboxedEnvironment

CHAT = [("system", "Be brief."), ("user", "What is 2+2?"), ("assistant", "4"), ("user", ' And 3 * "3"?\n')]
CASES = [(1, 1, 1, 0), (1, 1, 1, 1), (0, 2, 1, 0), (1, 3, 1, 0), (0, 4, 1, 1), (0, 3, 0, 0)]

def refuse(message):
    raise ValueError(message)

def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
    return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

class Generation(Extension):                     # {% generation %} marks answers for training
    tags = {"generation"}
    def parse(self, parser):
        line = next(parser.stream).lineno
        return nodes.CallBlock(self.call_method("_same"), [], [], parser.parse_statements(["name:endgeneration"], drop_needle=True)).set_lineno(line)
    def _same(self, caller):
        return caller()

env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[loopcontrols, Generation])
env.filters["tojson"] = tojson
env.globals.update(raise_exception=refuse, strftime_now=lambda f: datetime.now().strftime(f))
bad = 0
for path in sorted(pathlib.Path(sys.argv[1]).glob("*.jinja")):
    verdicts = []
    for c, (first, n, gen, think) in enumerate(CASES):
        messages = [{"role": r, "content": t} for r, t in CHAT[first:first + n]]
        try:
            want = env.from_string(path.read_text()).render(messages=messages, add_generation_prompt=bool(gen), enable_thinking=bool(think), tools=None,
                                                             bos_token="<s>", eos_token="</s>", add_vision_id=False, preserve_thinking=False)
        except ValueError:
            want = None
        except Exception:                       # needs variables that a plain conversation does not have
            continue
        got = subprocess.run(["build/templates", str(path), str(c)], capture_output=True, timeout=20)
        text = got.stdout.decode(errors="replace") if got.returncode == 0 else None
        if text == want: continue
        at = next((i for i, (a, b) in enumerate(zip(text or "", want or "")) if a != b), min(len(text or ""), len(want or "")))
        verdicts.append(f"case {c}: " + (f"refused ({got.stderr.decode()[:90].strip()})" if text is None else "should have been refused" if want is None
                                        else f"at {at}: {text[at:at + 40]!r} instead of {want[at:at + 40]!r}"))
    if verdicts: bad += 1; print(path.name, "|", verdicts[0], f"(+{len(verdicts) - 1})" if len(verdicts) > 1 else "")
print(bad, "templates differ")
sys.exit(bad != 0)
