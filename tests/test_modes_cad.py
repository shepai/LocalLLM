"""Chat modes (full/lite models), research papers + BibTeX, and the 3D design loop."""
import json
import os
import stat
import struct
import sys
import textwrap

import pytest

from ponder import Config
from ponder.cad import OpenSCAD, design_name, extract_scad, read_stl
from ponder.llm import ChatResponse
from ponder.modes import load_modes, resolve
from ponder.papers import parse_arxiv, parse_s2, paper_title, to_bibtex
from ponder.search import SearchResult
from ponder.service import Assistant

from test_pipeline import FakeFetcher, FakeLLM, FakeSearch


# --- modes ---------------------------------------------------------------------------
def test_builtin_modes():
    ms = load_modes()
    assert set(ms.ids()) == {"chat", "cad", "code", "research"} and ms.default == "chat"
    cad = ms.get("cad")
    assert cad.uses("openscad") and cad.write_files and cad.full["vision_model"] == "qwen4:35b-a3b"
    assert ms.get("nonsense").id == "chat"
    assert ms.models_to_pull("lite", "cad") == ["qwen3.5:4b", "qwen3.5:2b"]


def test_resolve_prefers_full_then_lite():
    cad = load_modes().get("cad")
    full = resolve(cad, ["qwen4:35b-a3b", "qwen3.5:9b"])
    assert full.tier == "full" and full.models["model"] == "qwen4:35b-a3b" and full.models["vision_model"] == "qwen4:35b-a3b"
    lite = resolve(cad, ["qwen3.5:4b", "qwen3.5:2b"])
    assert lite.tier == "lite" and lite.models["vision_model"] == "qwen3.5:4b" and not lite.missing
    mixed = resolve(cad, ["qwen4:35b-a3b", "qwen3.5:4b"])
    assert mixed.tier == "mixed" and mixed.models["model"] == "qwen4:35b-a3b" and mixed.models["fast_model"] == "qwen3.5:4b"
    none = resolve(cad, [])
    assert none.tier == "missing" and none.models["model"] == "qwen4:35b-a3b" and none.missing == ["qwen4:35b-a3b", "qwen3.5:9b"]
    unknown = resolve(cad, None)
    assert unknown.tier == "full" and unknown.models["model"] == "qwen4:35b-a3b"


class ListingLLM(FakeLLM):
    def __init__(self, installed, **kw):
        super().__init__(**kw)
        self.installed = installed

    def list_models(self):
        return self.installed


def test_assistant_uses_mode_models_and_lite_fallback():
    llm = ListingLLM(["qwen3:4b", "qwen3:1.7b"], mode="direct")
    a = Assistant(Config(), llm=llm, search=FakeSearch(), fetcher=FakeFetcher())
    events = []
    res = a.ask("hi", mode="chat", on_event=lambda s, m, d: events.append((s, m)))
    assert {m for m, _, _ in llm.calls} <= {"qwen3:4b", "qwen3:1.7b"}
    assert any(s == "models" and "lite" in m for s, m in events)
    assert res.chat_mode == "chat" and res.effort == "low"   # chat mode's own effort


def test_explicit_model_and_effort_win():
    llm = ListingLLM([], mode="direct")
    cfg = Config.from_effort("high", model="my-model", explicit_models=frozenset({"model"}))
    a = Assistant(cfg, llm=llm, search=FakeSearch(), fetcher=FakeFetcher())
    events = []
    res = a.ask("hi", mode="code", on_event=lambda s, m, d: events.append((s, m)))
    assert res.effort == "high"
    assert "my-model" in {m for m, _, _ in llm.calls}
    assert any(s == "models" and "not downloaded" in m for s, m in events)


def test_mode_prompt_reaches_writer():
    llm = FakeLLM(mode="direct")
    a = Assistant(Config(), llm=llm, search=FakeSearch(), fetcher=FakeFetcher())
    a.ask("write a function", mode="code")
    assert any("coding mode" in m[0]["content"] for m in llm.messages)


# --- papers ----------------------------------------------------------------------------
S2 = {"data": [
    {"paperId": "x", "title": "A 3D-Printable Dataset for Fair Testing of Tactile Sensors",
     "authors": [{"name": "Dexter Shepherd"}, {"name": "Ada Lovelace"}, {"name": "Alan Turing"}],
     "year": 2026, "venue": "Sensors", "abstract": "We print textures to compare tactile sensors.",
     "externalIds": {"DOI": "10.3390/s26000001"}, "url": "https://s2/x", "citationCount": 3,
     "publicationTypes": ["JournalArticle"], "journal": {"name": "Sensors", "volume": "26", "pages": "1-12"}},
    {"paperId": "y", "title": "No abstract here", "authors": [], "year": 2020, "abstract": None,
     "externalIds": {}},
]}

ARXIV = b"""<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
  <entry>
    <id>http://arxiv.org/abs/2301.01234v2</id>
    <published>2023-01-03T00:00:00Z</published>
    <title>Slip Detection Through
      Bio-Inspired Tactile Feedback</title>
    <summary>We detect slip with a TacTip.</summary>
    <author><name>Dexter Shepherd</name></author>
    <arxiv:doi>10.1000/xyz</arxiv:doi>
  </entry>
</feed>"""


def test_parse_s2_and_arxiv():
    s2 = parse_s2(S2)
    assert s2[0]["doi"] == "10.3390/s26000001" and s2[0]["type"] == "article" and s2[0]["volume"] == "26"
    ax = parse_arxiv(ARXIV)
    assert ax[0]["arxiv"] == "2301.01234" and ax[0]["title"] == "Slip Detection Through Bio-Inspired Tactile Feedback"
    assert ax[0]["year"] == 2023 and ax[0]["doi"] == "10.1000/xyz"
    assert paper_title(s2[0]).startswith("Shepherd et al. (2026). A 3D-Printable Dataset")


def test_bibtex():
    s2 = parse_s2(S2)
    ax = parse_arxiv(ARXIV)
    bib = to_bibtex([s2[0], ax[0], dict(s2[0])])
    assert "@article{shepherd2026printable," in bib
    assert "doi = {10.3390/s26000001}" in bib and "journal = {Sensors}" in bib
    assert "eprint = {2301.01234}" in bib
    keys = [line.split("{", 1)[1].rstrip(",") for line in bib.splitlines() if line.startswith("@")]
    assert len(keys) == len(set(keys)) == 3      # duplicate keys get a suffix


class FakePapers:
    def __init__(self):
        self.queries = []

    def search(self, q, n=5):
        self.queries.append(q)
        meta = parse_s2(S2)[0]
        return [SearchResult(paper_title(meta), "https://doi.org/" + meta["doi"], "", content="Abstract: " + meta["abstract"], meta=meta)]


class CountingFetcher(FakeFetcher):
    def __init__(self):
        self.urls = []

    def fetch_many(self, urls, workers=6):
        self.urls += urls
        return super().fetch_many(urls, workers)


def test_research_mode_cites_papers_with_bibtex():
    class PaperLLM(FakeLLM):
        def chat(self, model, messages, **kw):
            if "writing the final answer" in messages[0]["content"]:
                self.messages.append(messages)
                return ChatResponse("Printed textures make fair tests [N1].")
            return super().chat(model, messages, **kw)
    papers, fetcher = FakePapers(), CountingFetcher()
    a = Assistant(Config(), llm=PaperLLM(solve_on_round=1), search=FakeSearch(), fetcher=fetcher, papers=papers)
    res = a.ask("review tactile benchmarks", mode="research", effort="low", output=True)
    assert papers.queries                                      # paper search was used
    assert all("doi.org" not in u for u in fetcher.urls)        # abstracts aren't re-fetched
    assert res.sources[0].kind == "paper" and res.sources[0].title.startswith("Shepherd et al.")
    assert "@article" in res.bibtex
    assert any(f.path == "references.bib" for f in res.files)
    assert "research mode" in [m for m in a.llm.messages if "writing the final answer" in m[0]["content"]][-1][0]["content"]


# --- STL + OpenSCAD -----------------------------------------------------------------------
CUBE_ASCII = "solid c\n" + "".join(
    f"facet normal 0 0 0\nouter loop\nvertex {a}\nvertex {b}\nvertex {c}\nendloop\nendfacet\n"
    for a, b, c in [("0 0 0", "10 0 0", "10 10 0"), ("0 0 0", "10 10 0", "0 10 0")]) + "endsolid c\n"


def cube_stl(s):
    v = [(0, 0, 0), (s, 0, 0), (s, s, 0), (0, s, 0), (0, 0, s), (s, 0, s), (s, s, s), (0, s, s)]
    faces = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4),
             (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7)]
    out = b"\0" * 80 + struct.pack("<I", len(faces))
    for f in faces:
        out += struct.pack("<3f", 0, 0, 0) + b"".join(struct.pack("<3f", *v[i]) for i in f) + b"\0\0"
    return out


def test_read_stl_ascii_and_binary():
    m = read_stl(CUBE_ASCII.encode())
    assert m.count == 2 and m.size() == (10.0, 10.0, 0.0)
    b = read_stl(cube_stl(20))
    assert b.count == 12 and b.size() == (20.0, 20.0, 20.0)
    assert abs(b.volume() - 8000) < 1e-6


def test_extract_scad():
    assert extract_scad("Here:\n```openscad\ncube(10);\n```\nDone") == "cube(10);\n"
    assert extract_scad("<<<FILE part.scad>>>\nsphere(5);\n<<<END FILE>>>") == "sphere(5);\n"
    assert extract_scad("difference() { cube(5); }") is not None
    assert extract_scad("I can't help with that.") is None
    assert design_name("Design me a servo bracket for an MG996R") == "servo_bracket_mg996r"
    assert design_name("edit", "parts/arm.scad") == "arm"


FAKE_SCAD = r'''#!PYTHON
import re, struct, sys
args = sys.argv[1:]
out = args[args.index("-o") + 1]
src = open("model.scad").read()
if "SYNTAX_ERROR" in src:
    print("ERROR: Parser error in file \"model.scad\", line 3: syntax error", file=sys.stderr)
    sys.exit(1)
if "EMPTY" in src:
    open(out, "w").write("solid empty\nendsolid empty\n"); sys.exit(0)
if out.endswith(".stl"):
    s = float(re.search(r"size\s*=\s*([\d.]+)", src).group(1))
    v = [(0,0,0),(s,0,0),(s,s,0),(0,s,0),(0,0,s),(s,0,s),(s,s,s),(0,s,s)]
    faces = [(0,2,1),(0,3,2),(4,5,6),(4,6,7),(0,1,5),(0,5,4),(1,2,6),(1,6,5),(2,3,7),(2,7,6),(3,0,4),(3,4,7)]
    data = b"\0"*80 + struct.pack("<I", len(faces))
    for f in faces:
        data += struct.pack("<3f",0,0,0) + b"".join(struct.pack("<3f",*v[i]) for i in f) + b"\0\0"
    open(out, "wb").write(data)
else:
    assert any(a.startswith("--camera=") for a in args), args
    open(out, "wb").write(b"\x89PNG\r\n\x1a\nFAKE" + out.encode())
print("Rendering done")
'''


@pytest.fixture
def fake_openscad(tmp_path):
    p = tmp_path / "openscad"
    p.write_text(FAKE_SCAD.replace("#!PYTHON", "#!" + sys.executable))
    p.chmod(p.stat().st_mode | stat.S_IEXEC)
    return OpenSCAD(str(p))


def test_openscad_runner(fake_openscad):
    r = fake_openscad.render("size = 25;\ncube(size);")
    assert r.ok and r.size == (25.0, 25.0, 25.0) and set(r.images) == {"iso", "front", "right", "top"}
    assert r.images["iso"].startswith(b"\x89PNG") and "25.0 × 25.0 × 25.0 mm" in r.measurements()
    bad = fake_openscad.render("SYNTAX_ERROR")
    assert not bad.ok and "Parser error" in bad.errors[0]
    empty = fake_openscad.render("EMPTY")
    assert not empty.ok and "empty" in empty.errors[0]
    missing = OpenSCAD.__new__(OpenSCAD)
    missing.exe, missing.timeout, missing.image_size = None, 5, 64
    assert not missing.available and not missing.render("cube(1);").ok


class CadLLM(FakeLLM):
    """Plays every 3D-design stage: buggy first draft, fix, a failed check, a revision."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.checks = 0
        self.check_images = []
        self.describe_prompts = []
        self.picks = 0

    def chat(self, model, messages, **kw):
        system, user = messages[0]["content"], messages[-1]["content"]
        self.calls.append((model, system[:40], kw.get("think")))
        self.messages.append(messages)
        if "decide how" in system:
            mode = "design" if "3D design mode" in system else "direct"
            return ChatResponse(json.dumps({"mode": mode, "reason": "r", "standalone_question": "servo bracket"}))
        if "Plan how to build" in system:
            return ChatResponse(json.dumps({"buildable": False, "parts": []}))   # this fake writes code
        if "quick look-ups" in system:
            return ChatResponse(json.dumps({"subquestions": [{"question": "servo size", "queries": ["MG996R servo dimensions"]}]}))
        if "extract facts" in system:
            return ChatResponse(json.dumps({"facts": ["The MG996R body is 40.7 x 19.7 x 42.9 mm."]}))
        if "Write the OpenSCAD design" in system:
            return ChatResponse("```openscad\nsize = 20;\nSYNTAX_ERROR\n```")
        if "fails to compile" in system:
            assert "Parser error" in user
            return ChatResponse("```openscad\nsize = 20;\ncube(size);\n```")
        if "You are shown rendered views" in system:
            self.check_images.append(len(messages[1].get("images", [])))
            self.describe_prompts.append(user)
            return ChatResponse(json.dumps({"shape": "cube", "description": "a plain solid cube", "features": [], "defects": []}))
        if "choose the best of several" in system:
            self.picks += 1
            return ChatResponse(json.dumps({"best": 2, "reason": "closest"}))
        if "check a 3D-printable part" in system:
            self.checks += 1
            assert "WITHOUT knowing what was asked" in user and "plain solid cube" in user
            if self.checks == 1:
                return ChatResponse(json.dumps({"matches": False, "problems": ["Too small: make it 41 mm to fit the servo"], "summary": "small"}))
            return ChatResponse(json.dumps({"matches": True, "problems": [], "summary": "good"}))
        if "Improve this OpenSCAD design" in system:
            assert "Too small" in user and "20.0 × 20.0 × 20.0" in user
            return ChatResponse("```openscad\nsize = 41;\ncube(size);\n```")
        if "3D design is finished" in system:
            return ChatResponse("A 41 mm bracket sized for the MG996R [N1].")
        return super().chat(model, messages, **kw)


def test_design_loop(fake_openscad):
    llm = CadLLM()
    a = Assistant(Config(), llm=llm, search=FakeSearch(), fetcher=FakeFetcher(), openscad=fake_openscad)
    events = []
    res = a.ask("Design a bracket for an MG996R servo", mode="cad", on_event=lambda s, m, d: events.append((s, m)))
    assert res.mode == "design" and res.chat_mode == "cad" and res.effort == "medium"
    paths = {f.path for f in res.files}
    assert paths == {"bracket_mg996r_servo.scad", "bracket_mg996r_servo.stl",
                     *{f"renders/bracket_mg996r_servo_{v}.png" for v in ("iso", "front", "right", "top")}}
    scad = next(f for f in res.files if f.path.endswith(".scad"))
    assert "size = 41;" in scad.content
    stl = next(f for f in res.files if f.path.endswith(".stl"))
    assert stl.is_binary and read_stl(stl.data).size() == (41.0, 41.0, 41.0)   # files match the final code
    assert llm.check_images == [3, 3]                  # three renders, each check (incl. the final re-check)...
    assert all("MG996R" not in p and "bracket" not in p for p in llm.describe_prompts)  # ...but not the request
    assert "qwen4:35b-a3b" in {m for m, _, _ in llm.calls}   # the full main model checks the renders too
    assert res.sources and res.sources[0].title          # spec note was cited
    assert any(s == "design" and "compile error" in m for s, m in events)
    assert "[1]" in res.answer and "```" not in res.answer


def test_design_more_checks_at_high_effort(fake_openscad):
    llm = CadLLM()
    a = Assistant(Config(), llm=llm, search=FakeSearch(), fetcher=FakeFetcher(), openscad=fake_openscad)
    events = []
    res = a.ask("Design a bracket for an MG996R servo", mode="cad", effort="high",
                on_event=lambda s, m, d: events.append((s, m)))
    assert llm.checks == 2 and res.review.get("matches") is True
    assert llm.picks == 1 and any("picked draft 2 of 2" in m for _, m in events)   # two drafts competed
    assert any("draft 2 of 2" in m for _, m in events)


def test_shape_library():
    from ponder.cad import library, prepare_code, standalone
    lib = library()
    assert {"torus", "tube", "enclosure", "lid", "hex_nut", "screw_hole", "standoff"} <= set(lib)
    assert "rotate_extrude" in lib["torus"].code and "Ring / donut" in lib["torus"].doc
    code = "torus(R = 30, r = 8);\ntranslate([90, 0, 0]) standoff(8, 3, 10);"
    assert prepare_code(code).startswith("use <shep_shapes.scad>")
    assert prepare_code("cube(10);") == "cube(10);"
    out = standalone("use <shep_shapes.scad>\n" + code)
    assert "use <" not in out
    mods = [l.split("(")[0] for l in out.splitlines() if l.startswith("module ")]
    assert mods == ["module torus", "module standoff", "module tube"]   # tube comes in via standoff
    own = "module torus(a) { cube(a); }\ntorus(5);"
    assert standalone(own).count("module torus") == 1                  # the design's own module wins
    for m in lib.values():                                             # every module is balanced
        assert m.code.count("{") == m.code.count("}") and m.code.count("(") == m.code.count(")")


def test_render_has_library_available(tmp_path):
    import stat as _stat
    script = tmp_path / "openscad"
    script.write_text("#!" + sys.executable + "\n"
                      "import os, sys\n"
                      "src = open('model.scad').read()\n"
                      "assert src.startswith('use <shep_shapes.scad>'), src[:40]\n"
                      "assert os.path.exists('shep_shapes.scad')\n"
                      "out = sys.argv[sys.argv.index('-o') + 1]\n"
                      "open(out, 'w').write('solid x\\nfacet normal 0 0 0\\nouter loop\\nvertex 0 0 0\\nvertex 1 0 0\\nvertex 0 1 0\\nendloop\\nendfacet\\nendsolid x\\n') if out.endswith('.stl') else open(out, 'wb').write(b'PNG')\n")
    script.chmod(script.stat().st_mode | _stat.S_IEXEC)
    r = OpenSCAD(str(script)).render("torus(20, 5);")
    assert r.ok, r.errors


def test_design_without_openscad():
    llm = CadLLM()
    missing = OpenSCAD.__new__(OpenSCAD)
    missing.exe, missing.timeout, missing.image_size = None, 5, 64
    a = Assistant(Config(), llm=llm, search=FakeSearch(), fetcher=FakeFetcher(), openscad=missing)
    res = a.ask("Design a bracket", mode="cad", effort="low")
    assert [f.path.split(".")[-1] for f in res.files] == ["scad"]
    assert any("OpenSCAD isn't installed" in p for p in res.file_problems)
    assert llm.checks == 0


def test_design_files_saved_and_served(fake_openscad, tmp_path):
    import threading
    import urllib.request
    from ponder.server import PonderHTTPServer
    from ponder.store import ChatStore
    store = ChatStore(tmp_path / "home")
    a = Assistant(Config(), llm=CadLLM(), search=FakeSearch(), fetcher=FakeFetcher(), openscad=fake_openscad)
    httpd = PonderHTTPServer(("127.0.0.1", 0), a, quiet=True, store=store)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_port}"
    try:
        info = json.loads(urllib.request.urlopen(base + "/api/info").read())
        assert {m["id"] for m in info["modes"]} == {"chat", "cad", "code", "research"}
        req = urllib.request.Request(base + "/api/ask", data=json.dumps({"question": "servo bracket", "mode": "cad"}).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
        events = [json.loads(l) for l in urllib.request.urlopen(req).read().decode().splitlines() if l.strip()]
        final = events[-1]
        assert final["type"] == "result" and final["chat_mode"] == "cad"
        kinds = {f["path"]: f["kind"] for f in final["files"]}
        assert kinds["renders/servo_bracket_iso.png"] == "image" and kinds["servo_bracket.stl"] == "model"
        png = urllib.request.urlopen(f"{base}/api/files/{final['files_id']}/renders/servo_bracket_iso.png")
        assert png.headers["Content-Type"] == "image/png" and png.read().startswith(b"\x89PNG")
        stl = urllib.request.urlopen(f"{base}/api/files/{final['files_id']}/servo_bracket.stl?inline=1").read()
        assert read_stl(stl).count == 12
        assert store.list_chats()[0]["mode"] == "cad"
    finally:
        httpd.shutdown()
        httpd.server_close()


# --- front ends ----------------------------------------------------------------------------
def test_discord_mode_flags_and_render_bundle():
    from ponder.discord_bot import bundle_outputs, parse_options
    from ponder.files import OutputFile
    assert parse_options("!3d !files make a hinge") == (None, True, "cad", "make a hinge")
    assert parse_options("!research !high review TacTips") == ("high", False, "research", "review TacTips")
    assert parse_options("!wow hi") == (None, False, None, "!wow hi")
    files = [OutputFile("hinge.scad", "cube(1);"), OutputFile("hinge.stl", data=b"solid"),
             OutputFile("renders/hinge_iso.png", data=b"\x89PNG"), OutputFile("renders/hinge_top.png", data=b"\x89PNG")]
    assert [n for n, _ in bundle_outputs(files)] == ["hinge_iso.png", "hinge_top.png", "shep-files.zip"]


def test_gui_controller_modes(fake_openscad, tmp_path):
    import time as _t
    from ponder.gui import GuiController
    from ponder.store import ChatStore
    c = GuiController(Config(), llm=CadLLM(), search=FakeSearch(), fetcher=FakeFetcher(),
                      store=ChatStore(tmp_path / "h"), output_root=tmp_path / "out")
    c.assistant.openscad = fake_openscad
    assert c.mode_id == "chat" and {m["id"] for m in c.modes()} == {"chat", "cad", "code", "research"}
    c.set_mode("cad")
    assert c.ask("Design a bracket for an MG996R servo", "medium", True)
    deadline, events = _t.time() + 15, []
    while not any(k in ("result", "error") for k, _ in events) and _t.time() < deadline:
        events += c.poll()
        _t.sleep(0.02)
    kind, data = events[-1]
    assert kind == "result", data
    result, folder, chat_id = data
    assert (folder / "renders" / "bracket_mg996r_servo_iso.png").exists()
    saved = c.store.get(chat_id)
    assert saved["mode"] == "cad" and saved["messages"][1]["chat_mode"] == "cad"
    c.new_chat(); c.mode_id = "chat"
    c.open_chat(chat_id)
    assert c.mode_id == "cad"


def test_models_cli(monkeypatch, capsys):
    from ponder import cli
    from ponder.llm import OllamaClient
    monkeypatch.setattr(OllamaClient, "list_models", lambda self: ["qwen3:14b", "qwen3:8b", "qwen3:4b"])
    pulled = []
    monkeypatch.setattr(OllamaClient, "pull", lambda self, name, cb=None: pulled.append(name))
    assert cli.main(["models"]) == 0
    out = capsys.readouterr().out
    assert "Chat (chat) — using models from an older SHEP version" in out and "shep models pull" in out
    assert "✗ qwen4:35b-a3b" in out
    assert cli.main(["models", "pull", "--lite", "--mode", "cad"]) == 0
    assert pulled == ["qwen3.5:4b", "qwen3.5:2b"]
    assert cli.main(["models", "pull", "--mode", "nope"]) == 2


def test_modes_init(tmp_path, monkeypatch):
    from ponder import cli
    from ponder.modes import load_modes
    assert cli.main(["modes", "init"]) == 0
    user = tmp_path / "shep_home" / "modes.toml"
    assert user.exists()
    user.write_text(user.read_text().replace('model = "qwen4:35b-a3b"', 'model = "llama3.1:8b"'))
    assert load_modes().get("chat").full["model"] == "llama3.1:8b"
    assert cli.main(["modes", "init"]) == 1      # won't overwrite


# --- parts plans ---------------------------------------------------------------------------
def test_compile_plan():
    from ponder.cad_plan import PlanError, compile_plan
    code, warnings = compile_plan({"name": "torus", "variables": {"R": 25, "r": 5},
                                   "parts": [{"op": "add", "shape": "torus", "params": {"R": "R", "r": "r"}}]})
    assert "R = 25;" in code and "torus(R = R, r = r);" in code and not warnings
    code, warnings = compile_plan({"variables": {"w": 40, "t": 3}, "parts": [
        {"op": "add", "shape": "rounded_box", "params": {"size": ["w", "w", "t"], "r": 3}},
        {"op": "subtract", "shape": "screw_hole", "params": {"d": 3.2, "h": "t + 1"}, "at": [15, 15, 0]},
        {"op": "add", "shape": "cylinder", "params": {"d": 5, "h": 2, "fn": 32, "colour": "red"}, "rotate": [0, 90, 0], "at": [0, 0, "t"]}]})
    assert "difference() {" in code and "translate([15, 15, 0]) screw_hole(d = 3.2, h = t + 1);" in code
    assert "translate([0, 0, t]) rotate([0, 90, 0]) cylinder(d = 5, h = 2, $fn = 32);" in code
    assert warnings and "colour" in warnings[0]
    for bad in ({"parts": []}, {"parts": [{"op": "add", "shape": "blob", "params": {}}]},
                {"parts": [{"op": "subtract", "shape": "cube", "params": {"size": 1}}]},
                {"variables": {"x": "big"}, "parts": [{"op": "add", "shape": "cube", "params": {"size": 1}}]},
                {"parts": [{"op": "add", "shape": "cube", "params": {"size": "zz * 2"}}]}):
        with pytest.raises(PlanError):
            compile_plan(bad)
    code, _ = compile_plan({"parts": [{"op": "add", "shape": "text_plate", "params": {"txt": "Hi there"}}]})
    assert 'txt = "Hi there"' in code


def test_strip_library_shadows():
    from ponder.cad import strip_library_shadows
    code = "module torus(R, r) {\n  difference() { cylinder(r = R, h = r); cylinder(r = R - r, h = r); }\n}\nmodule ear() { cube(1); }\ntorus(20, 5);\n"
    out, removed = strip_library_shadows(code)
    assert removed == ["torus"] and "module torus" not in out and "module ear" in out and "torus(20, 5);" in out


class PlanLLM(CadLLM):
    """Plans a torus as a cylinder first; the blind check catches it; the revised plan fixes it."""

    def __init__(self, revise_ok=True, **kw):
        super().__init__(**kw)
        self.revise_ok = revise_ok
        self.plans = 0

    def chat(self, model, messages, **kw):
        system, user = messages[0]["content"], messages[-1]["content"]
        if "Plan how to build" in system:
            self.plans += 1
            self.calls.append((model, "plan", None))
            return ChatResponse(json.dumps({"buildable": True, "name": "torus", "variables": {"size": 40},
                "parts": [{"op": "add", "shape": "cylinder", "params": {"d": "size", "h": "size"}}]}))
        if "this parts plan was checked" in system:
            assert "cylinder" in user and "Problems found" in user
            if not self.revise_ok:
                return ChatResponse(json.dumps({"buildable": True, "parts": [{"op": "add", "shape": "cylinder", "params": {"d": "size", "h": "size"}}], "variables": {"size": 40}}))
            return ChatResponse(json.dumps({"buildable": True, "name": "torus", "variables": {"R": 25, "r": 5, "size": 60},
                "parts": [{"op": "add", "shape": "torus", "params": {"R": "R", "r": "r"}}]}))
        if "Improve this OpenSCAD design" in system:     # code fallback: no better idea
            code = user.split("```openscad\n", 1)[1].split("```", 1)[0]
            return ChatResponse("```openscad\n" + code + "```")
        if "You are shown rendered views" in system:
            self.check_images.append(len(messages[1].get("images", [])))
            shape = "torus" if self.checks else "cylinder"
            return ChatResponse(json.dumps({"shape": shape, "description": f"a solid {shape}"}))
        if "check a 3D-printable part" in system:
            self.checks += 1
            ok = "a solid torus" in user
            return ChatResponse(json.dumps({"matches": ok, "problems": [] if ok else ["It's a cylinder, not a torus"], "summary": ""}))
        if "3D design is finished" in system:
            return ChatResponse("Here is your torus.")
        return super().chat(model, messages, **kw)


class SizedScad(OpenSCAD):
    """Fake OpenSCAD that 'renders' whatever the code says: size = N cube, torus -> 60 x 60 x 10."""

    def __init__(self):
        self.exe, self.timeout, self.image_size = "fake", 5, 64
        self.codes = []

    def render(self, code, views=None, extra_files=None):
        from ponder.cad import RenderResult
        self.codes.append(code)
        if "torus(" in code:
            size = (60.0, 60.0, 10.0)
        else:
            size = (40.0, 40.0, 40.0)
        return RenderResult(True, [], [], b"solid", {v: b"PNG" for v in ("iso", "front", "right", "top")}, size, 1.0, 10)


def test_design_from_parts_plan_with_blind_check_and_plan_revision():
    llm, scad = PlanLLM(), SizedScad()
    a = Assistant(Config(), llm=llm, search=FakeSearch(), fetcher=FakeFetcher(), openscad=scad)
    events = []
    res = a.ask("a torus 60 mm across", mode="cad", effort="high", on_event=lambda s, m, d: events.append((s, m)))
    scad_file = next(f for f in res.files if f.path.endswith(".scad"))
    assert "torus(R = R, r = r);" in scad_file.content and "module torus" in scad_file.content   # library inlined
    assert "use <" not in scad_file.content
    assert res.review.get("matches") is True and "Not right yet" not in res.answer
    assert llm.plans == 2                                              # two drafts at high effort
    assert any("plan: add cylinder" in m for _, m in events)


def test_honest_when_still_wrong():
    llm, scad = PlanLLM(revise_ok=False), SizedScad()
    a = Assistant(Config(), llm=llm, search=FakeSearch(), fetcher=FakeFetcher(), openscad=scad)
    events = []
    res = a.ask("a torus 60 mm across", mode="cad", effort="medium", on_event=lambda s, m, d: events.append((s, m)))
    assert res.answer.startswith("**Not right yet.** The last check found: It's a cylinder, not a torus")
    assert any("the plan didn't change" in m for _, m in events)
    assert any("couldn't produce a different version" in m for _, m in events)


def test_vision_output_is_capped(fake_openscad):
    class Opts(CadLLM):
        supports_options = True

        def __init__(self):
            super().__init__()
            self.max_tokens = {}

        def chat(self, model, messages, *, num_ctx=None, max_tokens=None, **kw):
            self.max_tokens[messages[0]["content"][:20]] = max_tokens
            return super().chat(model, messages, **kw)
    llm = Opts()
    a = Assistant(Config(), llm=llm, search=FakeSearch(), fetcher=FakeFetcher(), openscad=fake_openscad)
    a.ask("a bracket", mode="cad")
    assert llm.max_tokens.get("You are shown render") == 400
