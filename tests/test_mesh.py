"""The Python mesh tool: script checks, the runner, the renderer, and 3D design mode using it."""
import json
import struct

import numpy as np
import pytest

from ponder import Config
from ponder.files import load_bytes
from ponder.llm import ChatResponse
from ponder.mesh import (PythonMesh, _clean_env, check_script, extract_python, helper_docs, mesh_stats,
                         render_views, stl_triangles)
from ponder.modes import Mode, resolve
from ponder.service import Assistant

from test_modes_cad import CadLLM, fake_openscad  # noqa: F401  (fixture)
from test_pipeline import FakeFetcher, FakeSearch

# A closed box built from raw triangles: runs without manifold3d.
BOX = '''# box: raw triangles
from shep_mesh import *
w, d, h = {w}, 20, 10
v = np.array([[0,0,0],[w,0,0],[w,d,0],[0,d,0],[0,0,h],[w,0,h],[w,d,h],[0,d,h]], float)
f = [(0,2,1),(0,3,2),(4,5,6),(4,6,7),(0,1,5),(0,5,4),(1,2,6),(1,6,5),(2,3,7),(2,7,6),(3,0,4),(3,4,7)]
save_mesh(v, f)
'''


def box_stl(w=30.0, d=20.0, h=10.0) -> bytes:
    v = np.array([[0, 0, 0], [w, 0, 0], [w, d, 0], [0, d, 0], [0, 0, h], [w, 0, h], [w, d, h], [0, d, h]], float)
    f = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4), (1, 2, 6), (1, 6, 5), (2, 3, 7),
         (2, 7, 6), (3, 0, 4), (3, 4, 7)]
    tris = v[np.array(f)]
    out = bytearray(b"x" * 80 + struct.pack("<I", len(tris)))
    for t in tris:
        out += struct.pack("<12fH", 0, 0, 0, *t.ravel(), 0)
    return bytes(out)


def pm(**kw) -> PythonMesh:
    p = PythonMesh(image_size=96, **kw)
    p._available = True          # the scripts here only use numpy, so manifold3d isn't needed
    return p


# --- checks -----------------------------------------------------------------------------------
def test_check_script():
    assert check_script(BOX.format(w=30)) == []
    assert check_script("import math, itertools\nfrom shep_mesh import *\nsave(box(1, 2, 3))") == []
    bad = check_script("import os\nimport subprocess as sp\nfrom shep_mesh import *\nopen('x')\nnp.save('a', 1)\n"
                       "x = (1).__class__\nimport numpy as n2\nn2.load('f')\nfrom numpy import fromfile\n"
                       "eval('1')\ngetattr(np, 'load')\nfrom . import x\n")
    text = "\n".join(bad)
    for word in ("'os'", "'subprocess'", "open()", "numpy.save", "__class__", "numpy.load", "fromfile", "eval()",
                 "getattr()", "relative imports"):
        assert word in text, word
    assert check_script("def f(:\n")[0].startswith("SyntaxError")


def test_extract_python():
    assert extract_python("Here:\n```python\nfrom shep_mesh import *\nsave(box(1,1,1))\n```") == \
        "from shep_mesh import *\nsave(box(1,1,1))\n"
    assert extract_python("no code here") is None


def test_secrets_kept_from_scripts(monkeypatch):
    monkeypatch.setenv("DISCORD_TOKEN", "x")
    monkeypatch.setenv("PONDER_TOKEN", "y")
    monkeypatch.setenv("SAFE_THING", "z")
    env = _clean_env()
    assert "DISCORD_TOKEN" not in env and "PONDER_TOKEN" not in env and env["SAFE_THING"] == "z"


def test_helper_docs_list_the_shapes():
    docs = helper_docs()
    for name in ("torus(R, r, fn=96)", "load_stl(name)", "save(shape, name='design')", "save_mesh("):
        assert name in docs


# --- running and rendering ------------------------------------------------------------------------
def test_runner_builds_and_renders():
    r = pm().render(BOX.format(w=30))
    assert r.ok and r.size == (30.0, 20.0, 10.0) and abs(r.volume - 6000) < 1e-6 and r.triangles == 12
    assert set(r.images) == {"iso", "front", "right", "top"} and r.images["iso"].startswith(b"\x89PNG")
    assert "saved out/design.stl" in r.log


def test_runner_reports_errors_and_refusals():
    err = pm().run("from shep_mesh import *\nsave(box(1, 1, 1)) if False else None\nx = 1 / 0\n")
    assert not err.ok and "ZeroDivisionError" in err.errors[-1] and "shep_mesh_" not in "\n".join(err.errors)
    nothing = pm().run("from shep_mesh import *\nx = 1\n")
    assert not nothing.ok and "saved nothing" in nothing.errors[0]
    refused = pm().run("import os\nos.remove('x')\n")
    assert not refused.ok and refused.errors[0] == "The script wasn't run:"
    slow = pm(timeout=1.5).run("from shep_mesh import *\nwhile True:\n    pass\n")
    assert not slow.ok and "longer than" in slow.errors[0]


def test_runner_can_only_read_attachments():
    r = pm().run("from shep_mesh import *\nt = load_triangles('../../etc/passwd')\n")
    assert not r.ok and "can only open attached files" in r.errors[-1]
    stl = box_stl()
    ok = pm().render("from shep_mesh import *\nt = load_triangles('part.stl')\nt[..., 2] *= 2\nsave_triangles(t)\n",
                     {"uploads/part.stl": stl})
    assert ok.ok and ok.size == (30.0, 20.0, 20.0)


def test_renderer_and_stats():
    tris = stl_triangles(box_stl(10, 10, 10))
    size, vol, n, lo = mesh_stats(tris)
    assert size == (10.0, 10.0, 10.0) and abs(vol - 1000) < 1e-6 and n == 12 and lo == (0.0, 0.0, 0.0)
    imgs = render_views(tris, 64)
    assert len(imgs) == 4 and len({v for v in imgs.values()}) >= 2     # different views differ


def test_stl_attachments_keep_their_bytes():
    files = load_bytes([("parts/arm.stl", box_stl()), ("notes.txt", b"hello")])
    stl = next(f for f in files if f.path.endswith(".stl"))
    assert stl.data == box_stl() and "30.0 x 20.0 x 10.0 mm" in stl.text and "12 triangles" in stl.text


# --- 3D design mode with Python --------------------------------------------------------------------
class PyLLM(CadLLM):
    """Writes a broken script, fixes it, gets told it's too narrow, widens it."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.py_writes = 0
        self.saw_stl = ""

    def chat(self, model, messages, **kw):
        system, user = messages[0]["content"], messages[-1]["content"]
        if "Build the user's 3D-printable part in Python" in system:
            self.py_writes += 1
            self.saw_stl = user
            if "Attached STL files" in user:
                return ChatResponse("```python\nfrom shep_mesh import *\nt = load_triangles('arm.stl')\n"
                                    "t[..., 2] *= 3\nsave_triangles(t)\n```")
            return ChatResponse("```python\nfrom shep_mesh import *\nraise ValueError('oops')\n```")
        if "This Python design script failed" in system:
            assert "oops" in user
            return ChatResponse("```python\n" + BOX.format(w=30) + "```")
        if "fixes the problems found when the renders were checked" in system and "```python" in user:
            assert "Too small" in user and "30.0 × 20.0 × 10.0" in user
            return ChatResponse("```python\n" + BOX.format(w=41) + "```")
        if "check a 3D-printable part" in system:
            assert "Python script" in user
        return super().chat(model, messages, **kw)


def test_python_design_loop():
    llm = PyLLM()
    a = Assistant(Config(), llm=llm, search=FakeSearch(), fetcher=FakeFetcher(), pymesh=pm())
    events = []
    res = a.ask("Use Python to design a bracket for an MG996R servo", mode="cad", effort="high",
                on_event=lambda s, m, d: events.append((s, m)))
    assert res.mode == "design"
    paths = {f.path for f in res.files}
    py = next(f for f in res.files if f.path.endswith(".py") and f.path != "shep_mesh.py")
    assert "w, d, h = 41" in py.content and "shep_mesh.py" in paths
    stl = next(f for f in res.files if f.path.endswith(".stl"))
    assert stl_triangles(stl.data).reshape(-1, 3)[:, 0].max() == 41.0
    assert any(p.endswith("_iso.png") for p in paths)
    log = [m for _, m in events]
    assert "building it with Python (shep_mesh)" in log
    assert any("script error: ValueError: oops" in m for m in log)
    assert llm.checks == 2 and res.review.get("matches") is True


def test_attached_stl_goes_to_python():
    llm = PyLLM()
    a = Assistant(Config(), llm=llm, search=FakeSearch(), fetcher=FakeFetcher(), pymesh=pm())
    files = load_bytes([("arm.stl", box_stl())])
    res = a.ask("make this arm three times taller", mode="cad", effort="low", files=files)
    assert "arm.stl: STL mesh, 12 triangles" in llm.saw_stl
    out = next(f for f in res.files if f.path.endswith(".stl"))
    size, *_ = mesh_stats(stl_triangles(out.data))
    assert size == (30.0, 20.0, 30.0)


def test_falls_back_to_python_when_openscad_fails(tmp_path):
    from ponder.cad import OpenSCAD

    class Broken(OpenSCAD):
        def __init__(self):
            self.exe, self.timeout, self.image_size = "fake", 5, 64

        def render(self, code, views=None, extra_files=None):
            from ponder.cad import RenderResult
            return RenderResult(False, ["ERROR: Parser error in line 1"])

    llm = PyLLM()
    a = Assistant(Config(), llm=llm, search=FakeSearch(), fetcher=FakeFetcher(), openscad=Broken(), pymesh=pm())
    events = []
    res = a.ask("Design a bracket for an MG996R servo", mode="cad", effort="low",
                on_event=lambda s, m, d: events.append((s, m)))
    assert any("trying Python instead" in m for _, m in events)
    assert any(f.path.endswith(".stl") for f in res.files)


def test_stl_edit_without_mesh_tools_says_how_to_install():
    llm = PyLLM()
    missing = PythonMesh()
    missing._available = False
    a = Assistant(Config(), llm=llm, search=FakeSearch(), fetcher=FakeFetcher(), pymesh=missing)
    res = a.ask("make this arm taller", mode="cad", effort="low", files=load_bytes([("arm.stl", box_stl())]))
    assert "pip install manifold3d numpy" in res.answer and llm.py_writes == 0


# --- mid model tier --------------------------------------------------------------------------------
def test_mid_tier():
    m = Mode("cad", "3D", full={"model": "big:30b", "fast_model": "f:8b"}, lite={"model": "c:7b", "fast_model": "f:4b"},
             mid={"model": "c:14b", "fast_model": "f:4b"})
    assert resolve(m, ["c:14b", "f:4b"]).tier == "mid"
    assert resolve(m, ["c:14b", "f:4b"]).models["model"] == "c:14b"
    lite = resolve(m, ["c:7b", "f:4b"])
    assert lite.tier == "lite" and lite.models == {"model": "c:7b", "fast_model": "f:4b"}
    assert resolve(m, ["big:30b", "f:8b", "c:14b", "f:4b"]).tier == "full"
    assert m.all_models("mid") == ["c:14b", "f:4b"]


def test_builtin_modes_have_mid_and_python():
    from ponder.modes import load_modes
    from ponder.modes import BUILTIN
    modes = load_modes(BUILTIN)
    cad = modes.modes["cad"]
    assert cad.mid["model"] == "gemma4:12b" and cad.uses("python") and cad.design_tool == "auto"
    assert "gemma4:12b" in modes.models_to_pull("mid") and "qwen2.5-coder:14b" not in modes.models_to_pull("mid")


def test_shape_hint_from_volume():
    from ponder.cad import RenderResult
    block = RenderResult(True, size=(100.0, 100.0, 100.0), volume=995_510.0)
    assert "fills 100% of its bounding box" in block.measurements() and "NOT round" in block.measurements()
    ball = RenderResult(True, size=(100.0, 100.0, 100.0), volume=523_599.0)
    assert "like a solid sphere" in ball.shape_hint()
    can = RenderResult(True, size=(50.0, 50.0, 80.0), volume=157_080.0)
    assert "like a solid cylinder" in can.shape_hint()


def test_best_model_per_role_not_whole_tiers():
    from ponder.modes import BUILTIN, load_modes
    modes = load_modes(BUILTIN)
    cad, chat = modes.modes["cad"], modes.modes["chat"]
    # the mid main model is downloaded but not its fast partner: a smaller fast model is fine
    r = resolve(cad, ["gemma4:12b", "qwen3.5:2b"])
    assert r.models == {"model": "gemma4:12b", "fast_model": "qwen3.5:2b", "vision_model": "gemma4:12b"}
    assert r.tiers["model"] == "mid" and r.missing == []
    # a full-tier fast model is downloaded but the main model is lite: use the lite fast model
    r = resolve(chat, ["qwen3.5:9b", "qwen3.5:4b", "qwen3.5:2b"])
    assert r.models == {"model": "qwen3.5:4b", "fast_model": "qwen3.5:2b", "vision_model": "qwen3.5:4b"}
    assert r.tier == "lite"
    # nothing downloaded: ask for the full models
    r = resolve(chat, [])
    assert r.tier == "missing" and r.missing == ["qwen4:35b-a3b", "qwen3.5:9b"]


def test_outline_and_loft_building_blocks():
    import json as _json
    from ponder.cad import library
    from ponder.cad_plan import compile_plan
    from ponder.prompts import CAD_PARTS_SYSTEM
    for name in ("silhouette", "loft", "wheel_set"):
        assert name in library()
    # the toy-car example in the prompt is a valid plan that compiles
    raw = CAD_PARTS_SYSTEM.split('"a toy car 120 mm long" ->\n', 1)[1].split("\n\nIf the part", 1)[0]
    plan = _json.loads(raw.replace("{{", "{").replace("}}", "}"))
    code, warnings = compile_plan(plan)
    assert not warnings and "silhouette(side = [[0, 8], [8, 4]" in code and "wheel_set(wheelbase = 76" in code
    assert code.count("difference()") == 1


def test_loft_mesh_is_closed_and_measures_right():
    import importlib.util
    from collections import Counter
    from ponder.mesh import HELPER, mesh_stats
    spec = importlib.util.spec_from_file_location("shep_mesh_t", HELPER)
    sm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sm)
    sq = [(-10, 0), (10, 0), (10, 20), (-10, 20)]
    v, f = sm.loft_mesh([(0, sq), (50, sq)])
    size, vol, n, _ = mesh_stats(v[f])
    assert size == (50.0, 20.0, 20.0) and abs(vol - 20000) < 1e-6
    circle = [(10 * np.cos(a), 10 + 10 * np.sin(a)) for a in np.linspace(0, 2 * np.pi, 400, endpoint=False)]
    v, f = sm.loft_mesh([(60, sq), (0, circle), (30, sq)], n=48)       # any order, mixed outlines
    edges = Counter(tuple(sorted(e)) for t in f for e in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])))
    assert set(edges.values()) == {2}                                  # watertight
    assert mesh_stats(v[f])[1] > 0



def test_older_models_keep_working_after_an_update():
    from ponder.modes import BUILTIN, load_modes
    modes = load_modes(BUILTIN)
    cad, chat = modes.modes["cad"], modes.modes["chat"]
    old_pc = ["qwen2.5-coder:14b", "qwen3:14b", "qwen3:4b", "qwen3-vl:8b"]
    r = resolve(cad, old_pc)
    assert r.models == {"model": "qwen2.5-coder:14b", "fast_model": "qwen3:4b", "vision_model": "qwen3-vl:8b"}
    assert r.tier == "older" and not r.missing
    # pulling one new model takes over its role; the older ones fill the rest
    r = resolve(cad, old_pc + ["gemma4:12b"])
    assert r.models["model"] == "gemma4:12b" and r.models["vision_model"] == "gemma4:12b"
    assert r.models["fast_model"] == "qwen3:4b" and r.tier == "mixed"
    # a new lite model doesn't beat an older, bigger one
    r = resolve(chat, old_pc + ["qwen3.5:4b"])
    assert r.models["model"] == "qwen3:14b"
    assert "qwen3:14b" not in modes.models_to_pull("all")
