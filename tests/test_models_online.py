"""Finding and downloading existing STL models, showing them, and editing them in a follow-up."""
import io
import json
import zipfile

import pytest

import ponder.models_online as MO
from ponder import Config
from ponder.llm import ChatResponse
from ponder.models_online import ModelHit, Thingiverse, WebModels, download, github_raw, is_stl, links_on_page, unpack
from ponder.server import wants_edit
from ponder.service import Assistant
from ponder.store import ChatStore

from test_mesh import PyLLM, box_stl, pm
from test_pipeline import FakeFetcher, FakeSearch

np = pytest.importorskip("numpy")


def zipped(**files):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, data in files.items():
            z.writestr(name, data)
    return buf.getvalue()


def test_stl_checks_and_zip_unpacking():
    stl = box_stl()
    assert is_stl(stl) and not is_stl(b"<html>" + b"x" * 200)
    assert unpack("a/b/part.stl", stl) == [("part.stl", stl)]
    z = zipped(**{"files/body.stl": stl, "files/readme.txt": b"hi", "images/x.png": b"\x89PNG"})
    assert unpack("thing.zip", z) == [("body.stl", stl)]
    assert unpack("page.html", b"<html></html>" * 20) == []


def test_links_on_a_page_and_github_raw_files():
    page = b'''<a href="/o/r/blob/main/stl/body.stl">body</a> <a href='parts.zip'>all</a>
               <a href="https://cdn.example.com/x.STL?v=2">x</a> <a href="readme.md">r</a>'''
    links = links_on_page("https://github.com/o/r", page)
    assert links == ["https://raw.githubusercontent.com/o/r/main/stl/body.stl", "https://github.com/o/parts.zip",
                     "https://cdn.example.com/x.STL?v=2"]
    assert github_raw("https://example.com/a.stl") == "https://example.com/a.stl"


def test_thingiverse_search_keeps_credits_and_sends_the_token():
    seen = []

    def get(url, headers=None, limit=0, timeout=0):
        seen.append((url, headers))
        if "/search/" in url:
            return json.dumps({"hits": [{"id": 7, "name": "Hilux"}, {"id": 8, "name": "No STL"}]}).encode()
        if url.endswith("/things/7"):
            return json.dumps({"name": "Toyota Hilux 1:24", "public_url": "https://www.thingiverse.com/thing:7",
                               "creator": {"name": "maker"}, "license": "Creative Commons - Attribution"}).encode()
        if url.endswith("/things/7/files"):
            return json.dumps([{"name": "body.stl", "download_url": "https://api.thingiverse.com/files/1/download"},
                               {"name": "notes.pdf", "download_url": "https://x/pdf"}]).encode()
        if url.endswith("/things/8"):
            return b"{}"
        if url.endswith("/things/8/files"):
            return b"[]"
        raise AssertionError(url)
    hits = Thingiverse("tok", get).search("toyota hilux", 2)
    assert len(hits) == 1
    h = hits[0]
    assert (h.title, h.author, h.license, h.files) == ("Toyota Hilux 1:24", "maker", "Creative Commons - Attribution",
                                                       [("body.stl", "https://api.thingiverse.com/files/1/download")])
    assert seen[0][0].startswith("https://api.thingiverse.com/search/toyota%20hilux/")
    assert all(hd == {"Authorization": "Bearer tok"} for _, hd in seen)


def small_stl():
    import struct
    tri = struct.pack("<12fH", 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0)
    return b"\0" * 80 + struct.pack("<I", 1) + tri


def fake_web(stl):
    def get(url, headers=None, limit=0, timeout=0):
        if url.endswith(".stl"):
            return stl
        if url.endswith("/0"):
            return (b"<title>Hilux model</title> CC-BY-4.0 <a href='hilux_body.stl'>STL</a>"
                    b"<a href='wheel.stl'>wheel</a>")
        return b"<html>no files here</html>"
    return get


def test_web_search_finds_pages_with_stl_links():
    hits = WebModels(FakeSearch(), fake_web(box_stl())).search("toyota hilux", 3)
    assert hits and hits[0].title == "Hilux model" and hits[0].license.startswith("CC-BY-4.0")
    assert [n for n, _ in hits[0].files] == ["hilux_body.stl", "wheel.stl"]          # page order
    got = download(hits[0], lambda url, *a, **k: box_stl() if "wheel" in url else small_stl())
    assert [n for n, _ in got.stls] == ["wheel.stl", "hilux_body.stl"]               # biggest first


class FindLLM(PyLLM):
    def chat(self, model, messages, **kw):
        import re
        system, user = messages[0]["content"], messages[-1]["content"]
        if "short search phrase for 3D model sites" in system:
            return ChatResponse(json.dumps({"query": "toyota hilux"}))
        if "Build the user's 3D-printable part in Python" in system and "Attached STL files" in user:
            self.py_writes += 1
            self.saw_stl = user
            name = re.search(r"- (\S+\.stl)", user.split("Attached STL files", 1)[1]).group(1)
            return ChatResponse(f"```python\nfrom shep_mesh import *\nt = load_triangles('{name}')\n"
                                "t[..., 2] *= 3\nsave_triangles(t)\n```")
        return super().chat(model, messages, **kw)


def test_find_existing_model_downloads_shows_and_credits_it(monkeypatch):
    monkeypatch.setattr(MO, "_get", fake_web(box_stl()))
    monkeypatch.setattr(MO, "_post", lambda *a, **k: b'{"data": {"result": {"items": []}}}')
    monkeypatch.delenv("SHEP_THINGIVERSE_TOKEN", raising=False)
    a = Assistant(Config(), llm=FindLLM(), search=FakeSearch(), fetcher=FakeFetcher(), pymesh=pm())
    res = a.ask("go online and find an existing Toyota Hilux model and show me it", mode="cad", effort="medium")
    paths = [f.path for f in res.files]
    assert "models/1_hilux_model/hilux_body.stl" in paths and "models/1_hilux_model/preview_iso.png" in paths
    assert "models/SOURCES.md" in paths
    sources = next(f.content for f in res.files if f.path == "models/SOURCES.md")
    assert "https://example.com/toyota-hilux-stl-file-download/0" in sources and "CC-BY-4.0" in sources
    assert "[Hilux model](https://example.com/toyota-hilux-stl-file-download/0)" in res.answer
    assert "Licence: CC-BY-4.0" in res.answer and "write a script to edit it" in res.answer


def test_a_pasted_stl_link_is_fetched_directly(monkeypatch):
    monkeypatch.setattr(MO, "_get", fake_web(box_stl()))
    a = Assistant(Config(), llm=FindLLM(), search=FakeSearch(), fetcher=FakeFetcher(), pymesh=pm())
    res = a.ask("download https://github.com/o/r/blob/main/arm.stl", mode="cad", effort="low")
    assert [f.path for f in res.files if f.path.endswith(".stl")] == ["models/1_arm_stl/arm.stl"]


def test_nothing_found_says_how_to_help(monkeypatch):
    monkeypatch.setattr(MO, "_get", lambda *a, **k: b"<html>nothing</html>")
    a = Assistant(Config(), llm=FindLLM(), search=FakeSearch(), fetcher=FakeFetcher(), pymesh=pm())
    res = a.ask("find an existing model of a portal 2 core online", mode="cad", effort="low")
    assert not res.files and "paste a link" in res.answer and "Printables" in res.answer


def test_follow_ups_edit_the_last_model(tmp_path):
    assert wants_edit("make it 20% bigger") and wants_edit("cut a 5 mm hole in model 2")
    assert not wants_edit("now design a new cup instead") and not wants_edit("thanks!")
    store = ChatStore(tmp_path)
    chat = store.create("find a hilux", mode="cad")
    stl = box_stl()
    fid = store.save_outputs([MO_out("models/1_hilux/body.stl", stl), MO_out("models/1_hilux/wheel.stl", stl),
                              MO_out("models/2_other/other.stl", stl), MO_out("models/SOURCES.md", text="x")],
                             chat["id"])
    store.append(chat["id"], [{"role": "user", "content": "find a hilux"},
                              {"role": "assistant", "content": "found", "files_id": fid}])
    chat = store.get(chat["id"])
    assert [n for n, _ in store.previous_models(chat, "make it bigger")] == ["body.stl", "wheel.stl"]
    assert [n for n, _ in store.previous_models(chat, "scale model 2 by half")] == ["other.stl"]


def MO_out(path, data=None, text=""):
    from ponder.files import OutputFile
    return OutputFile(path, text, data)


def test_edit_follow_up_reaches_the_python_editor(tmp_path):
    """An attached (or carried over) STL goes to the Python path, which edits it."""
    from ponder.files import model_input
    llm = PyLLM()
    a = Assistant(Config(), llm=llm, search=FakeSearch(), fetcher=FakeFetcher(), pymesh=pm())
    res = a.ask("make it 3 times taller", mode="cad", effort="low", files=[model_input("F1", "arm.stl", box_stl())])
    assert llm.py_writes and "Attached STL files" in llm.saw_stl
    assert any(f.path.endswith(".stl") for f in res.files)


def test_finding_isnt_triggered_by_ordinary_designs():
    a = Assistant(Config(), llm=FindLLM(), search=FakeSearch(), fetcher=FakeFetcher(), pymesh=pm())
    r = a._researcher if hasattr(a, "_researcher") else None
    from ponder.agent import Researcher
    r = Researcher(Config(), llm=FindLLM(), search=FakeSearch(), fetcher=FakeFetcher())
    assert r._wants_existing("go online and find an existing model and show me it")
    assert r._wants_existing("download this https://www.printables.com/model/123-hilux")
    assert r._wants_existing("can you find me a ready-made STL of a gear")
    assert not r._wants_existing("design a phone stand with a 70 degree angle")
    assert not r._wants_existing("make a box that fits this model")


@pytest.mark.parametrize("mode", ["cad", "chat"])
def test_server_carries_the_found_model_into_the_follow_up(tmp_path, monkeypatch, mode):
    """Find a model over the web API, then "make it taller": the STL arrives as an attachment."""
    import threading
    import urllib.request
    from ponder.server import PonderHTTPServer
    monkeypatch.setattr(MO, "_get", fake_web(box_stl()))
    llm = FindLLM()
    a = Assistant(Config(), llm=llm, search=FakeSearch(), fetcher=FakeFetcher(), pymesh=pm())
    httpd = PonderHTTPServer(("127.0.0.1", 0), a, token="k", quiet=True, store=ChatStore(tmp_path))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_port}"

    def ask(body):
        req = urllib.request.Request(base + "/api/ask", data=json.dumps(body).encode(),
                                     headers={"Authorization": "Bearer k", "Content-Type": "application/json"})
        lines = [json.loads(x) for x in urllib.request.urlopen(req, timeout=30).read().splitlines()]
        return next(x for x in lines if x["type"] in ("result", "error"))
    try:
        first = ask({"question": "find an existing hilux 3D model online", "mode": mode, "effort": "low"})
        assert first["type"] == "result" and first["files_id"]
        assert any(f["path"].endswith("hilux_body.stl") for f in first["files"])
        second = ask({"question": "make it 3 times taller", "chat_id": first["chat_id"], "effort": "low"})
        assert second["type"] == "result"
        assert "Attached STL files" in llm.saw_stl and "hilux_body.stl" in llm.saw_stl
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_chat_mode_finds_the_model_the_chat_was_about(monkeypatch):
    monkeypatch.setattr(MO, "_get", fake_web(box_stl()))
    seen = []

    class L(FindLLM):
        def chat(self, model, messages, **kw):
            if "short search phrase for 3D model sites" in messages[0]["content"]:
                seen.append(messages[-1]["content"])
            return super().chat(model, messages, **kw)
    a = Assistant(Config(), llm=L(), search=FakeSearch(), fetcher=FakeFetcher(), pymesh=pm())
    history = [{"role": "user", "content": "could you 3D print a Toyota Hilux?"},
               {"role": "assistant", "content": "Certainly, sir. A 1:24 body would print well."}]
    res = a.ask("go online and find an existing model and show me it", history=history, mode="chat", effort="low")
    assert seen and "Toyota Hilux" in seen[0]
    assert any(f.path.endswith(".stl") for f in res.files)
    plain = a.ask("find me a good recipe online for pancakes", mode="chat", effort="low")
    assert not any(f.path.endswith(".stl") for f in plain.files)


def threemf(scale=1.0):
    """A 3MF with a component (in a separate model file) placed by a build transform."""
    mesh = ("<object id='1' type='model'><mesh><vertices>" +
            "".join(f"<vertex x='{x}' y='{y}' z='{z}'/>" for x, y, z in
                    [(0, 0, 0), (10, 0, 0), (0, 10, 0), (0, 0, 10)]) +
            "</vertices><triangles><triangle v1='0' v2='2' v3='1'/><triangle v1='0' v2='1' v3='3'/>"
            "<triangle v1='0' v2='3' v3='2'/><triangle v1='1' v2='2' v3='3'/></triangles></mesh></object>")
    ns = "xmlns='http://schemas.microsoft.com/3dmanufacturing/core/2015/02' " \
         "xmlns:p='http://schemas.microsoft.com/3dmanufacturing/production/2015/06'"
    part = f"<model {ns}><resources>{mesh}</resources></model>"
    main = (f"<model {ns}><resources><object id='2' type='model'><components>"
            f"<component p:path='/3D/Objects/part.model' objectid='1' transform='{scale} 0 0 0 {scale} 0 0 0 {scale} 0 0 0'/>"
            "</components></object></resources><build><item objectid='2' transform='1 0 0 0 1 0 0 0 1 5 0 0'/></build></model>")
    return zipped(**{"3D/3dmodel.model": main, "3D/Objects/part.model": part, "[Content_Types].xml": "<x/>"})


def test_3mf_files_become_stls():
    from ponder.mesh import mesh_stats, stl_triangles
    stl = MO.threemf_to_stl(threemf(2.0))
    assert stl and is_stl(stl)
    size, vol, n, lo = mesh_stats(stl_triangles(stl))
    assert n == 4 and size == pytest.approx((20, 20, 20)) and lo == pytest.approx((5, 0, 0))
    assert [n for n, _ in unpack("cube.3mf", threemf())] == ["cube.stl"]
    assert [n for n, _ in unpack("pack.zip", zipped(**{"a/cube.3mf": threemf()}))] == ["cube.stl"]
    assert MO.threemf_to_stl(b"PK not a zip") is None


def fake_printables(calls, stl_bytes):
    def post(url, payload, timeout=0, headers=None):
        assert url == "https://api.printables.com/graphql/"
        q, v = payload["query"], payload["variables"]
        calls.append((q.split("(")[0], v))
        if q.startswith("query SearchModels"):
            return json.dumps({"data": {"result": {"items": [{"id": "11"}, {"id": "12"}]}}}).encode()
        if q.startswith("query ModelFiles"):
            if v["id"] == "12":
                return json.dumps({"data": {"model": {"id": "12", "stls": []}}}).encode()
            return json.dumps({"data": {"model": {"id": "11", "name": "Toyota Hilux 1:24", "slug": "toyota-hilux",
                               "user": {"publicUsername": "maker"},
                               "stls": [{"id": "1", "name": "wheel.stl", "fileSize": 100},
                                        {"id": "2", "name": "body.stl", "fileSize": 5000},
                                        {"id": "3", "name": "huge.stl", "fileSize": 10**9}]}}}).encode()
        if q.startswith("mutation GetDownloadLink"):
            assert v["fileType"] == "stl" and v["source"] == "model_detail" and v["modelId"] == "11"
            return json.dumps({"data": {"getDownloadLink": {"ok": True, "output": {
                "link": f"https://files.printables.com/{v['id']}.stl"}}}}).encode()
        raise AssertionError(q)
    return post


def test_printables_search_and_download_links():
    calls = []
    hits = MO.Printables(fake_printables(calls, box_stl()), token="").search("toyota hilux", 2)
    assert len(hits) == 1
    h = hits[0]
    assert (h.title, h.author, h.page, h.source) == ("Toyota Hilux 1:24", "maker",
                                                     "https://www.printables.com/model/11-toyota-hilux", "printables")
    assert [n for n, _ in h.files] == ["body.stl", "wheel.stl"]       # biggest first, the 1 GB file skipped
    assert h.license == ""
    assert calls[0] == ("query SearchModels", {"query": "toyota hilux", "limit": 8})
    assert MO.Printables.model_id("https://www.printables.com/model/123456-hilux-body") == "123456"
    assert MO.Printables.model_id("https://www.printables.com/de/model/77") == "77"


def test_printables_comes_first_and_links_work(monkeypatch):
    calls = []
    monkeypatch.setattr(MO, "_post", fake_printables(calls, box_stl()))
    monkeypatch.setattr(MO, "_get", lambda url, *a, **k: box_stl())
    a = Assistant(Config(), llm=FindLLM(), search=FakeSearch(), fetcher=FakeFetcher(), pymesh=pm())
    res = a.ask("find an existing toyota hilux model online", mode="cad", effort="low")
    assert [f.path for f in res.files if f.path.endswith(".stl")] == \
        ["models/1_toyota_hilux_1_24/body.stl", "models/1_toyota_hilux_1_24/wheel.stl"]
    assert "[Toyota Hilux 1:24](https://www.printables.com/model/11-toyota-hilux)** by maker" in res.answer
    calls.clear()
    res = a.ask("download https://www.printables.com/model/11-toyota-hilux", mode="cad", effort="low")
    assert calls[0] == ("query ModelFiles", {"id": "11"}) and not any(c[0] == "query SearchModels" for c in calls)
    assert any(f.path.endswith("body.stl") for f in res.files)


def test_queries_drop_filler_and_get_shorter():
    assert MO.clean_query("toyota hilux 3d model") == "toyota hilux"
    assert MO.clean_query("Portal 2 core STL file for printing") == "Portal 2 core"
    assert MO.shorter_queries("toyota hilux surf model") == ["toyota hilux surf", "toyota hilux", "toyota"]


def test_printables_retries_shorter_and_reports_why():
    seen = []

    def post(url, payload, timeout=0, headers=None):
        q, v = payload["query"], payload["variables"]
        if q.startswith("query SearchModels"):
            seen.append(v["query"])
            items = [{"id": "5"}] if v["query"] == "portal 2" else []
            return json.dumps({"data": {"result": {"items": items}}}).encode()
        if q.startswith("query ModelFiles"):
            return json.dumps({"data": {"model": {"id": "5", "name": "Core", "stls": [
                {"id": "9", "name": "core.stl", "fileSize": 10}]}}}).encode()
        if q.startswith("mutation"):
            return json.dumps({"errors": [{"message": "Variable fileType got invalid value"}],
                               "data": {"getDownloadLink": None}}).encode()
        return b'{"data": {"model": null}}'
    p = MO.Printables(post, token="tok")
    assert p.search("portal 2 core", 2) == []
    assert seen == ["portal 2 core", "portal 2"]
    assert p.problems and "invalid value" in p.problems[0] and "Core" in p.problems[0]


def test_colours():
    from ponder.colour import colour_in, colour_of, colour_only, to_3mf, with_colour
    assert colour_in("edit it so it is green") == ("green", (40, 150, 60))
    assert colour_in("make it dark green")[0] == "dark green" and colour_in("#2e8b57 please")[1] == (46, 139, 87)
    assert colour_only("make it green") and colour_only("colour it red")
    assert not colour_only("make it green and 20% bigger") and not colour_only("make it bigger")
    stl = with_colour(box_stl(), (40, 150, 60))
    assert colour_of(stl) == (40, 150, 60) and is_stl(stl) and len(stl) == len(box_stl())
    back = MO.threemf_to_stl(to_3mf(stl, (40, 150, 60), "box"))
    from ponder.mesh import mesh_stats, stl_triangles
    got, want = mesh_stats(stl_triangles(back)), mesh_stats(stl_triangles(box_stl()))
    assert got[0] == pytest.approx(want[0]) and got[1] == pytest.approx(want[1]) and got[2] == want[2]
    assert b'displaycolor="#28963CFF"' in zipfile.ZipFile(io.BytesIO(to_3mf(stl, (40, 150, 60)))).read("3D/3dmodel.model")


def test_find_and_colour_in_one_go(monkeypatch):
    from ponder.colour import colour_of
    monkeypatch.setattr(MO, "_post", fake_printables([], box_stl()))
    monkeypatch.setattr(MO, "_get", lambda url, *a, **k: box_stl())
    a = Assistant(Config(), llm=FindLLM(), search=FakeSearch(), fetcher=FakeFetcher(), pymesh=pm())
    res = a.ask("Find a design of a toyota hilux online for 3d model, then edit it so it is green and then show me",
                mode="cad", effort="low")
    stls = [f for f in res.files if f.path.endswith(".stl")]
    assert stls and all(colour_of(f.data) == (40, 150, 60) for f in stls)
    assert any(f.path.endswith("body.3mf") for f in res.files) and "coloured it green" in res.answer


def test_make_it_green_recolours_without_a_script():
    from ponder.colour import colour_of
    from ponder.files import model_input
    llm = FindLLM()
    a = Assistant(Config(), llm=llm, search=FakeSearch(), fetcher=FakeFetcher(), pymesh=pm())
    res = a.ask("make it green", mode="cad", effort="medium", files=[model_input("F1", "body.stl", box_stl())])
    assert llm.py_writes == 0
    assert [f.path for f in res.files] == ["body_green.stl", "body_green.3mf", "body_iso.png", "body_front.png"]
    assert colour_of(res.files[0].data) == (40, 150, 60) and "coloured it green" in res.answer


def blocked_printables(seen_headers):
    def post(url, payload, timeout=0, headers=None):
        q, v = payload["query"], payload["variables"]
        if q.startswith("query SearchModels"):
            return json.dumps({"data": {"result": {"items": [{"id": "1"}, {"id": "2"}]}}}).encode()
        if q.startswith("query ModelFiles"):
            return json.dumps({"data": {"model": {"id": v["id"], "name": f"Dice {v['id']}", "slug": "d20",
                               "user": {"publicUsername": "maker"}, "license": {"name": "Creative Commons",
                               "abbreviation": "CC BY"}, "image": {"filePath": f"media/prints/{v['id']}/t.png"},
                               "stls": [{"id": "7", "name": "d20.stl", "fileSize": 100}]}}}).encode()
        if q.startswith("mutation"):
            seen_headers.append(headers)
            return json.dumps({"data": {"getDownloadLink": {"ok": False, "errors": [
                {"field": "__all__", "messages": ["turnstile_verification_failed"]}], "output": None}}}).encode()
        raise AssertionError(q)
    return post


def test_blocked_downloads_list_the_models_to_fetch_by_hand(monkeypatch):
    from test_references import png
    heads = []
    monkeypatch.setattr(MO, "_post", blocked_printables(heads))
    monkeypatch.setattr(MO, "_get", lambda url, *a, **k: png() if "media.printables.com" in url else b"<html></html>")
    monkeypatch.delenv("SHEP_PRINTABLES_TOKEN", raising=False)
    a = Assistant(Config(), llm=FindLLM(), search=FakeSearch(), fetcher=FakeFetcher(), pymesh=pm())
    res = a.ask("find a 3d model online for a 20 sided dice", mode="cad", effort="medium")
    assert len(heads) == 1 and heads[0] is None             # asked once, then stopped trying
    assert "[Dice 1](https://www.printables.com/model/1-d20)** by maker" in res.answer
    assert "Licence: Creative Commons (CC BY)" in res.answer and "attach the STL" in res.answer
    assert [f.path for f in res.files] == ["1_dice_1.png", "2_dice_2.png"]


def test_printables_token_is_sent_only_for_downloads():
    heads = []
    p = MO.Printables(blocked_printables(heads), token="abc")
    p.search("dice", 1)
    assert heads == [{"Authorization": "Bearer abc"}] and p.manual and "turnstile" in p.blocked
