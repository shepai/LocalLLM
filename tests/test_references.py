"""Reference pictures in 3D design mode: attached, rendered from STLs, or found by image search."""
import json
import struct
import zlib

from ponder import Config
from ponder.files import load_bytes
from ponder.llm import ChatResponse
from ponder.references import ImageHit, image_kind, image_size, search_references
from ponder.service import Assistant

from test_mesh import BOX, PyLLM, box_stl, pm
from test_pipeline import FakeFetcher, FakeSearch


def png(w=200, h=150) -> bytes:
    raw = b"".join(b"\x00" + b"\x80" * (w * 3) for _ in range(h))

    def chunk(k, b):
        return struct.pack(">I", len(b)) + k + b + struct.pack(">I", zlib.crc32(k + b))
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + \
        chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


def test_image_helpers():
    p = png(320, 240)
    assert image_kind(p) == "png" and image_size(p) == (320, 240)
    jpeg = (b"\xff\xd8\xff\xe0" + struct.pack(">H", 16) + b"JFIF\x00" + b"\x00" * 9
            + b"\xff\xc0" + struct.pack(">HBHH", 17, 8, 480, 640) + b"\x00" * 20)
    assert image_kind(jpeg) == "jpeg" and image_size(jpeg) == (640, 480)
    assert image_kind(b"GIF89a....") is None


def test_pictures_are_kept_as_attachments():
    files = load_bytes([("lamp.png", png()), ("fake.png", b"\x89PNG\r\n\x1a\n" + b"\x00" * 100)])
    assert [f.path for f in files] == ["lamp.png"]
    assert files[0].data and files[0].text == "lamp.png: picture, 200 x 150 px"


class Images:
    def __init__(self):
        self.queries = []

    def images(self, query, n=4):
        self.queries.append(query)
        return [ImageHit("Desk lamp product photo", "https://example.com/a.jpg", "https://example.com/a_t.jpg",
                         "https://example.com/lamp"), ImageHit("broken", "https://example.com/b.jpg")]


def test_search_references_downloads_thumbnails_first():
    got = []

    def dl(url):
        got.append(url)
        return png() if url.endswith("a_t.jpg") else None
    refs = search_references(Images(), "desk lamp", 2, downloader=dl)
    assert len(refs) == 1 and refs[0].kind == "web" and refs[0].source == "https://example.com/lamp"
    assert got[0] == "https://example.com/a_t.jpg"


class RefLLM(PyLLM):
    """Asks for pictures, breaks them down, then compares the build with them."""

    def __init__(self, same_after=2, **kw):
        super().__init__(**kw)
        self.breakdowns = []
        self.compares = []
        self.same_after = same_after
        self.briefs = []

    def chat(self, model, messages, **kw):
        system, user = messages[0]["content"], messages[-1]["content"]
        if "decide whether to look up reference pictures" in system:
            return ChatResponse(json.dumps({"search": True, "query": "anglepoise desk lamp product photo", "size": "45 cm tall"}))
        if "Break the object down" in system:
            self.breakdowns.append(len(messages[1].get("images", [])))
            return ChatResponse(json.dumps({"object": "desk lamp", "overall": "weighted base, two arms, conical shade",
                "proportions": "1 : 0.6 : 2", "symmetry": "mirror left/right",
                "parts": [{"name": "base", "shape": "cylinder", "size": "full width, 1/10 height", "position": "bottom"},
                          {"name": "shade", "shape": "cone", "size": "1/3 width", "position": "top front",
                           "attaches_to": "upper arm"}],
                "details": ["switch on the base"], "unclear": ["the back"]}))
        if "compare a 3D model with reference pictures" in system:
            self.compares.append(len(messages[1].get("images", [])))
            ok = len(self.compares) >= self.same_after
            return ChatResponse(json.dumps({"same_object": ok, "major_differences": [] if ok else
                                            ["The shade is missing: add a cone at the top front", "No arms"]}))
        if "Build the user's 3D-printable part in Python" in system:
            self.briefs.append(user)
        if "check a 3D-printable part" in system:
            self.checks += 1
            assert "What the reference pictures show" in user and "shade: cone" in user
            return ChatResponse(json.dumps({"matches": True, "problems": [], "summary": "ok"}))
        if "fixes the problems found when the renders were checked" in system and "```python" in user:
            assert "Compared with the reference: The shade is missing" in user
            return ChatResponse("```python\n" + BOX.format(w=41) + "```")
        return super().chat(model, messages, **kw)


def test_web_references_shape_the_design_and_the_check(monkeypatch):
    import ponder.references as R
    monkeypatch.setattr(R, "download_image", lambda url, **kw: png())
    llm, images = RefLLM(), Images()
    a = Assistant(Config(), llm=llm, search=FakeSearch(), fetcher=FakeFetcher(), pymesh=pm(), images=images)
    events = []
    res = a.ask("Use python to make a desk lamp", mode="cad", effort="high",
                on_event=lambda s, m, d: events.append((s, m)))
    assert images.queries == ["anglepoise desk lamp product photo"]
    assert llm.breakdowns and llm.breakdowns[0] >= 1
    assert "Reference breakdown" in llm.briefs[0] and "- shade: cone, 1/3 width, at top front, attached to upper arm" in llm.briefs[0]
    assert "Real size: 45 cm tall" in llm.briefs[0]
    assert llm.compares and llm.compares[0] == 2 + 2            # two references + iso and front renders
    assert "Reference pictures I worked from: [Desk lamp product photo](https://example.com/lamp)" in res.answer
    assert not any(f.path.endswith((".jpg", ".png")) and "ref" in f.path for f in res.files)   # not saved
    log = [m for _, m in events]
    assert any("breaking the object down from 2 picture" in m for m in log)
    assert any("differs from the reference" in m for m in log)


def test_attached_pictures_skip_the_search():
    llm, images = RefLLM(same_after=1), Images()
    a = Assistant(Config(), llm=llm, search=FakeSearch(), fetcher=FakeFetcher(), pymesh=pm(), images=images)
    res = a.ask("Use python to model this lamp", mode="cad", effort="medium",
                files=load_bytes([("lamp.png", png()), ("side.png", png(100, 300))]))
    assert images.queries == [] and llm.breakdowns == [2] and "Reference pictures I worked from" not in res.answer


def test_attached_stl_is_rendered_as_a_reference():
    llm, images = RefLLM(same_after=1), Images()
    a = Assistant(Config(), llm=llm, search=FakeSearch(), fetcher=FakeFetcher(), pymesh=pm(), images=images)
    a.ask("make this arm taller", mode="cad", effort="medium", files=load_bytes([("arm.stl", box_stl())]))
    assert images.queries == [] and llm.breakdowns == [3]       # iso, front, right renders of the STL


def test_low_effort_doesnt_search():
    llm, images = RefLLM(), Images()
    a = Assistant(Config(), llm=llm, search=FakeSearch(), fetcher=FakeFetcher(), pymesh=pm(), images=images)
    a.ask("Use python to make a desk lamp", mode="cad", effort="low")
    assert images.queries == [] and llm.breakdowns == []


class SeeingLLM(PyLLM):
    def __init__(self, **kw):
        super().__init__(mode="direct", **kw)
        self.seen = []

    def chat(self, model, messages, **kw):
        system, last = messages[0]["content"], messages[-1]
        if "Describe the attached picture" in system:
            self.seen.append(("describe", model, len(last.get("images", []))))
            return ChatResponse("A photo of a red bicycle leaning on a brick wall. A sign reads 'NO PARKING'.")
        if "Think the problem through" in system:
            self.seen.append(("direct", model, len(last.get("images", []))))
            assert "red bicycle" in last["content"]           # the description travels with the file
            return ChatResponse("It's a red bicycle against a brick wall, under a NO PARKING sign.")
        return super().chat(model, messages, **kw)


def test_chat_looks_at_attached_pictures():
    llm = SeeingLLM()
    a = Assistant(Config(), llm=llm, search=FakeSearch(), fetcher=FakeFetcher())
    events = []
    res = a.ask("What's in this photo?", mode="chat", files=load_bytes([("IMG_2041.jpg", png())]),
                on_event=lambda s, m, d: events.append((s, m)))
    assert ("describe", "qwen4:35b-a3b", 1) in llm.seen and ("direct", "qwen4:35b-a3b", 1) in llm.seen
    assert "red bicycle" in res.answer
    assert any("answering with qwen4:35b-a3b" in m for _, m in events)


def test_writer_that_reviews_the_drafts_is_asked_again():
    from test_pipeline import FakeLLM

    class Meta(FakeLLM):
        def __init__(self):
            super().__init__(solve_on_round=1)
            self.writes = 0

        def chat(self, model, messages, **kw):
            if "writing the final answer" in messages[0]["content"]:
                self.writes += 1
                if self.writes == 1:
                    return ChatResponse("After a thorough review, I determine that the provided review is accurate.")
                assert "Don't mention drafts" in messages[-1]["content"]
                return ChatResponse("Widgets are small gadgets [N1].")
            return super().chat(model, messages, **kw)
    llm = Meta()
    res = Assistant(Config(max_rounds=1), llm=llm, search=FakeSearch(), fetcher=FakeFetcher()).ask("What are widgets?")
    assert llm.writes == 2 and res.answer.startswith("Widgets are small gadgets")


def test_empty_vision_reply_is_retried_and_picture_questions_skip_the_web():
    class Thinker(SeeingLLM):
        def __init__(self):
            super().__init__()
            self.routes = 0
            self.empty_once = True

        def chat(self, model, messages, **kw):
            system = messages[0]["content"]
            if "decide how" in system:
                self.routes += 1
            if "Describe the attached picture" in system and self.empty_once:
                self.empty_once = False
                assert kw.get("max_tokens") == 1200
                return ChatResponse("", thinking="Hmm, let me look closely at every pixel..." * 50)
            return super().chat(model, messages, **kw)

    class WithOptions(Thinker):
        supports_options = True

    llm = WithOptions()
    search = FakeSearch()
    a = Assistant(Config.from_effort("high"), llm=llm, search=search, fetcher=FakeFetcher())
    events = []
    res = a.ask("What's in this image?", mode="chat", files=load_bytes([("17983192064213.jpg", png())]),
                on_event=lambda s, m, d: events.append((s, m)))
    log = [m for _, m in events]
    assert any("gave an empty reply: asking again" in m for m in log)
    assert any("17983192064213.jpg: A photo of a red bicycle" in m for m in log)
    assert llm.routes == 0 and search.queries == [] if hasattr(search, "queries") else llm.routes == 0
    assert "red bicycle" in res.answer and res.mode == "direct"


def test_search_queries_never_include_attachment_names():
    from test_pipeline import FakeLLM

    class Planner(FakeLLM):
        def chat(self, model, messages, **kw):
            if "search queries" in messages[0]["content"].lower() and "Question:" in messages[-1]["content"]:
                return ChatResponse(json.dumps({"subquestions": [{"question": "q", "queries": [
                    "content of image F1 IMG_2041.jpg", "IMG_2041.jpg", "widget colours"]}]}))
            return super().chat(model, messages, **kw)
    from ponder.agent import Researcher
    from ponder.scratchpad import Trace
    r = Researcher(Config(), llm=Planner(), search=FakeSearch(), fetcher=FakeFetcher())
    r.trace, r.files = Trace(None), load_bytes([("IMG_2041.jpg", png())])
    from ponder.scratchpad import Scratchpad
    r.pad = Scratchpad()
    queries = [q for _, q in r.plan("What colour are widgets?")]
    assert "content of image" in queries and "widget colours" in queries and not any("IMG_2041" in q for q in queries)
