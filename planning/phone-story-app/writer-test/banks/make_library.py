"""Prepares the story texts the phone carries, from config/source_banks. Run on a computer:

    python make_library.py

Copies each classic's passages out of its source word for word, using the marks in classics/cuts_*.json, and
refuses a mark it cannot find exactly once. The plays are read, cut into lines and searched for good passages by
Old Time Radio's own Python, so the phone needs no copy of those rules. Also writes the spark deck.
"""
import json
import re
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
BANKS = REPO / "config" / "source_banks"
flat = lambda text: re.sub(r"\s+", " ", text).strip()
read = lambda path: json.loads(path.read_text(encoding="utf-8"))
RANGE = (1500, 4800)   # characters in one passage; more does not fit the phone's writer


def save(path, value):
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"{path.relative_to(HERE.parent)}: {path.stat().st_size // 1024} KB")


def plain(text):
    """Bare words, so quotation marks, dashes and capitals do not matter."""
    return re.findall(r"[^\W_]+", re.sub(r"['\u2018\u2019]", "", text).lower())


def radio(story):
    """A classic's radio script, classics/radio/<id>.txt: scenes split by ---, each line NAME: words or [SOUND: what].
    Every spoken word has to be the author's, in the author's order; the script may only leave words out."""
    names, scenes = {p["name"] for p in story["cast"]}, []
    parts = (HERE / "classics" / "radio" / f"{story['id']}.txt").read_text(encoding="utf-8").split("\n---\n")
    assert len(parts) == len(story["scenes"]), (story["id"], f"{len(parts)} scenes, not {len(story['scenes'])}")
    for n, (part, scene) in enumerate(zip(parts, story["scenes"]), 1):
        rows, page, at = [], plain(scene["text"]), 0
        for line in filter(None, map(str.strip, part.splitlines())):
            if sound := re.fullmatch(r"\[SOUND: (.+)\]", line):
                rows.append({"speaker": "", "text": sound[1]})
                continue
            who, _, words = line.partition(": ")
            assert who in names and plain(words), (story["id"], n, "who is this", line)
            for word in plain(words):
                assert word in page[at:], (story["id"], n, f"'{word}' is not next in the text", line)
                at = page.index(word, at) + 1
            assert len(words.split()) <= 60, (story["id"], n, "over 60 words", line)
            if rows and rows[-1]["speaker"] == who and rows[-1]["text"][-1] in ",;:":
                rows[-1]["text"] += " " + words   # one sentence, one breath
            else:
                rows.append({"speaker": who, "text": words})
        said = sum(len(r["text"].split()) for r in rows if r["speaker"])
        assert 90 <= said <= 260, (story["id"], n, f"{said} words")
        assert at > len(page) * 0.8, (story["id"], n, "stops before the passage does")
        scenes.append(rows)
    return scenes


def classics():
    out = []
    for story in (s for f in sorted(HERE.glob("classics/cuts_*.json")) for s in read(f)):
        if story.get("hold"):
            print(f"left out {story['id']}: {story['hold']}")
            continue
        name = story.pop("text")
        file = next(f for f in (HERE / "classics" / name, BANKS / "public_domain_story" / name) if f.exists())
        text, at = flat(file.read_text(encoding="utf-8")), 0
        names = {p["name"] for p in story["cast"]}
        assert len(names) == len(story["cast"]) <= 6, story["id"]
        for n, scene in enumerate(story["scenes"], 1):
            start, end = flat(scene.pop("from")), flat(scene.pop("to"))
            assert text.count(start) == 1 and text.count(end) == 1, (story["id"], n, "mark not found exactly once")
            first, last = text.index(start), text.index(end) + len(end)
            assert at <= first < last, (story["id"], n, "out of order")
            assert RANGE[0] <= last - first <= RANGE[1], (story["id"], n, last - first)
            assert scene["speakers"] and set(scene["speakers"]) <= names, (story["id"], n, "speakers")
            # Gutenberg marks italics with underscores, and pictures in square brackets.
            scene["text"], at = flat(re.sub(r"\[[^\]]*\]", " ", text[first:last]).replace("_", "")), last
        assert 2 <= len(story["scenes"]) <= 4, story["id"]
        for scene, rows in zip(story["scenes"], radio(story)):
            scene["rows"] = rows
            del scene["speakers"]
        out.append(story)
    assert len({s["id"] for s in out}) == len(out)
    save(HERE / "classics" / "stories.json", out)


def plays():
    pack = types.ModuleType("nodes")   # without running the ComfyUI pack's own start-up
    pack.__path__ = [str(REPO / "nodes")]
    sys.modules["nodes"] = pack
    from nodes import _otr_passage_selector as selector
    notes = read(HERE / "shakespeare" / "notes.json")
    people, out = notes.pop("people"), []
    for scene in read(BANKS / "shakespeare" / "curated_scenes.sample.json")["scenes"]:
        text = (BANKS / "shakespeare" / scene["text_path"]).read_text(encoding="utf-8")
        speeches, note = selector.parse_speeches(text), notes.pop(scene["source_ref"])
        cast = list(dict.fromkeys(s.speaker for s in speeches if not s.is_collective))
        assert set(note["stars"]) <= set(cast) <= set(people), set(cast) - set(people)
        # Whole speeches in a row, about two minutes of them, with both leads in it, ending where someone finishes a sentence.
        runs = [r for r in selector.eligible_windows(speeches, target_words=300, cast_ceiling=6, max_beats=10**6)
                if set(note["stars"]) <= {s.speaker for s in speeches[r[0]:r[1] + 1]} and speeches[r[1]].text.rstrip("\"'\u2019\u201d")[-1] in ".!?"]
        assert runs, scene["source_ref"]
        out.append({"id": scene["source_ref"].split(":")[1], "title": scene["play_title"], "where": f"Act {scene['act']}, Scene {scene['scene']}", **note,
                    "cast": [{"name": n, "gender": people[n][0], "card": "", "look": people[n][1]} for n in cast],
                    "speeches": [{"who": s.speaker, "lines": selector.chunk_speech(s.text, cap=45)} for s in speeches], "runs": runs})
        print(f"  {out[-1]['id']}: {len(speeches)} speeches, {len(runs)} passages")
    assert not notes, f"notes for scenes that do not exist: {list(notes)}"
    save(HERE / "shakespeare" / "plays.json", out)


def news():
    """The feeds each news bank reads, with OTR's own story shapes. `keep` marks United States government writing, which may be
    saved in the app for when there is no internet; mac/tryout.swift fetches it: tryout ../banks bake science"""
    packs = REPO / "nodes" / "story_packs"
    shapes = [c["shape"] for c in read(packs / "scifi_news_pro" / "frame_deck.json")["cards"]]
    save(HERE / "science" / "feeds.json", {"shapes": shapes, "feeds": [
        {"name": "NASA", "url": "https://www.nasa.gov/feed/", "keep": True, "skip": ["APOD", "Coverage", "to Cover"]},
        {"name": "MIT News", "url": "https://news.mit.edu/topic/mitrobotics-rss.xml"},
        {"name": "MIT News", "url": "https://news.mit.edu/topic/mitquantum-computing-rss.xml"},
        {"name": "MIT News", "url": "https://news.mit.edu/rss/topic/neuroscience-neurology-and-cognitive-sciences"},
        {"name": "UCLA", "url": "https://newsroom.ucla.edu/cats/health_+_behavior.xml"}]})
    seeds = read(packs / "media_archive" / "drama_seeds.json")["seeds"]
    save(HERE / "film_radio" / "feeds.json", {"shapes": [f"a mystery in the spirit of the title {s}" for s in seeds], "feeds": [
        {"name": "the Library of Congress", "url": "https://blogs.loc.gov/now-see-hear/feed/", "keep": True, "skip": ["Movies at the", "Film Loans"]},
        {"name": "the National Archives", "url": "https://unwritten-record.blogs.archives.gov/feed/", "keep": True, "skip": ["Link Roundup"]},
        {"name": "the National Film Preservation Foundation", "url": "https://www.filmpreservation.org/blog.atom"},
        {"name": "the Library of Congress", "url": "https://blogs.loc.gov/folklife/feed/", "keep": True}]})


if __name__ == "__main__":
    deck = read(REPO / "nodes" / "story_packs" / "original" / "spark_deck.json")["axes"]
    # A card reads as one sentence, so only the verbs that can be done to an object are dealt.
    verbs = [v for v in deck["tension_verb"] if v in ("conceals", "inherits", "returns", "misdelivers", "barters", "unearths")]
    save(HERE / "surprise" / "deck.json", {"who": deck["occupation"], "does": verbs, "what": [o.replace("theatre", "theater") for o in deck["object"]], "where": deck["place"]})
    news()
    plays()
    classics()
