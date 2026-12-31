"""The Qwen4 writer run by SmallTide: schema on a stream, the adapter, the server's
life, the installer and the wiring.

CPU only and offline. A scripted HTTP server on loopback stands in for SmallTide, and
one test runs a real child process to prove it is started, recognized and ended.
"""
from __future__ import annotations

import hashlib
import json
import random
import socket
import subprocess
import sys
import textwrap
import threading
import time
import types
import zipfile
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import List, Literal, Optional, Union

import pytest
from pydantic import BaseModel, ConfigDict, Field

torch = pytest.importorskip("torch")
pytest.importorskip("lmformatenforcer")

from nodes import _otr_model_catalog as catalog  # noqa: E402
from nodes import _otr_model_loader as loader  # noqa: E402
from nodes import _otr_smalltide_backend as st  # noqa: E402
from nodes import _otr_smalltide_install as install  # noqa: E402
from nodes import _otr_visual_assets as va  # noqa: E402
from nodes._otr_smalltide_grammar import (  # noqa: E402
    KEY_TRIES, MAX_NUMBER_CHARS, MAX_TRIES_PER_SPOT, WHOLE_VALUE_TRIES, SchemaStream)


# --------------------------------------------------------------------------- #
# a small tokenizer: one token per byte, plus the model's control tokens
# --------------------------------------------------------------------------- #

@pytest.fixture(scope="module")
def tok():
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    raw = Tokenizer(models.BPE(vocab={c: i for i, c in enumerate(alphabet)}, merges=[]))
    raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    raw.decoder = decoders.ByteLevel()
    fast = PreTrainedTokenizerFast(tokenizer_object=raw)
    fast.add_special_tokens({"additional_special_tokens": [
        "<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>"]})
    fast.eos_token = "<|im_end|>"
    fast.chat_template = (
        "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n"
        "{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n"
        "{% if enable_thinking is defined and not enable_thinking %}<think></think>"
        "{% else %}<think>{% endif %}{% endif %}")
    return fast


class Beat(BaseModel):
    model_config = ConfigDict(extra="forbid")
    beat_id: str = Field(pattern=r"^d\d{3}$")
    mood: Literal["heroic", "heretic", "calm"]
    lines: int


class Doc(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title: str = Field(min_length=3, max_length=40)
    beats: List[Beat] = Field(min_length=1, max_length=2)
    note: Optional[str] = None


LEGAL = {"title": "The \"Last\" Signal", "beats": [
    {"beat_id": "d001", "mood": "heroic", "lines": 12},
    {"beat_id": "d002", "mood": "calm", "lines": -3}], "note": "caf\u00e9, 7\u00b0"}


def _constraint(tok, model):
    from nodes._otr_constrained_generate import get_cached_transformers_schema_constraint
    _parser, prefix_fn = get_cached_transformers_schema_constraint(
        {"model": object(), "tokenizer": tok}, model, eos_token_ids=[tok.eos_token_id])
    return prefix_fn


def _run(stream, pieces):
    """Feed pieces until the first break; what was refused is dropped."""
    for piece in pieces:
        if stream.feed(piece)[1]:
            return True
        if stream.complete:
            return False
    return stream.end()[1]


# --------------------------------------------------------------------------- #
# the schema, enforced on streamed text
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("size", [1, 2, 3, 7, 50, 1000])
@pytest.mark.parametrize("indent", [None, 2])
def test_a_legal_document_passes_unchanged_however_it_is_cut(tok, size, indent):
    stream = SchemaStream(_constraint(tok, Doc))
    text = json.dumps(LEGAL, indent=indent)
    stream.fill()
    rest = text[len(stream.committed):] if text.startswith(stream.committed) else None
    if rest is None:            # fill() wrote the one spelling left open; compare values
        rest = json.dumps(LEGAL)[len(stream.committed):]
    broke = _run(stream, [rest[i:i + size] for i in range(0, len(rest), size)])
    assert not broke and stream.complete and stream.check() is None
    assert json.loads(stream.committed) == LEGAL


def test_an_illegal_value_is_rolled_back_to_where_it_started(tok):
    stream = SchemaStream(_constraint(tok, Doc))
    stream.fill()
    lead = '"title": "Signal", "beats": [{"beat_id": "d001", "mood": "'
    whole = "{" + lead
    broke = _run(stream, [whole[len(stream.committed):] + 'her"', ', "lines": 1'])
    assert broke, "'her' starts two moods and is neither"
    assert stream.committed.rstrip().endswith(('"mood":', '"mood": "', '"mood":"'))
    assert "her" not in stream.committed


def test_the_text_never_depends_on_where_the_pieces_fall(tok):
    """The same characters, cut two ways, must commit the same text and break at the
    same place; a rollback that followed the stream's cuts would not."""
    text = json.dumps({"title": "Signal", "beats": [
        {"beat_id": "d001", "mood": "heavy", "lines": 1}]})
    seen = set()
    for size in (1, 4, 9, 400):
        stream = SchemaStream(_constraint(tok, Doc))
        broke = _run(stream, [text[i:i + size] for i in range(0, len(text), size)])
        seen.add((broke, stream.committed))
    assert len(seen) == 1 and next(iter(seen))[0] is True


def test_the_callers_sampling_is_first_and_then_it_widens(tok):
    stream = SchemaStream(_constraint(tok, Doc))
    assert stream.sampling(0.7, 0.95, 20) == (0.7, 0.95, 20)
    assert stream.sampling(0.0, 1.0, 0)[0] == 0.0
    asked = []
    while stream.ask_again():
        asked.append(stream.sampling(0.7, 0.95, 20))
    assert asked[0] == (0.7, 0.95, 20)
    assert asked[-1][0] > 0.7 and asked[-1][1:] == (1.0, 0), "the whole vocabulary"
    assert asked == sorted(asked, key=lambda s: (s[1] == 1.0, s[0])), "never narrower"
    greedy = SchemaStream(_constraint(tok, Doc))
    greedy.ask_again()
    assert greedy.sampling(0.0, 1.0, 0)[0] >= 0.3, "greedy would repeat the refusal"


def test_retries_at_one_place_are_bounded(tok):
    stream = SchemaStream(_constraint(tok, Doc))
    assert sum(1 for _ in range(1000) if stream.ask_again()) <= MAX_TRIES_PER_SPOT


def test_after_enough_whole_tries_the_legal_part_is_kept(tok):
    """A model that keeps writing an almost-right value must converge, as it would
    under a token mask."""
    stream = SchemaStream(_constraint(tok, Doc))
    lead = '{"title": "Signal", "beats": [{"beat_id": "d001", "mood": "'
    for _ in range(MAX_TRIES_PER_SPOT):
        text = lead if not stream.committed else ""
        if "mood" in stream.committed:
            text = '"her0' if stream.committed.rstrip().endswith(":") else "her0"
        if not _run(stream, [text]):
            break
        stream.ask_again()
        stream.fill()
        if '"her' in stream.committed:
            break
    assert '"her' in stream.committed
    assert WHOLE_VALUE_TRIES <= stream.tries_total <= MAX_TRIES_PER_SPOT


def test_white_space_is_not_progress(tok):
    """Live, 2026-12-30: "{", a line break, a key the schema does not have. Each space
    was kept and counted as progress, so the tries began again up to 64 times."""
    stream = SchemaStream(_constraint(tok, Doc))
    stream.feed("{")
    for tried in range(1, KEY_TRIES + 1):
        assert stream.feed('\n  "play_name": 1')[1]
        assert stream.committed == "{"
        stream.ask_again()
        assert stream.tries_here == tried


class Loose(BaseModel):
    text: str
    n: float


def test_a_key_the_model_keeps_getting_wrong_is_written_for_it(tok):
    """A prompt that does not name the keys: the model never writes them, and a mask
    would have made it. The values stay the model's own."""
    stream = SchemaStream(_constraint(tok, Loose))
    stream.feed("{")
    for _ in range(KEY_TRIES):
        assert stream.committed in ("{", '{"'), "no key yet"
        assert stream.feed(' "wrong_name": 1')[1]
        stream.ask_again()
        stream.fill()
    assert stream.committed == '{"text":"', "the key, and all that must follow it"
    assert not stream.feed('The Bell"')[1]
    # One key is left, so the schema leaves no choice: nothing to ask three times.
    stream.fill()
    assert stream.committed == '{"text":"The Bell","n":'
    assert not stream.feed("1.5}")[1]
    assert stream.complete and stream.check() is None


class Knock(BaseModel):
    model_config = ConfigDict(extra="forbid")
    loud: None


class Speech(BaseModel):
    model_config = ConfigDict(extra="forbid")
    words: str


class Whisper(BaseModel):
    model_config = ConfigDict(extra="forbid")
    words: str
    to: str


class Either(BaseModel):
    choice: Union[Knock, Speech]


class Spoken(BaseModel):
    choice: Union[Whisper, Speech]


@pytest.mark.parametrize("model, written", [
    (Either, '{"choice":{"'),                # no key fits both: the model must choose
    (Spoken, '{"choice":{"words":"'),        # both have it: writing it chooses nothing
])
def test_a_key_is_never_written_that_would_choose_between_two_objects(tok, model, written):
    stream = SchemaStream(_constraint(tok, model))
    stream.fill()
    stream.feed('{"choice":{"'[len(stream.committed):])
    for _ in range(KEY_TRIES):
        assert stream.feed('wrong_name": 1')[1]
        stream.ask_again()
        stream.fill()
    assert stream.committed == written


def test_a_raw_line_break_in_a_string_is_spelled_the_way_json_allows(tok):
    stream = SchemaStream(_constraint(tok, Loose))
    broke = _run(stream, ['{"text": "one\ntwo\tthree", "n": 1.5}'])
    assert not broke and stream.check() is None
    assert json.loads(stream.committed)["text"] == "one\ntwo\tthree"


def test_a_number_that_never_ends_keeps_its_first_digits(tok):
    stream = SchemaStream(_constraint(tok, Loose))
    assert _run(stream, ['{"text": "a", "n": 0.' + "3" * 200])
    number = stream.committed.rsplit(":", 1)[1].strip()
    assert number.startswith("0.333") and len(number) <= MAX_NUMBER_CHARS


# --------------------------------------------------------------------------- #
# a scripted SmallTide on loopback
# --------------------------------------------------------------------------- #

class FakeSmallTide:
    """``replies`` answers each request in turn: a list of text pieces and a finish
    reason, ``None`` for hanging up early, or an int HTTP status."""

    def __init__(self, replies):
        self.replies, self.bodies, self.hung_up = list(replies), [], threading.Event()
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                owner.bodies.append(body)
                reply = owner.replies[min(len(owner.bodies), len(owner.replies)) - 1]
                reply = reply(body) if callable(reply) else reply
                if isinstance(reply, int):
                    self.send_response(reply)
                    self.end_headers()
                    self.wfile.write(b'{"error": {"code": "context_length_exceeded"}}')
                    return
                pieces, reason = reply
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                try:
                    for piece in pieces:
                        self._event({"index": 0, "text": piece, "finish_reason": None})
                    if reason is None:
                        return
                    if reason == "hang":
                        while True:
                            self._event({"index": 0, "text": "", "finish_reason": None})
                            time.sleep(0.02)
                    self._event({"index": 0, "text": "", "finish_reason": reason},
                                usage={"completion_tokens": len(pieces)})
                    self.wfile.write(b"data: [DONE]\n\n")
                except OSError:
                    owner.hung_up.set()

            def _event(self, choice, **extra):
                self.wfile.write(b"data: " + json.dumps(
                    {"choices": [choice], **extra}).encode() + b"\n\n")
                self.wfile.flush()

        self.http = HTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.http.server_address[1]
        self.starts, self.stops, self._alive = 0, [], False
        threading.Thread(target=self.http.serve_forever, daemon=True).start()

    # what the adapter asks of a _Server
    _stopped = False

    def start(self):
        self.starts += 1
        self._alive = True

    NAME, TAG = "SmallTide", "OTR.smalltide"

    def running(self):
        return self._alive

    def stop(self, why):
        self._alive = False
        self.stops.append(why)

    def _log_tail(self):
        return "fake log"


@pytest.fixture
def smalltide(tok, monkeypatch):
    """``smalltide(replies)`` -> (adapter, fake server), wired together."""
    made = []

    def build(*replies):
        fake = FakeSmallTide(replies)
        monkeypatch.setattr(st, "_Server", lambda device="": fake)
        adapter = st.SmallTideAdapter(tok, "cuda")
        made.append((adapter, fake))
        return adapter, fake

    yield build
    for adapter, fake in made:
        adapter.retire("test over")
        fake.http.shutdown()
        fake.http.server_close()


def _ids(tok, text):
    return torch.tensor([tok(text, add_special_tokens=False)["input_ids"]])


def test_a_plain_answer_comes_back_as_prompt_plus_ids_with_the_real_end(tok, smalltide):
    adapter, fake = smalltide((["Hel", "lo ", "caf\u00e9"], "stop"))
    prompt = _ids(tok, "<|im_start|>user\nhi<|im_end|>\n<think></think>")
    out = adapter.generate(prompt, temperature=0.7, top_p=0.95, top_k=20,
                           max_new_tokens=50)
    assert out[0, : prompt.shape[1]].tolist() == prompt[0].tolist()
    new = out[0, prompt.shape[1]:].tolist()
    assert new[-1] == st.STOP_TOKEN_IDS[0]
    assert tok.decode(new[:-1]) == "Hello caf\u00e9"
    body = fake.bodies[0]
    assert body["prompt"] == "<|im_start|>user\nhi<|im_end|>\n<think></think>"
    assert (body["temperature"], body["top_p"], body["top_k"]) == (0.7, 0.95, 20)
    assert body["max_tokens"] == 50 and body["repetition_penalty"] == 1.0
    assert isinstance(body["seed"], int) and len(fake.bodies) == 1


def test_a_finish_reason_nobody_knows_is_an_error_not_an_endless_loop(tok, smalltide):
    adapter, fake = smalltide(([], "engine_error"))
    with pytest.raises(st.SmallTideError, match="engine_error"):
        adapter.generate(_ids(tok, "p"), temperature=0.7, max_new_tokens=5)
    assert len(fake.bodies) == 1


def test_unset_and_greedy_sampling_are_sent_as_off_not_left_to_the_server(tok, smalltide):
    """The server's own defaults are top_p 0.95 and top_k 20."""
    adapter, fake = smalltide((["a"], "stop"))
    adapter.generate(_ids(tok, "p"), do_sample=False, temperature=0.9, max_new_tokens=5)
    body = fake.bodies[0]
    assert (body["temperature"], body["top_p"], body["top_k"]) == (0.0, 1.0, 0)


def test_a_full_budget_is_filled_exactly_and_adds_no_end_token(tok, smalltide):
    """The writer reads "ran out of room" from exactly this."""
    adapter, fake = smalltide((["abcdefgh"] * 9, "hang"))
    out = adapter.generate(_ids(tok, "p"), max_new_tokens=10)
    assert tok.decode(out[0, 1:]) == "abcdefghab"
    assert fake.hung_up.wait(5), "the request must be hung up, which cancels it"


def test_the_servers_own_limit_is_continued_not_reported_as_the_end(tok, smalltide):
    adapter, fake = smalltide((["one "], "length"), (["two"], "stop"))
    out = adapter.generate(_ids(tok, "p "), max_new_tokens=40)
    assert tok.decode(out[0, 2:-1]) == "one two"
    assert fake.bodies[1]["prompt"] == "p one "
    assert fake.bodies[1]["max_tokens"] == 40 - len("one ")
    assert fake.bodies[0]["seed"] != fake.bodies[1]["seed"]


@pytest.mark.parametrize("reply, message", [
    ((["half a sen"], None), "ended early"),
    (400, "context_length_exceeded"),
    (([], "length"), "without writing"),
])
def test_a_failed_request_is_an_error_never_a_short_script(tok, smalltide, reply, message):
    adapter, _ = smalltide(reply)
    with pytest.raises(st.SmallTideError, match=message):
        adapter.generate(_ids(tok, "p"), max_new_tokens=40)


def test_a_stopping_criterion_ends_it_with_no_end_token(tok, smalltide):
    adapter, fake = smalltide((["stop here, not there"], "hang"))
    seen = []

    def criterion(ids, scores):
        assert scores is None
        seen.append(tok.decode(ids[0, 1:]))
        return torch.tensor([seen[-1].endswith("here")])

    out = adapter.generate(_ids(tok, "p"), max_new_tokens=40, stopping_criteria=[criterion])
    assert tok.decode(out[0, 1:]) == "stop here" and seen[0] == "s"
    assert fake.hung_up.wait(5)


def test_the_streamer_sees_the_prompt_then_one_token_at_a_time_then_the_end(tok, smalltide):
    adapter, _ = smalltide((["hey"], "stop"))
    events = []
    streamer = types.SimpleNamespace(put=lambda t: events.append(t.tolist()),
                                     end=lambda: events.append("end"))
    out = adapter.generate(_ids(tok, "pp"), max_new_tokens=40, streamer=streamer)
    assert events[0] == out[0, :2].tolist() and events[-1] == "end"
    assert [e[0] for e in events[1:-1]] == out[0, 2:].tolist()


@pytest.mark.parametrize("kwargs, error", [
    ({"typical_p": 0.5}, TypeError), ({"num_beams": 2}, ValueError),
    ({"min_p": 0.05}, ValueError), ({"max_new_tokens": 0}, ValueError),
    ({"input_ids": torch.zeros((2, 3), dtype=torch.long)}, ValueError),
    ({"attention_mask": torch.tensor([[0, 1]])}, ValueError),
])
def test_what_it_cannot_do_is_refused_not_ignored(tok, smalltide, kwargs, error):
    adapter, fake = smalltide((["x"], "stop"))
    with pytest.raises(error):
        adapter.generate(**{"input_ids": _ids(tok, "pp"), "max_new_tokens": 5, **kwargs})
    assert not fake.bodies


def _entry(adapter, tok):
    return {"provider": st.PROVIDER, "model": adapter, "tokenizer": tok,
            "model_id": st.MODEL_ID, "context_cap": 4096,
            "native_context_capacity": 4096, "context_capacity_source": "test"}


def _asked_from(body):
    """What this request's prompt already holds of the document."""
    return body["prompt"].rsplit("<think></think>", 1)[1]


def test_the_real_structured_factory_enforces_the_schema_through_a_refusal(tok, smalltide):
    """The point of the module: make_constrained_generate_fn runs unchanged, a value
    outside the schema never reaches the caller, and the second request picks up
    exactly where the legal text ended."""
    from nodes._otr_constrained_generate import make_constrained_generate_fn
    good = json.dumps(LEGAL, separators=(",", ":"))

    def first(body):
        return ([_rest(good.replace("heroic", "gloomy"), _asked_from(body))], "stop")

    def second(body):
        return ([_rest(good, _asked_from(body))], "stop")

    def _rest(text, have):
        assert text.startswith(have), (have, text)
        return text[len(have):]

    adapter, fake = smalltide(first, second)
    generate_fn = make_constrained_generate_fn(_entry(adapter, tok), Doc)
    text = generate_fn([{"role": "user", "content": "write it"}], temperature=0.7,
                       max_new_tokens=600)
    assert Doc.model_validate_json(text).model_dump() == LEGAL
    assert len(fake.bodies) == 2
    asked = _asked_from(fake.bodies[1])
    assert good.startswith(asked) and asked.endswith('"mood":"')
    assert "<think></think>" in fake.bodies[0]["prompt"], "thinking is off"


def test_the_real_plain_factory_runs_unchanged(tok, smalltide):
    from nodes import OTR_LedgerScriptWriter as writer
    adapter, _ = smalltide((["hello end"], "stop"))
    generate_fn = writer._build_truncating_generate_fn(_entry(adapter, tok))
    assert generate_fn([{"role": "user", "content": "hi"}], temperature=0.0,
                       max_new_tokens=40).strip() == "hello end"


def test_a_control_token_in_a_schema_answer_is_refused(tok, smalltide):
    """The server streams it as ordinary text, and a string would accept it."""
    adapter, fake = smalltide((['text": "a<|im_start|>b'], "hang"),
                              lambda body: ([' fine", "n": 1.0}'], "stop"))
    out = adapter.generate(_ids(tok, "p"), max_new_tokens=200,
                           prefix_allowed_tokens_fn=_constraint(tok, Loose))
    text = tok.decode(out[0, 1:-1])
    assert json.loads(text)["text"] == "a fine"
    # The opening the schema leaves no choice about is written, not asked for.
    assert [b["prompt"] for b in fake.bodies] == ['p{"', 'p{"text": "a']


def test_a_document_that_cannot_be_finished_is_a_rerollable_failure(tok, smalltide):
    from nodes._otr_generation_budget import GenerationDegeneracyError

    class Mood(BaseModel):
        mood: Literal["heroic", "calm"]

    adapter, fake = smalltide((["###"], "stop"))
    with pytest.raises(GenerationDegeneracyError) as caught:
        adapter.generate(_ids(tok, "p"), max_new_tokens=200,
                         prefix_allowed_tokens_fn=_constraint(tok, Mood))
    assert caught.value.halt_reason == "schema_unsatisfied"
    assert len(fake.bodies) <= MAX_TRIES_PER_SPOT + 1


# --------------------------------------------------------------------------- #
# the server's life
# --------------------------------------------------------------------------- #

def test_cancel_stops_the_server_and_the_next_call_starts_it_again(
        tok, smalltide, monkeypatch):
    class Cancelled(BaseException):       # what ComfyUI's own exception derives from
        pass

    adapter, fake = smalltide((["a"], "hang"), (["b"], "stop"))
    checks = iter([None, None])

    def interrupt():
        if next(checks, "cancel") == "cancel":
            raise Cancelled()

    monkeypatch.setattr(st, "_interrupt_check", interrupt)
    with pytest.raises(Cancelled):
        adapter.generate(_ids(tok, "p"), max_new_tokens=40)
    assert fake.stops == ["the run was cancelled"]
    monkeypatch.setattr(st, "_interrupt_check", lambda: None)
    adapter.generate(_ids(tok, "p"), max_new_tokens=40)
    assert fake.starts == 2


def test_a_release_during_an_idle_stop_waits_until_the_server_is_gone(tok, smalltide):
    """Otherwise the picture model would start while the writer still holds the card."""
    adapter, fake = smalltide((["Hi"], "stop"))
    adapter.generate(_ids(tok, "abc"), max_new_tokens=5)
    ending, let_go, order = threading.Event(), threading.Event(), []
    real = fake.stop

    def slow_stop(why):
        ending.set()
        let_go.wait(10)
        real(why)
        order.append("gone")

    fake.stop = slow_stop
    idle = threading.Thread(target=adapter._stop_if_idle)
    idle.start()
    assert ending.wait(10)
    release = threading.Thread(target=lambda: (adapter.retire(), order.append("released")))
    release.start()
    release.join(0.3)
    assert release.is_alive()
    let_go.set()
    idle.join(10)
    release.join(10)
    assert order == ["gone", "released"]


def test_an_idle_server_is_stopped_and_a_busy_one_is_not(tok, smalltide, monkeypatch):
    monkeypatch.setattr(st, "IDLE_STOP_SECONDS", 0.15)
    adapter, fake = smalltide((["a"], "stop"))
    adapter.generate(_ids(tok, "p"), max_new_tokens=40)
    deadline = time.monotonic() + 5
    while not fake.stops and time.monotonic() < deadline:
        time.sleep(0.02)
    assert fake.stops and "no request" in fake.stops[0]
    adapter.generate(_ids(tok, "p"), max_new_tokens=40)
    assert fake.starts == 2, "idle is not released"
    with adapter._call:
        fake.stops.clear()
        adapter._stop_if_idle()
    assert not fake.stops


def test_a_released_writer_never_starts_again(tok, smalltide):
    adapter, fake = smalltide((["a"], "stop"))
    adapter.ensure_running()
    adapter.retire()
    assert fake.stops
    with pytest.raises(st.SmallTideError, match="released"):
        adapter.generate(_ids(tok, "p"), max_new_tokens=5)
    assert fake.starts == 1


@pytest.mark.parametrize("free_vram, free_ram, expected", [
    (15_300, 48_000, (7_800, 11_000)),       # the measured machine
    (9_500, 13_000, (6_000, 8_392)),         # a busier one
    (4_000, 5_000, (2_048, 3_072)),          # the least it runs with
])
def test_the_experts_get_what_is_free_up_to_the_measured_figures(
        free_vram, free_ram, expected):
    assert st.expert_budgets(free_vram, free_ram) == expected


def test_the_child_gets_our_settings_and_no_key_or_setting_of_yours():
    env = st.server_environment(
        {"PATH": "x", "SystemRoot": "w", "CUDA_VISIBLE_DEVICES": "1", "HF_TOKEN": "k",
         "OPENROUTER_API_KEY": "k", "SMALLTIDE_HOST": "0.0.0.0", "smalltide_api_key": "k"},
        model_dir="m", draft_dir="d", port=30_000, device_index=1,
        expert_vram_mb=7_800, expert_ram_mb=11_000)
    assert env["SMALLTIDE_HOST"] == "127.0.0.1" and env["PATH"] == "x"
    assert env["SystemRoot"] == "w" and env["CUDA_VISIBLE_DEVICES"] == "1"
    assert "k" not in env.values()
    assert env["SMALLTIDE_CUDA_DEVICE"] == "1" and env["SMALLTIDE_DRAFTER"] == "dflash2"
    assert int(env["SMALLTIDE_MAX_SEQ"]) == st.SERVER_CONTEXT > st.WORKING_CONTEXT_CAP
    assert all(isinstance(v, str) for v in env.values())


_CHILD = textwrap.dedent('''
    import json, os, sys
    from http.server import BaseHTTPRequestHandler, HTTPServer
    if os.path.exists("child_dies"):
        print("no such model", flush=True); sys.exit(3)
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def do_GET(self):
            self.send_response(200); self.end_headers()
            self.wfile.write(json.dumps({"status": "ok", "model": "qwen4-35b-a3b"}).encode())
    HTTPServer(("127.0.0.1", int(os.environ["SMALLTIDE_PORT"])), H).serve_forever()
''')


@pytest.fixture
def child(monkeypatch, tmp_path):
    """A real process in SmallTide's place, launched through the real code."""
    from nodes._otr_shared import proc
    script = tmp_path / "server.py"
    script.write_text(_CHILD, encoding="utf-8")
    real, launched = proc.popen, []

    def popen(argv, **kwargs):
        assert argv[1:] == ["serve"] and kwargs["stdout"] != proc.PIPE
        # The base interpreter: a venv's python.exe on Windows is a launcher whose
        # CHILD would own the port.
        launched.append(real([sys._base_executable, str(script)], **kwargs))
        return launched[-1]

    monkeypatch.setattr(proc, "popen", popen)
    monkeypatch.setattr(st, "_make_room", lambda: None)
    monkeypatch.setattr(st, "_free_mb", lambda index: (15_000, 40_000))
    monkeypatch.setattr(st, "_interrupt_check", lambda: None)
    monkeypatch.setattr(install, "host_problem", lambda device="": None)
    monkeypatch.setattr(install, "cuda_index", lambda device="": 0)
    monkeypatch.setattr(install, "verified_executable",
                        lambda: tmp_path / "smalltide-cli.exe")
    monkeypatch.setattr(install, "model_dir", lambda: tmp_path)
    monkeypatch.setattr(install, "draft_dir", lambda: tmp_path)
    yield launched
    for process in launched:
        if process.poll() is None:
            process.kill()


def test_a_real_process_is_started_recognized_and_ended(child):
    server = st._Server("cuda")
    server.start()
    assert server.running() and len(child) == 1
    server.stop("done")
    assert child[0].poll() is not None and not server.running()
    server.stop("again")                       # harmless


def test_a_process_that_dies_while_starting_is_reported_with_its_log(child, tmp_path):
    (tmp_path / "child_dies").touch()
    with pytest.raises(st.SmallTideError, match="code 3.*no such model"):
        st._Server("cuda").start()


def test_a_release_during_the_start_leaves_nothing_running(child, monkeypatch):
    server = st._Server("cuda")
    monkeypatch.setattr(server, "_answers", lambda: server.stop("released") or False)
    with pytest.raises(st.SmallTideError, match="released while"):
        server.start()
    assert child[0].poll() is not None


def test_a_start_released_during_the_file_check_leaves_the_card_alone(child, monkeypatch):
    """The next stage has the card by then: making room would unload its models."""
    server, rooms = st._Server("cuda"), []
    monkeypatch.setattr(st, "_make_room", lambda: rooms.append(1))
    monkeypatch.setattr(install, "verified_executable", lambda: server.stop("released"))
    with pytest.raises(st.SmallTideError, match="released while"):
        server.start()
    assert rooms == [] and child == []


@pytest.mark.parametrize("a_mac", [False, True])
def test_a_port_another_program_holds_is_passed_over(monkeypatch, a_mac):
    """A Mac tells only root about everyone's ports, so each program is asked."""
    psutil = pytest.importorskip("psutil")
    if a_mac:
        def refuse(kind):
            raise psutil.AccessDenied()
        theirs = types.SimpleNamespace(net_connections=refuse)
        monkeypatch.setattr(psutil, "net_connections", refuse)
        monkeypatch.setattr(psutil, "process_iter", lambda: [theirs, psutil.Process()])
    with socket.create_server(("127.0.0.1", 0)) as other:
        with socket.create_server(("127.0.0.1", 0)) as spare:
            free = spare.getsockname()[1]
        ports = iter([other.getsockname()[1], free])
        monkeypatch.setattr(st.random, "randint", lambda _a, _b: next(ports))
        assert st._free_port() == free


@pytest.mark.skipif(sys.platform != "win32", reason="Windows job objects")
def test_the_server_dies_with_the_process_that_started_it(tmp_path):
    """ComfyUI killed outright runs no cleanup; Windows must end the server."""
    parent = tmp_path / "parent.py"
    parent.write_text(textwrap.dedent('''
        import subprocess, sys, time
        sys.path.insert(0, %r)
        from nodes import _otr_smalltide_backend as st
        child = subprocess.Popen([sys._base_executable, "-c", "import time; time.sleep(60)"])
        assert st._end_with_this_process(child) is not None
        print(child.pid, flush=True)
        time.sleep(60)
    ''') % str(Path(__file__).resolve().parents[1]), encoding="utf-8")
    psutil = pytest.importorskip("psutil")
    process = subprocess.Popen([sys.executable, str(parent)], stdout=subprocess.PIPE,
                               text=True)
    try:
        lines = iter(process.stdout.readline, "")
        pid = next(int(line) for line in lines if line.strip().isdigit())
        assert psutil.pid_exists(pid)
    finally:
        process.kill()
        process.wait(10)
    deadline = time.monotonic() + 10
    while psutil.pid_exists(pid) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not psutil.pid_exists(pid)


# --------------------------------------------------------------------------- #
# the installer
# --------------------------------------------------------------------------- #

def test_every_download_is_pinned_and_none_is_python():
    files = install.MODEL_FILES + install.DRAFT_FILES
    for name, size, sha in files:
        assert size > 0 and len(sha) == 64 and not name.endswith(".py"), name
    for commit in (install.MODEL_REVISION, install.DRAFT_REVISION,
                   install.RUNTIME_ZIP["commit"]):
        assert len(commit) == 40
    assert install.DOWNLOAD_BYTES == catalog.download_bytes_for(st.MODEL_ID)
    row = catalog._by_repo_id()[st.MODEL_ID]
    weights = install.DOWNLOAD_BYTES - install.RUNTIME_ZIP["size"]
    assert row.approx_safetensors_gb == round(weights / 2 ** 30, 2)
    assert row.hf_repo_id == install.MODEL_REPO


@pytest.fixture
def small(monkeypatch, tmp_path):
    """The installer with small stand-in files, a stand-in release and one LLM root."""
    def pin(name, data):
        return (name, len(data), hashlib.sha256(data).hexdigest())

    exe = b"program" * 50
    source = {"config.json": b"{}", "sub/tokenizer.json": b"tokens", "draft.bin": b"dd"}
    archive = tmp_path / "release.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        for name in install.RUNTIME_MEMBERS:
            bundle.writestr("%s/%s" % (install._RUNTIME_NAME, name),
                            exe if name.endswith(".exe") else b"text")
        bundle.writestr("%s/scripts/other.ps1" % install._RUNTIME_NAME, b"no")
        bundle.writestr("../escape.txt", b"no")
    data = archive.read_bytes()
    root = tmp_path / "LLM"
    root.mkdir()
    monkeypatch.setattr(install, "_roots", lambda: [root])
    monkeypatch.setattr(install, "own_runtime", lambda: None)
    monkeypatch.setattr(install, "host_problem", lambda device="": None)
    monkeypatch.setattr(install, "_executable_name", lambda: "smalltide-cli.exe")
    monkeypatch.setattr(install, "EXECUTABLE_SHA256", hashlib.sha256(exe).hexdigest())
    monkeypatch.setattr(install, "MODEL_FILES", (
        pin("config.json", source["config.json"]),
        pin("sub/tokenizer.json", source["sub/tokenizer.json"])))
    monkeypatch.setattr(install, "DRAFT_FILES", (pin("draft.bin", source["draft.bin"]),))
    monkeypatch.setattr(install, "EXPERT_PACK_BYTES", 10)
    monkeypatch.setattr(install, "RUNTIME_ZIP", {
        **install.RUNTIME_ZIP, "size": len(data),
        "sha256": hashlib.sha256(data).hexdigest()})
    fetched = []

    def hub(staging):
        def fetch(spec, metadata, progress=None):
            fetched.append(spec["filename"])
            path = Path(staging) / spec["filename"]
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(source[spec["filename"]])
            return path
        return fetch

    def download(url, dst, hash_prefix=None, progress=True):
        assert url.startswith("https://github.com/raspy135/SmallTide/releases/")
        fetched.append("runtime")
        Path(dst).write_bytes(archive.read_bytes())

    monkeypatch.setattr(install, "_fetch_from_hub", hub)
    monkeypatch.setattr("torch.hub.download_url_to_file", download)
    return types.SimpleNamespace(root=root, fetched=fetched, archive=archive)


def test_a_first_use_installs_everything_and_a_second_fetches_nothing(small):
    assert install.on_disk() is False
    install.ensure_installed("cuda")
    assert sorted(small.fetched) == ["config.json", "draft.bin", "runtime",
                                     "sub/tokenizer.json"]
    assert install.on_disk() is True
    assert install.verified_executable().is_file()
    names = {p.name for p in small.root.rglob("*")}
    assert "other.ps1" not in names and "escape.txt" not in names
    assert ".otr-download" not in names, "no second copy is left behind"
    small.fetched.clear()
    install.ensure_installed("cuda")
    assert small.fetched == []


def test_only_what_is_missing_is_fetched(small):
    install.ensure_installed("cuda")
    small.fetched.clear()
    (small.root / "Qwen4-35B-A3B-NVFP4" / "config.json").unlink()
    install.ensure_installed("cuda")
    assert small.fetched == ["config.json"]


def test_a_failed_program_download_says_what_to_do(small, monkeypatch):
    def offline(url, dst, hash_prefix=None, progress=True):
        raise OSError("getaddrinfo failed")

    monkeypatch.setattr("torch.hub.download_url_to_file", offline)
    with pytest.raises(install.SmallTideInstallError,
                       match="getaddrinfo failed.*internet connection"):
        install.ensure_installed("cuda")


@pytest.mark.parametrize("cancelled", [True, False])
def test_a_program_download_that_stops_does_not_hold_the_queue(
        small, monkeypatch, cancelled):
    """torch's downloader has no timeout and never looks at Cancel."""
    line_is_dead = threading.Event()

    def stalled(url, dst, hash_prefix=None, progress=True):
        Path(dst).write_bytes(b"half")
        line_is_dead.wait(30)

    def cancel():
        if cancelled and (small.root / "smalltide-runtime" / ".download").is_dir():
            raise KeyboardInterrupt("the run was cancelled")

    monkeypatch.setattr("torch.hub.download_url_to_file", stalled)
    monkeypatch.setattr(install, "_DOWNLOAD_STALL_S", 30.0 if cancelled else 0.5)
    try:
        with pytest.raises(KeyboardInterrupt if cancelled
                           else install.SmallTideInstallError,
                           match="cancelled" if cancelled else "stopped sending"):
            install.ensure_installed("cuda", cancel=cancel)
    finally:
        line_is_dead.set()


def test_a_file_of_the_wrong_size_is_reported_and_left_alone(small):
    install.ensure_installed("cuda")
    path = small.root / "Qwen4-35B-A3B-NVFP4" / "config.json"
    path.write_bytes(b"mine, not theirs")
    with pytest.raises(install.SmallTideInstallError, match="left alone"):
        install.ensure_installed("cuda")
    assert path.read_bytes() == b"mine, not theirs"


def test_a_changed_program_is_never_started(small):
    install.ensure_installed("cuda")
    program = install.executable()
    program.write_bytes(b"something else")
    with pytest.raises(install.SmallTideInstallError, match="not started"):
        install.verified_executable()


def test_a_full_disk_is_said_before_the_first_byte(small, monkeypatch):
    monkeypatch.setattr(install.shutil, "disk_usage",
                        lambda _p: types.SimpleNamespace(free=1000))
    with pytest.raises(install.SmallTideInstallError, match="needs"):
        install.ensure_installed("cuda")
    assert small.fetched == []


def test_the_first_start_needs_room_even_with_nothing_to_download(small, monkeypatch):
    """The program writes its own 18 GB then, and would only say so in its log."""
    install.ensure_installed("cuda")
    monkeypatch.setattr(install.shutil, "disk_usage",
                        lambda _p: types.SimpleNamespace(free=1000))
    with pytest.raises(install.SmallTideInstallError, match="needs"):
        install.ensure_installed("cuda")
    (install.model_dir() / install.EXPERT_PACK).write_bytes(b"packed")
    install.ensure_installed("cuda")


def _card(monkeypatch, *, available=True, capability=(10, 0), gib=16.0, platform="win32",
          machine="AMD64", hip=None):
    monkeypatch.delenv(install.RUNTIME_DIR_ENV, raising=False)
    monkeypatch.setattr(install.sys, "platform", platform)
    monkeypatch.setattr(install.platform, "machine", lambda: machine)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: available)
    monkeypatch.setattr(torch.version, "hip", hip, raising=False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _i=0: capability)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _i=0: "Test Card")
    monkeypatch.setattr(torch.cuda, "get_device_properties",
                        lambda _i=0: types.SimpleNamespace(total_memory=int(gib * 2 ** 30)))
    monkeypatch.setattr(install, "cuda_index", lambda device="": 0)


@pytest.mark.parametrize("card, device, words", [
    ({}, "cuda", None),
    ({"platform": "linux", "machine": "x86_64"}, "cuda", "Windows x64 only"),
    ({"available": False}, "cuda", "NVIDIA card"),
    ({"hip": "6.2"}, "cuda", "NVIDIA card"),
    ({"capability": (7, 5)}, "cuda", "RTX 30 series"),
    ({"gib": 4.0}, "cuda", "16 GB card"),
    ({"gib": 8.0}, "cuda", None),
    ({}, "cpu", "on cpu"),
])
def test_a_machine_that_cannot_run_it_is_told_why(monkeypatch, card, device, words):
    _card(monkeypatch, **card)
    problem = install.host_problem(device)
    assert problem is None if words is None else words in problem


def test_your_own_build_opens_other_systems(monkeypatch, tmp_path):
    _card(monkeypatch, platform="linux", machine="x86_64")
    monkeypatch.setenv(install.RUNTIME_DIR_ENV, str(tmp_path))
    assert install.host_problem("cuda") is None
    assert install.runtime_dir() == tmp_path


def test_a_machine_that_cannot_run_it_downloads_nothing(small, monkeypatch):
    monkeypatch.setattr(install, "host_problem", lambda device="": "no NVIDIA card")
    with pytest.raises(install.SmallTideInstallError, match="no NVIDIA card"):
        install.ensure_installed("cuda")
    assert small.fetched == []


# --------------------------------------------------------------------------- #
# the wiring
# --------------------------------------------------------------------------- #

def test_the_id_is_one_id_everywhere():
    from nodes._otr_loader_backends import chat_template_kwargs
    from nodes._otr_model_runtime import get_backend_for_row
    from nodes._otr_shared import llm_policy, shortcodes
    row = catalog._by_repo_id()[st.MODEL_ID]
    assert catalog.QWEN4_LLM == st.MODEL_ID == va._SMALLTIDE_WRITER
    assert (row.provider, row.loader_backend) == (st.PROVIDER, st.LOADER_BACKEND)
    assert row.context_window == st.WORKING_CONTEXT_CAP
    assert type(get_backend_for_row(row)).__name__ == "SmallTideBackend"
    assert llm_policy.lane_for_row(row) == llm_policy.LANE_TRANSFORMERS
    assert shortcodes.code_for("llm", st.MODEL_ID) != "unk"
    assert chat_template_kwargs(st.MODEL_ID) == {"enable_thinking": False}
    assert catalog.sampling_baseline(st.MODEL_ID) == (0.7, 0.95, 20)
    verdict = catalog.resolve_context_cap(st.MODEL_ID, context_pin=None)
    assert verdict.value == st.WORKING_CONTEXT_CAP


def test_the_dropdown_offers_it_and_the_tooltip_says_what_it_needs():
    assert st.MODEL_ID in catalog.dropdown_choices()
    line = catalog.writer_fit_line(st.MODEL_ID)
    for words in ("about 47.7 GB", "18.2 GB", "Windows x64", "RTX 30 series"):
        assert words in line


def test_the_two_widgets_it_ignores_are_sent_as_off_for_it_alone():
    from nodes.OTR_LedgerScriptWriter import _SlotScheduler
    slots = _SlotScheduler(creative_id=st.MODEL_ID, technical_id="Qwen/Qwen3.5-4B",
                           min_p=0.05, repetition_penalty=1.03)
    ours, other = slots.sampling_for("creative"), slots.sampling_for("technical")
    assert (ours["min_p"], ours["repetition_penalty"]) == (0.0, 1.0)
    assert (other["min_p"], other["repetition_penalty"]) == (0.05, 1.03)


@pytest.mark.parametrize("creative, technical, planned", [
    (st.MODEL_ID, "Qwen/Qwen3.5-4B", True), ("Qwen/Qwen3.5-4B", st.MODEL_ID, True),
    ("Qwen/Qwen3.5-4B", "Qwen/Qwen3.5-4B", False),
])
def test_the_preflight_installs_it_before_anything_runs(
        monkeypatch, creative, technical, planned):
    prompt = {"63": {"class_type": "OTR_WorkflowValidator", "inputs": {}},
              "1": {"class_type": "OTR_LedgerScriptWriter",
                    "inputs": {"gate_in": ["63", 0], "replay_from": "",
                               "llm_device": "cuda",
                               "creative_writing_model": creative,
                               "technical_model": technical}}}
    management = types.ModuleType("comfy.model_management")
    management.throw_exception_if_processing_interrupted = lambda: None
    comfy = types.ModuleType("comfy")
    comfy.model_management = management
    monkeypatch.setitem(sys.modules, "comfy", comfy)
    monkeypatch.setitem(sys.modules, "comfy.model_management", management)
    asked = []
    monkeypatch.setattr(install, "ensure_installed",
                        lambda device="", cancel=None: asked.append(device))
    va.ensure_prompt_visual_assets(prompt, "63")
    assert asked == (["cuda"] if planned else [])


@pytest.fixture
def slot_env(monkeypatch, tok):
    """request_slot with the install and the server faked and every step that belongs
    to another writer wired to fail."""
    monkeypatch.delenv("OTR_HARD_VRAM_CONTEXT_LIMIT", raising=False)
    loader.LLM_CACHE.update({"model_id": None, "slot": None, "cache_entry": None})

    def forbidden(name):
        def _raise(*_a, **_k):
            raise AssertionError("the SmallTide arm reached " + name)
        return _raise

    from nodes import _otr_hf_env
    monkeypatch.setattr(_otr_hf_env, "ensure_hf_home", forbidden("ensure_hf_home"))
    monkeypatch.setattr(catalog, "auto_download_if_missing", forbidden("auto_download"))
    monkeypatch.setattr(loader, "load_llm", forbidden("load_llm"))
    monkeypatch.setattr(loader, "_assert_policy_admits_vram", forbidden("the estimate"))
    monkeypatch.setattr(install, "ensure_installed", lambda device="", cancel=None: None)
    monkeypatch.setattr(install, "tokenizer_dir", lambda: "tokenizer")
    monkeypatch.setattr(install, "model_dir", lambda: Path("model"))
    monkeypatch.setattr(install, "cuda_index", lambda device="": 0)
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda *a, **k: tok)
    servers = []

    class Server:
        _stopped = False

        def __init__(self, device=""):
            self.stops, self.on_start = [], None
            servers.append(self)

        def start(self):
            slot_env_hooks["start"]()

        def running(self):
            return not self.stops

        def stop(self, why):
            self.stops.append(why)

    slot_env_hooks = {"start": lambda: None}
    monkeypatch.setattr(st, "_Server", Server)
    yield types.SimpleNamespace(servers=servers, hooks=slot_env_hooks)
    st.shut_down("test over")
    loader.LLM_CACHE.update({"model_id": None, "slot": None, "cache_entry": None})


def test_both_slots_share_one_server_and_a_release_ends_it(slot_env):
    first = loader.request_slot("creative", st.MODEL_ID)
    assert loader.request_slot("technical", st.MODEL_ID) is first
    assert len(slot_env.servers) == 1 and slot_env.servers[0].running()
    assert loader.has_local_resident_llm() is True
    assert loader.unload_llm_if_local_resident() is True
    assert not slot_env.servers[0].running()
    with pytest.raises(st.SmallTideError, match="released"):
        first["model"].ensure_running()


def test_an_abandoned_call_loses_its_server_at_once(slot_env):
    loader.request_slot("creative", st.MODEL_ID)
    loader.invalidate_cache_no_gpu_teardown()
    assert not slot_env.servers[0].running()


def test_a_start_abandoned_halfway_leaves_no_server_and_no_cache_entry(slot_env):
    slot_env.hooks["start"] = loader.invalidate_cache_no_gpu_teardown
    entry = loader.request_slot("creative", st.MODEL_ID)
    assert loader.LLM_CACHE["cache_entry"] is None
    assert not slot_env.servers[0].running()
    with pytest.raises(st.SmallTideError, match="released"):
        entry["model"].ensure_running()


def test_a_call_abandoned_during_the_download_never_takes_the_card(slot_env, monkeypatch):
    monkeypatch.setattr(install, "ensure_installed",
                        lambda device="", cancel=None: loader.invalidate_cache_no_gpu_teardown())
    with pytest.raises(st.SmallTideError, match="abandoned"):
        loader.request_slot("creative", st.MODEL_ID)
    assert slot_env.servers == []


def test_a_failed_start_leaves_nothing_behind(slot_env):
    def fail():
        raise st.SmallTideError("no")

    slot_env.hooks["start"] = fail
    with pytest.raises(st.SmallTideError):
        loader.request_slot("creative", st.MODEL_ID)
    assert not slot_env.servers[0].running() and st._current is None


def test_load_llm_refuses_it_before_any_hf_work(monkeypatch):
    from nodes import _otr_hf_env
    monkeypatch.setattr(_otr_hf_env, "ensure_hf_home",
                        lambda: (_ for _ in ()).throw(AssertionError("HF work")))
    with pytest.raises(loader.ModelLoaderError, match="request_slot"):
        loader.load_llm(st.MODEL_ID)


def test_random_documents_survive_random_cuts(tok):
    """A seeded sample of the longer fuzz this was built with."""
    rng = random.Random(20261230)
    for _ in range(25):
        value = {"title": "".join(rng.choice('ab "\\\u00e9,}]') for _ in range(rng.randint(3, 12))),
                 "beats": [{"beat_id": "d%03d" % rng.randint(0, 999),
                            "mood": rng.choice(["heroic", "heretic", "calm"]),
                            "lines": rng.randint(-99, 9999)}
                           for _ in range(rng.randint(1, 2))],
                 "note": rng.choice([None, "x"])}
        text, pieces = json.dumps(value, ensure_ascii=rng.random() < 0.5), []
        at = 0
        while at < len(text):
            step = rng.randint(1, 9)
            pieces.append(text[at:at + step])
            at += step
        stream = SchemaStream(_constraint(tok, Doc))
        assert not _run(stream, pieces), text
        assert json.loads(stream.committed) == value
