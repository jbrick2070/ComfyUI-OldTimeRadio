"""A writer that dies in the middle of a script ends the episode.

It used to be read as one unfillable line, and then as another, to the last one: the
episode went on to pictures and sound and was published with its lines missing."""
from __future__ import annotations

import ast
import gc
import weakref
from pathlib import Path

import pytest

from nodes import _otr_compose_exchange as CE
from nodes import _otr_line_composer as LC

WRITER = Path(__file__).resolve().parents[1] / "nodes" / "OTR_LedgerScriptWriter.py"
LINE = "The signal is steady."


@pytest.fixture
def clock(monkeypatch):
    """Time that passes only while the composer waits."""
    now = [100.0]
    monkeypatch.setattr(LC.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(LC.time, "sleep", lambda s: now.__setitem__(0, now[0] + s))
    return now


def _writer(*answers):
    """One entry per request, the last one for ever. An exception is raised."""
    asked = []

    def creative_fn(messages, *, temperature, max_new_tokens, stop=None):
        asked.append(messages)
        answer = answers[min(len(asked), len(answers)) - 1]
        if isinstance(answer, BaseException):
            raise answer
        return answer

    creative_fn.asked = asked
    return creative_fn


def _compose(creative_fn, **more):
    return LC.compose_line(
        creative_fn=creative_fn, creative_repo_id="some/writer",
        req=LC.LineRequest(speaker="MARA", intent="Answer.", mood="calm",
                           canon_header="A relay station.", last_lines=[]), **more)


GONE = RuntimeError("CUDA error: device lost")


def test_a_dead_writer_stops_the_episode_and_says_why(clock):
    with pytest.raises(LC.WriterStoppedError) as stopped:
        _compose(_writer(GONE))
    said = str(stopped.value)
    assert "some/writer" in said and "MARA" in said and "device lost" in said
    assert "nothing was published" in said
    # Not the error the script loop treats as one missing line.
    assert not isinstance(stopped.value, LC.LineCompositionFailedError)
    assert 60 <= clock[0] - 100 <= 90


def test_a_writer_that_comes_back_still_writes_the_line(clock):
    writer = _writer(GONE, GONE, GONE, "ready", LINE)
    assert _compose(writer).text == LINE
    assert clock[0] - 100 == 5


def test_one_line_the_writer_refuses_is_only_one_line(clock):
    writer = _writer(GONE, GONE, "ready", GONE)
    with pytest.raises(LC.LineCompositionFailedError):
        _compose(writer)
    assert len(writer.asked) == 5 and clock[0] == 100


def test_a_drop_that_is_over_before_the_first_question_costs_no_line(clock):
    assert _compose(_writer(GONE, GONE, "ready", LINE)).text == LINE
    assert clock[0] == 100


def test_an_empty_reply_right_after_an_outage_costs_no_line(clock):
    assert _compose(_writer(GONE, GONE, "ready", "", LINE)).text == LINE


def test_a_failed_request_is_out_of_memory_before_the_next_one(clock):
    """An error that is kept keeps the tensors of its call, and an out-of-memory
    retry then has less room than the first try."""
    class Tensors:
        pass

    made, alive = [], []

    def creative_fn(messages, *, temperature, max_new_tokens, stop=None):
        alive.append(sum(ref() is not None for ref in made))
        tensors = Tensors()
        made.append(weakref.ref(tensors))
        if len(messages) == 1:
            return "ready"
        raise RuntimeError("out of memory")

    gc.disable()
    try:
        with pytest.raises(LC.LineCompositionFailedError):
            _compose(creative_fn)
    finally:
        gc.enable()
    assert alive == [0, 0, 0, 0, 0]


def test_a_writer_that_answers_with_nothing_is_not_asked_whether_it_is_there(clock):
    writer = _writer("", " ")
    with pytest.raises(LC.LineCompositionFailedError):
        _compose(writer)
    assert len(writer.asked) == 2


def test_a_writer_that_dies_on_the_second_try_is_noticed(clock):
    with pytest.raises(LC.WriterStoppedError):
        _compose(_writer("", GONE))


def test_a_cloud_writer_is_asked_without_a_temperature(clock):
    seen = []

    def creative_fn(messages, *, temperature, max_new_tokens, stop=None):
        seen.append(temperature)
        raise GONE

    with pytest.raises(LC.WriterStoppedError):
        _compose(creative_fn, base_temperature=None)
    assert set(seen) == {None}


def test_cancel_gets_through_while_waiting(clock, monkeypatch):
    from nodes import _otr_model_loader as loader

    class Cancelled(BaseException):
        pass

    def cancel():
        raise Cancelled

    monkeypatch.setattr(loader, "raise_if_processing_interrupted", cancel)
    with pytest.raises(Cancelled):
        _compose(_writer(GONE))


def test_an_optional_second_ask_never_costs_the_line_it_already_has():
    first = LC.LineResult("I need proof of that recording, right now.")

    def again():
        raise LC.WriterStoppedError("gone")

    assert CE.unrepeated(first, ["MARA: " + first.text], again) is first


@pytest.mark.parametrize(("missing", "written", "stops"), [
    (0, 0, False), (1, 1, False), (2, 15, False), (1, 0, True), (9, 8, True)])
def test_an_episode_with_most_of_its_lines_missing_is_stopped(missing, written, stops):
    reasons = [f"reason {n}" for n in range(missing)]
    if not stops:
        LC.stop_if_most_lines_are_missing(reasons, written, "some/writer")
        return
    with pytest.raises(LC.WriterStoppedError, match=reasons[-1]):
        LC.stop_if_most_lines_are_missing(reasons, written, "some/writer")


def test_the_script_loop_counts_its_missing_lines_and_checks_them():
    tree = ast.parse(WRITER.read_text(encoding="utf-8"))
    checks = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
              and getattr(n.func, "attr", "") == "stop_if_most_lines_are_missing"]
    assert len(checks) == 1
    assert [ast.unparse(a) for a in checks[0].args[:2]] == [
        "_missing_lines", "len(_spoken_lines)"]
    # Right after the loop over the beats, on every path.
    bodies = [n.body for n in ast.walk(tree) if isinstance(getattr(n, "body", None), list)]
    here = next(b for b in bodies if any(
        isinstance(s, ast.Expr) and s.value is checks[0] for s in b))
    loop, check = (next(n for n, s in enumerate(here) if test(s)) for test in (
        lambda s: isinstance(s, ast.For) and ast.unparse(s.iter) == "enumerate(outline.beats)",
        lambda s: isinstance(s, ast.Expr) and s.value is checks[0]))
    assert check > loop
    counted = [n for n in ast.walk(tree) if isinstance(n, ast.ExceptHandler)
               and any(isinstance(c, ast.Call) and getattr(c.func, "attr", "") == "append"
                       and getattr(c.func.value, "id", "") == "_missing_lines"
                       for c in ast.walk(n))]
    assert len(counted) == 1
