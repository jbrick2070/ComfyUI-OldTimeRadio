"""Publication eligibility, end to end -- one producer, one consumer, no guess.

THE DEFECT THIS SUITE PINS. The operator rule "a research_only source BLOCKS
publish" was realised by raising at the FREEZE, which killed a finished render
rather than withholding a copy: the operator lost the whole episode, including
the archival copy a research-only source is actually cleared for. The rule now
lands at the publication boundary. These tests assert the rule still bites, and
that the render survives it.

What is deliberately asymmetric, and why each half is tested separately: the
PRODUCER never blocks for a reason it cannot substantiate (an absent rights
record is the ordinary state on four of six banks), while the CONSUMER blocks on
anything it cannot read (a missing receipt is not permission). Test both
directions or the asymmetry silently collapses into whichever one somebody
edited last.

CPU-only: plain dicts, tmp_path, no ffmpeg, no GPU, no model load.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from nodes import _otr_ledger as OTRL
from nodes import _otr_ledger_freeze as LF
from nodes import _otr_publication_eligibility as PE
from nodes import otr_master_audio_mux as MUX


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _ledger(provenance=None, source_meta=None, *, episode_id="the_test_episode",
            source_bank="public_domain"):
    """A ledger complete enough to FREEZE.

    The structural keys matter: several tests below drive the real Phase 10,
    and a fixture missing `cast`/`beats`/`shots` fails the freeze for reasons
    that have nothing to do with publication -- which would make a
    "research_only still freezes" test pass or fail for the wrong reason.
    """
    meta = {"source_bank": source_bank, "episode_title": "T", "style": "s"}
    if provenance is not None:
        meta["provenance"] = provenance
    if source_meta is not None:
        meta["source_meta"] = source_meta
    return {
        "schema_version": LF.EXPECTED_SCHEMA_VERSION,
        "episode_id": episode_id,
        "meta": meta,
        "cast": [{"char_id": "c01", "name": "NARRATOR"}],
        "lines": [{"line_id": "b1", "char_id": "c01",
                   "speaker_role": "character", "text": "hi"}],
        "beats": [],
        "scenes": [],
        "shots": [],
        "music": [],
        "clips": [],
    }


def _record_mux_destination(monkeypatch):
    """Stub the ffmpeg mux and capture the path it was told to write.

    The destination is the thing under test in the ``output_path`` cases -- not
    what the report says afterwards -- because a file written into obs is
    already there by the time any report is assembled.
    """
    seen = {}

    def _fake_mux(silent_video_path, master_audio_path, out_path, **kwargs):
        seen["out"] = out_path
        return out_path, ["mux gate OK"]

    monkeypatch.setattr(MUX, "mux_master_audio", _fake_mux)
    return seen


_CLEARED = {"status": "public_domain_us", "blocks_publish": False}
_RESEARCH = {"status": "research_only", "blocks_publish": True,
             "source_label": "Restricted Collection"}
_NAMED = {"title": "The Time Machine", "author": "H. G. Wells"}


# --------------------------------------------------------------------------- #
# the producer: rights decide, identity only explains
# --------------------------------------------------------------------------- #
class TestProducer:
    def test_a_cleared_source_is_eligible(self):
        el = PE.evaluate_publication_eligibility(_ledger(_CLEARED, _NAMED))
        assert el.eligible is True
        assert PE.REASON_RIGHTS_CLEARED in el.reasons
        assert el.blocking_reasons == ()

    def test_research_only_is_the_block(self):
        el = PE.evaluate_publication_eligibility(_ledger(_RESEARCH, _NAMED))
        assert el.eligible is False
        assert el.blocking_reasons == (PE.REASON_RIGHTS_RESEARCH_ONLY,)

    def test_an_unstamped_rights_record_is_NOT_a_block(self):
        """The normaliser is opt-in per bank. Four of six banks never stamp it,
        so reading its absence as a denial would withhold every original,
        media_archive and news episode ever rendered."""
        el = PE.evaluate_publication_eligibility(_ledger(None))
        assert el.eligible is True
        assert PE.REASON_RIGHTS_NOT_STAMPED in el.reasons

    def test_a_malformed_rights_record_is_named_but_not_a_block(self):
        el = PE.evaluate_publication_eligibility(_ledger("research_only"))
        assert el.eligible is True
        assert PE.REASON_RIGHTS_MALFORMED in el.reasons

    def test_a_degraded_identity_never_blocks(self):
        """Zero of 65 units lack a title or author (schema-enforced), so an
        identity rule could only ever fire on a corpus fault -- and the answer
        to a corpus fault is a receipt, not a withheld episode."""
        el = PE.evaluate_publication_eligibility(_ledger(_CLEARED, {"title": ""}))
        assert el.eligible is True
        assert PE.REASON_IDENTITY_DEGRADED in el.reasons

    def test_a_complete_identity_is_recorded(self):
        el = PE.evaluate_publication_eligibility(_ledger(_CLEARED, _NAMED))
        assert PE.REASON_IDENTITY_COMPLETE in el.reasons

    def test_a_lane_with_no_bibliographic_identity_is_not_applicable(self):
        el = PE.evaluate_publication_eligibility(
            _ledger(None, None, source_bank="original"))
        assert PE.REASON_IDENTITY_NOT_APPLICABLE in el.reasons

    def test_a_junk_ledger_cannot_raise(self):
        for junk in (None, [], "ledger", 7):
            assert PE.evaluate_publication_eligibility(junk).eligible is True

    def test_evaluate_does_not_stamp_and_stamp_does(self):
        led = _ledger(_CLEARED, _NAMED)
        PE.evaluate_publication_eligibility(led)
        assert PE.PUBLICATION_ELIGIBILITY_META_KEY not in led["meta"]
        PE.stamp_publication_eligibility(led)
        assert led["meta"][PE.PUBLICATION_ELIGIBILITY_META_KEY]["eligible"] is True

    def test_the_stamp_is_idempotent(self):
        """A receipt that changes when nothing changed re-runs the terminal mux
        on every save, because the mux's cache key is built on its digest."""
        led = _ledger(_CLEARED, _NAMED)
        first = PE.stamp_publication_eligibility(led)
        snapshot = json.dumps(led["meta"][PE.PUBLICATION_ELIGIBILITY_META_KEY],
                              sort_keys=True)
        second = PE.stamp_publication_eligibility(led)
        assert first.digest == second.digest
        assert json.dumps(led["meta"][PE.PUBLICATION_ELIGIBILITY_META_KEY],
                          sort_keys=True) == snapshot


class TestDigest:
    def test_the_digest_is_a_stable_content_hash_not_pythons_salted_hash(self):
        """`hash()` on a str is salted per interpreter, so the key it produces
        changes at every server boot -- harmless until it gates a deliverable."""
        el = PE.evaluate_publication_eligibility(_ledger(_CLEARED, _NAMED))
        assert len(el.digest) == 64
        int(el.digest, 16)  # raises if it is not hex
        assert el.digest == PE.evaluate_publication_eligibility(
            _ledger(_CLEARED, _NAMED)).digest

    def test_the_digest_moves_when_the_verdict_moves(self):
        cleared = PE.evaluate_publication_eligibility(_ledger(_CLEARED, _NAMED))
        blocked = PE.evaluate_publication_eligibility(_ledger(_RESEARCH, _NAMED))
        assert cleared.digest != blocked.digest


# --------------------------------------------------------------------------- #
# the consumer: anything unreadable is blocked
# --------------------------------------------------------------------------- #
class TestConsumerFailsClosed:
    def test_an_eligible_receipt_publishes(self):
        led = _ledger(_CLEARED, _NAMED)
        PE.stamp_publication_eligibility(led)
        d = PE.decide_from_meta(led["meta"], expected_episode_id=led["episode_id"])
        assert d.publishable is True
        assert d.digest

    def test_an_ineligible_receipt_names_its_blocking_reason(self):
        led = _ledger(_RESEARCH, _NAMED)
        PE.stamp_publication_eligibility(led)
        d = PE.decide_from_meta(led["meta"])
        assert d.publishable is False
        assert d.reason == "ineligible"
        assert PE.REASON_RIGHTS_RESEARCH_ONLY in d.detail

    def test_no_receipt_is_not_permission(self):
        d = PE.decide_from_meta({"source_bank": "public_domain"})
        assert d.publishable is False
        assert d.reason == PE.DECISION_NO_RECEIPT

    @pytest.mark.parametrize("receipt", ["yes", 1, [], True])
    def test_a_malformed_receipt_is_blocked(self, receipt):
        d = PE.decide_from_meta({PE.PUBLICATION_ELIGIBILITY_META_KEY: receipt})
        assert d.publishable is False
        assert d.reason == PE.DECISION_MALFORMED

    def test_an_unknown_version_is_blocked(self):
        """An old node must never approve a publication under rules it has
        never seen."""
        d = PE.decide_from_meta({PE.PUBLICATION_ELIGIBILITY_META_KEY: {
            "version": "publication_eligibility_v99", "eligible": True,
            "episode_id": "e", "reasons": [],
        }})
        assert d.publishable is False
        assert d.reason == PE.DECISION_VERSION_UNKNOWN

    def test_a_non_bool_eligible_field_is_blocked(self):
        d = PE.decide_from_meta({PE.PUBLICATION_ELIGIBILITY_META_KEY: {
            "version": PE.PUBLICATION_ELIGIBILITY_VERSION,
            "eligible": "true", "episode_id": "e", "reasons": [],
        }})
        assert d.publishable is False
        assert d.reason == PE.DECISION_MALFORMED

    def test_a_receipt_for_a_DIFFERENT_episode_is_blocked(self):
        """The stale-singleton case. One episode must never be gated on
        another's verdict, in either direction."""
        led = _ledger(_CLEARED, _NAMED, episode_id="an_earlier_episode")
        PE.stamp_publication_eligibility(led)
        d = PE.decide_from_meta(led["meta"], expected_episode_id="tonights_episode")
        assert d.publishable is False
        assert d.reason == PE.DECISION_EPISODE_MISMATCH

    def test_unreadable_meta_is_blocked(self):
        assert PE.decide_from_meta(None).publishable is False
        assert PE.decide_from_meta("meta").publishable is False

    def test_every_refusal_states_a_REMEDY_not_just_an_offence(self):
        """The defect class this sprint is fixing in D3, applied to itself.

        A markup ladder burned four rungs re-emitting `END` because nothing
        ever said `END.` (Bible 12.105). "No eligibility receipt" has the same
        shape: it says what happened and leaves the operator to discover that
        the producer is Phase 10 of the freeze cascade. Every consumer-side
        refusal must name the fix, and a NEW refusal cannot ship without one.
        """
        refusals = {
            name: getattr(PE, name) for name in dir(PE)
            if name.startswith("DECISION_") and name != "DECISION_REMEDIES"
        }
        assert refusals, "no DECISION_* constants found"
        missing = [n for n, v in refusals.items() if v not in PE.DECISION_REMEDIES]
        assert missing == [], "refusals with no remedy: %s" % missing
        for value in refusals.values():
            summary = PE.PublicationDecision(False, value, "detail").summary()
            assert "TO FIX:" in summary
            assert PE.DECISION_REMEDIES[value] in summary

    def test_a_rights_block_gets_NO_remedy(self):
        """`ineligible` is the system working, not a fault to repair. Telling
        an operator how to "fix" a research-only source would be inviting them
        to defeat the rule."""
        led = _ledger(_RESEARCH, _NAMED)
        PE.stamp_publication_eligibility(led)
        assert "TO FIX:" not in PE.decide_from_meta(led["meta"]).summary()

    def test_an_ANONYMOUS_receipt_cannot_answer_for_a_named_episode(self):
        """Unprovable is not the same as agreed.

        A receipt with the current version, a valid `eligible` flag and NO
        episode id clears every earlier gate. An earlier cut then skipped the
        identity check entirely when either side was empty, so this receipt
        would have answered for any episode that asked. Found by the agy QA
        round. (No `expected` supplied is still fine -- the caller asserted
        nothing, so there is nothing to disprove.)
        """
        anonymous = {PE.PUBLICATION_ELIGIBILITY_META_KEY: {
            "version": PE.PUBLICATION_ELIGIBILITY_VERSION,
            "eligible": True, "episode_id": "", "reasons": [],
        }}
        blocked = PE.decide_from_meta(anonymous, expected_episode_id="tonight")
        assert blocked.publishable is False
        assert blocked.reason == PE.DECISION_EPISODE_MISMATCH
        assert PE.decide_from_meta(anonymous).publishable is True


# --------------------------------------------------------------------------- #
# the freeze: G14 warns, the render survives, and the receipt is stamped there
# --------------------------------------------------------------------------- #
class TestFreezeIsTheProducer:
    def test_g14_is_a_WARNING_not_a_freeze_error(self):
        report = LF.run_gap_audit(_ledger(_RESEARCH, _NAMED), label="pre")
        assert not [e for e in report.errors if "G14" in e]
        assert [w for w in report.warnings if "G14" in w]

    def test_a_research_only_episode_STILL_FREEZES(self):
        """The whole point. This used to raise FreezeAssertionError and destroy
        a finished render to prevent a copy nobody had made yet."""
        led = _ledger(_RESEARCH, _NAMED)
        LF.phase_10_gap_audit_post_and_freeze(led)
        assert led["meta"]["freeze_verdict"] == "frozen_with_warns"
        assert led["meta"]["cleanup_locked"] is True

    def test_phase_10_stamps_the_receipt_and_it_says_blocked(self):
        led = _ledger(_RESEARCH, _NAMED)
        LF.phase_10_gap_audit_post_and_freeze(led)
        receipt = led["meta"][PE.PUBLICATION_ELIGIBILITY_META_KEY]
        assert receipt["eligible"] is False
        assert PE.REASON_RIGHTS_RESEARCH_ONLY in receipt["blocking_reasons"]
        assert receipt["episode_id"] == "the_test_episode"

    def test_phase_10_stamps_a_cleared_episode_eligible(self):
        led = _ledger(_CLEARED, _NAMED)
        LF.phase_10_gap_audit_post_and_freeze(led)
        assert led["meta"][PE.PUBLICATION_ELIGIBILITY_META_KEY]["eligible"] is True

    def test_a_structural_error_still_rejects_the_freeze(self):
        """Softening G14 must not soften the gate. A real structural fault
        (schema_version) still raises."""
        led = _ledger(_CLEARED, _NAMED)
        led["schema_version"] = "l0-ancient"
        with pytest.raises(LF.FreezeAssertionError):
            LF.phase_10_gap_audit_post_and_freeze(led)

    def test_a_rejected_freeze_stamps_NO_receipt_so_the_mux_blocks(self):
        led = _ledger(_CLEARED, _NAMED)
        led["schema_version"] = "l0-ancient"
        with pytest.raises(LF.FreezeAssertionError):
            LF.phase_10_gap_audit_post_and_freeze(led)
        assert PE.PUBLICATION_ELIGIBILITY_META_KEY not in led["meta"]
        assert PE.decide_from_meta(led["meta"]).publishable is False

    def test_the_read_only_audit_stamps_nothing(self):
        """`run_gap_audit` is read-only by contract; a stamping audit is how a
        read-only guarantee quietly stops being true."""
        led = _ledger(_RESEARCH, _NAMED)
        before = json.dumps(led, sort_keys=True)
        LF.run_gap_audit(led, label="pre")
        assert json.dumps(led, sort_keys=True) == before


# --------------------------------------------------------------------------- #
# the ledger save: a blocked episode carries no OBS pointer
# --------------------------------------------------------------------------- #
class TestObsAliasesOnSave:
    @pytest.fixture
    def workspace(self, tmp_path):
        ep_id = "the_test_episode"
        otr_root = tmp_path / "output" / "otr"
        audio_dir = otr_root / "episodes" / ep_id / "audio"
        audio_dir.mkdir(parents=True)
        (otr_root / "obs").mkdir(parents=True)
        return audio_dir / f"{ep_id}_ledger.json"

    def _saved(self, ledger_path, provenance):
        led = _ledger(provenance, _NAMED)
        PE.stamp_publication_eligibility(led)
        assert OTRL.save_ledger_safe(ledger_path, led) is True
        return json.loads(Path(ledger_path).read_text(encoding="utf-8"))

    def test_an_eligible_episode_keeps_its_planned_obs_pointer(self, workspace):
        saved = self._saved(workspace, _CLEARED)
        assert saved["meta"]["paths"]["obs_final"]
        assert saved["meta"]["paths"]["obs_dir"]

    def test_a_not_cleared_episode_still_carries_its_obs_pointers(self, workspace):
        """Operator ruling 2026-10-15: every finished episode is published to
        OBS, so the ledger no longer strips the pointers when the rights
        receipt did not clear -- they tell the truth about where it went."""
        saved = self._saved(workspace, _RESEARCH)
        assert saved["meta"]["paths"]["obs_final"]
        assert saved["meta"]["paths"]["obs_dir"]
        # The receipt itself stays on the ledger as the record.
        assert saved["meta"][PE.PUBLICATION_ELIGIBILITY_META_KEY]["eligible"] is False

    def test_a_published_claim_survives_a_not_cleared_receipt(self, workspace):
        led = _ledger(_RESEARCH, _NAMED)
        claimed = str(
            workspace.parent.parent.parent.parent / "obs" / "the_test_episode.mp4")
        led["meta"]["obs_final_path"] = claimed
        PE.stamp_publication_eligibility(led)
        assert OTRL.save_ledger_safe(workspace, led) is True
        saved = json.loads(workspace.read_text(encoding="utf-8"))
        assert saved["meta"]["obs_final_path"]

    def test_a_ledger_with_no_receipt_is_left_alone(self, workspace):
        """"We cannot tell" is not "we know it is blocked" -- the producer side
        stays permissive and the mux is the one that fails closed."""
        led = _ledger(_CLEARED, _NAMED)
        assert OTRL.save_ledger_safe(workspace, led) is True
        saved = json.loads(workspace.read_text(encoding="utf-8"))
        assert saved["meta"]["paths"]["obs_final"]


# --------------------------------------------------------------------------- #
# the mux: the consumer, the blocked path and the cache key
# --------------------------------------------------------------------------- #
class TestMuxConsumesTheReceipt:
    @pytest.fixture
    def episode(self, tmp_path, monkeypatch):
        ep_id = "the_test_episode"
        episodes_root = tmp_path / "output" / "otr" / "episodes"
        audio_dir = episodes_root / ep_id / "audio"
        audio_dir.mkdir(parents=True)
        (tmp_path / "output" / "otr" / "obs").mkdir(parents=True)
        ledger_path = audio_dir / f"{ep_id}_ledger.json"
        monkeypatch.setattr(MUX, "_episodes_root", lambda: episodes_root)
        monkeypatch.setattr(OTRL, "in_flight_ledger_path", lambda: ledger_path)
        return {
            "ep_id": ep_id,
            "ledger_path": ledger_path,
            "video": str(episodes_root / ep_id / f"{ep_id}_silent.mp4"),
        }

    def _write(self, episode, provenance):
        led = _ledger(provenance, _NAMED, episode_id=episode["ep_id"])
        PE.stamp_publication_eligibility(led)
        assert OTRL.save_ledger_safe(episode["ledger_path"], led) is True
        return led

    def test_a_cleared_episode_is_publishable(self, episode):
        self._write(episode, _CLEARED)
        assert MUX._publication_decision(episode["video"]).publishable is True

    def test_a_research_only_episode_is_withheld(self, episode):
        self._write(episode, _RESEARCH)
        d = MUX._publication_decision(episode["video"])
        assert d.publishable is False
        assert PE.REASON_RIGHTS_RESEARCH_ONLY in d.detail
        # The node owns the "obs_publish BLOCKED" marker; the summary must not
        # carry a second verdict word of its own.
        assert "BLOCKED" not in d.summary()
        assert PE.REASON_RIGHTS_RESEARCH_ONLY in d.summary()

    def test_no_ledger_at_all_fails_closed(self, tmp_path, monkeypatch):
        monkeypatch.setattr(OTRL, "in_flight_ledger_path", lambda: None)
        d = MUX._publication_decision(str(tmp_path / "whatever_silent.mp4"))
        assert d.publishable is False
        assert d.reason == PE.DECISION_NO_RECEIPT

    def test_ep1_does_NOT_answer_for_ep10(self, tmp_path, monkeypatch):
        """A bare prefix test is not an identity test.

        `stem.startswith(episode_id)` says yes for `ep1` against `ep10`'s
        video. Inherited from `_default_out`, where it only misfiled a video;
        here it decides which ledger grants publication, so `ep10` could have
        published under `ep1`'s rights receipt. Found by the agy QA round.
        """
        episodes_root = tmp_path / "output" / "otr" / "episodes"
        audio_dir = episodes_root / "ep1" / "audio"
        audio_dir.mkdir(parents=True)
        (tmp_path / "output" / "otr" / "obs").mkdir(parents=True)
        ledger_path = audio_dir / "ep1_ledger.json"
        led = _ledger(_CLEARED, _NAMED, episode_id="ep1")
        PE.stamp_publication_eligibility(led)
        assert OTRL.save_ledger_safe(ledger_path, led) is True
        monkeypatch.setattr(MUX, "_episodes_root", lambda: episodes_root)
        monkeypatch.setattr(OTRL, "in_flight_ledger_path", lambda: ledger_path)

        # ep1's own video still resolves -- the guard must not be so tight it
        # stops the episode the singleton actually belongs to.
        assert MUX._publication_decision(
            str(episodes_root / "ep1" / "ep1_silent.mp4")).publishable is True
        # ep10's video must NOT pick up ep1's ledger.
        stolen = MUX._publication_decision(
            str(episodes_root / "ep10" / "ep10_silent.mp4"))
        assert stolen.publishable is False
        assert stolen.reason == PE.DECISION_NO_RECEIPT

    def test_the_stem_boundary_rule_directly(self):
        assert MUX._stem_belongs_to_episode("ep1", "ep1") is True
        assert MUX._stem_belongs_to_episode("ep1_silent", "ep1") is True
        assert MUX._stem_belongs_to_episode(
            "ep1_silent_procgen_blended_captioned_with_credits", "ep1") is True
        assert MUX._stem_belongs_to_episode("ep10", "ep1") is False
        assert MUX._stem_belongs_to_episode("ep10_silent", "ep1") is False
        assert MUX._stem_belongs_to_episode("", "ep1") is False
        assert MUX._stem_belongs_to_episode("ep1", "") is False

    def test_a_STALE_singleton_from_another_episode_fails_closed(self, episode):
        """The in-flight ledger belongs to `the_test_episode`; this video does
        not. Gating tonight's episode on last night's verdict is the exact
        failure the stem-prefix check exists to prevent."""
        self._write(episode, _CLEARED)
        d = MUX._publication_decision("a_completely_different_episode_silent.mp4")
        assert d.publishable is False
        assert d.reason == PE.DECISION_NO_RECEIPT


class TestMuxStampAndCacheKey:
    @pytest.fixture
    def episode(self, tmp_path, monkeypatch):
        ep_id = "the_test_episode"
        episodes_root = tmp_path / "output" / "otr" / "episodes"
        audio_dir = episodes_root / ep_id / "audio"
        audio_dir.mkdir(parents=True)
        (tmp_path / "output" / "otr" / "obs").mkdir(parents=True)
        ledger_path = audio_dir / f"{ep_id}_ledger.json"
        monkeypatch.setattr(MUX, "_episodes_root", lambda: episodes_root)
        monkeypatch.setattr(OTRL, "in_flight_ledger_path", lambda: ledger_path)
        return {
            "ep_id": ep_id,
            "ledger_path": ledger_path,
            "video": str(episodes_root / ep_id / f"{ep_id}_silent.mp4"),
            "final": str(episodes_root / ep_id / f"{ep_id}_silent_final.mp4"),
            "audio": str(audio_dir / f"{ep_id}_master.wav"),
        }

    def _write(self, episode, provenance):
        led = _ledger(provenance, _NAMED, episode_id=episode["ep_id"])
        PE.stamp_publication_eligibility(led)
        assert OTRL.save_ledger_safe(episode["ledger_path"], led) is True

    def test_a_not_cleared_episode_stamps_its_obs_pointer_like_any_other(self, episode):
        """2026-10-15: a receipt that did not clear no longer withholds the
        copy, so the terminal stamp records where it was published."""
        self._write(episode, _RESEARCH)
        obs = str(episode["ledger_path"].parents[3] / "obs" / "the_test_episode.mp4")
        Path(obs).write_bytes(b"published")
        line = MUX.OTRMasterAudioMux()._stamp_terminal_paths(
            episode["final"], obs, episode["audio"],
            MUX._episode_stem(episode["video"]))
        saved = json.loads(episode["ledger_path"].read_text(encoding="utf-8"))
        assert "obs_final_path ->" in line
        assert saved["final_video_path"] == f"otr/episodes/{episode['ep_id']}/{Path(episode['final']).name}"
        assert saved["final_audio_path"] == f"otr/episodes/{episode['ep_id']}/audio/{Path(episode['audio']).name}"
        assert saved["meta"]["obs_final_path"] == "otr/obs/the_test_episode.mp4"

    def test_a_published_episode_stamps_the_obs_pointer(self, episode):
        self._write(episode, _CLEARED)
        obs = str(episode["ledger_path"].parents[3] / "obs" / "the_test_episode.mp4")
        Path(obs).write_bytes(b"published")
        MUX.OTRMasterAudioMux()._stamp_terminal_paths(
            episode["final"], obs, episode["audio"],
            MUX._episode_stem(episode["video"]))
        saved = json.loads(episode["ledger_path"].read_text(encoding="utf-8"))
        assert saved["meta"]["obs_final_path"]

    def test_IDENTICAL_INPUTS_WITH_CHANGED_ELIGIBILITY_BUST_THE_CACHE(self, episode):
        """The D5a acceptance assertion, stated as code.

        A cached node does not execute, and a mux that does not execute cannot
        withhold anything -- the receipt would say blocked while the previous
        run's published output stood in for it. The old key hashed only
        `clip_manifest_json`, a RETIRED connector that feeds nothing, so these
        two runs were indistinguishable."""
        kwargs = {"silent_video_path": episode["video"], "clip_manifest_json": "{}"}
        self._write(episode, _CLEARED)
        cleared_key = MUX.OTRMasterAudioMux.IS_CHANGED(**kwargs)
        self._write(episode, _RESEARCH)
        blocked_key = MUX.OTRMasterAudioMux.IS_CHANGED(**kwargs)
        assert cleared_key != blocked_key

    def test_the_cache_key_is_stable_when_nothing_changed(self, episode):
        kwargs = {"silent_video_path": episode["video"], "clip_manifest_json": "{}"}
        self._write(episode, _CLEARED)
        assert (MUX.OTRMasterAudioMux.IS_CHANGED(**kwargs)
                == MUX.OTRMasterAudioMux.IS_CHANGED(**kwargs))

    def test_two_different_episodes_never_share_a_cache_entry(self, episode):
        """Episode identity was absent from the old key entirely."""
        self._write(episode, _CLEARED)
        mine = MUX.OTRMasterAudioMux.IS_CHANGED(
            silent_video_path=episode["video"], clip_manifest_json="{}")
        theirs = MUX.OTRMasterAudioMux.IS_CHANGED(
            silent_video_path="somebody_elses_episode_silent.mp4",
            clip_manifest_json="{}")
        assert mine != theirs

    def test_the_cache_key_is_a_reproducible_hex_digest(self, episode):
        self._write(episode, _CLEARED)
        key = MUX.OTRMasterAudioMux.IS_CHANGED(
            silent_video_path=episode["video"], clip_manifest_json="{}")
        assert isinstance(key, str) and len(key) == 64
        int(key, 16)

    def _run_mux(self, episode, monkeypatch):
        """Drive the real ``mux()`` with the ffmpeg work stubbed out.

        Only ``mux_master_audio`` is replaced -- the branch under test, the
        stamping and the report are all the shipped code. ``_publish_to_obs``
        is instrumented rather than stubbed to nothing, so "was the copy made"
        is answered by observation instead of by inference from a log string.
        """
        published = []
        monkeypatch.setattr(
            MUX, "mux_master_audio",
            lambda *a, **k: (episode["final"], ["mux gate OK"]),
        )
        monkeypatch.setattr(
            MUX.OTRMasterAudioMux, "_publish_to_obs",
            lambda self, final: published.append(final) or "obs/copy.mp4",
        )
        # mux() returns ComfyUI's {"ui": ..., "result": ...} envelope since
        # 2026-09-13, so the canvas can show a poster frame. The delivery
        # contract these tests are about is unchanged, inside "result".
        path, report = MUX.OTRMasterAudioMux().mux(
            episode["video"], episode["audio"])["result"]
        return path, report, published

    def test_an_episode_whose_rights_did_not_clear_is_published_and_says_so(
            self, episode, monkeypatch):
        """Operator ruling 2026-10-15, which reverses the D5a acceptance
        assertion this test used to be: every finished episode reaches otr/obs
        regardless of rights. The receipt is advisory -- it is reported, in the
        report line and the log, and never withholds the copy."""
        self._write(episode, _RESEARCH)
        path, report, published = self._run_mux(episode, monkeypatch)
        assert path == episode["final"]
        assert published == [episode["final"]]
        assert "obs_publish OK" in report
        assert "rights receipt did not clear" in report
        assert "BLOCKED" not in report
        saved = json.loads(episode["ledger_path"].read_text(encoding="utf-8"))
        assert saved["final_video_path"] == f"otr/episodes/{episode['ep_id']}/{Path(episode['final']).name}"

    def test_output_path_into_obs_is_honoured_when_rights_did_not_clear(
            self, episode, monkeypatch, tmp_path):
        """Operator ruling 2026-10-15: obs is where every finished episode
        goes, so the old refusal of an `output_path` inside obs on a blocked
        episode is gone. `output_path` keeps its plain meaning."""
        self._write(episode, _RESEARCH)
        obs_dir = tmp_path / "output" / "otr" / "obs"
        monkeypatch.setattr(MUX, "_obs_dir", lambda: obs_dir)
        seen = _record_mux_destination(monkeypatch)
        monkeypatch.setattr(
            MUX.OTRMasterAudioMux, "_publish_to_obs",
            lambda self, final: "obs/copy.mp4",
        )
        chosen = str(obs_dir / "operator_final.mp4")
        path, report = MUX.OTRMasterAudioMux().mux(
            episode["video"], episode["audio"], output_path=chosen)["result"]  # {"ui", "result"} envelope since 2026-09-13
        assert seen["out"] == chosen and path == chosen
        assert "obs_publish OK" in report

    @pytest.mark.parametrize("variant", [
        "exact", "upper", "mixed", "trailing_sep", "the_dir_itself", "dotdot",
    ])
    def test_obs_containment_holds_across_windows_path_spellings(
            self, tmp_path, monkeypatch, variant):
        """Raised as a case-folding miss; REFUTED by measurement, now pinned.

        The claim was that `Path.resolve()` preserves input casing for
        components that do not exist on disk, so an UPPERCASED `output_path`
        would slip past containment. It does preserve the casing -- but
        `PureWindowsPath` comparison is case-INSENSITIVE, so `==` and
        `in .parents` both still match. Pinned rather than argued so the next
        reviewer sees a test instead of a comment, and so a future pathlib
        change cannot quietly open the hole.
        """
        obs = tmp_path / "output" / "otr" / "obs"
        obs.mkdir(parents=True)
        monkeypatch.setattr(MUX, "_obs_dir", lambda: obs)
        target = {
            "exact": str(obs / "ep_final.mp4"),
            "upper": str(obs).upper() + "\\ep_final.mp4",
            "mixed": str(tmp_path) + "\\OutPut\\OtR\\ObS\\ep_final.mp4",
            "trailing_sep": str(obs) + "\\",
            "the_dir_itself": str(obs),
            "dotdot": str(obs / ".." / "obs" / "ep_final.mp4"),
        }[variant]
        assert MUX._is_inside_obs_dir(target) is True

    @pytest.mark.parametrize("sibling", ["episodes", "obs_backup", "obsidian"])
    def test_an_obs_LOOKALIKE_sibling_is_not_inside_obs(
            self, tmp_path, monkeypatch, sibling):
        """Containment must not become its own prefix bug -- `obs_backup`
        starts with `obs`, and this is the same class of mistake as `ep1`
        matching `ep10`."""
        obs = tmp_path / "output" / "otr" / "obs"
        obs.mkdir(parents=True)
        monkeypatch.setattr(MUX, "_obs_dir", lambda: obs)
        assert MUX._is_inside_obs_dir(
            str(tmp_path / "output" / "otr" / sibling / "ep.mp4")) is False

    def test_output_path_is_HONOURED_when_the_episode_may_publish(
            self, episode, monkeypatch, tmp_path):
        """The other half: the refusal above is scoped to obs on a BLOCKED
        episode, and must not quietly start ignoring the operator's path."""
        self._write(episode, _CLEARED)
        monkeypatch.setattr(MUX, "_obs_dir", lambda: tmp_path / "obs")
        seen = _record_mux_destination(monkeypatch)
        monkeypatch.setattr(
            MUX.OTRMasterAudioMux, "_publish_to_obs",
            lambda self, final: "obs/copy.mp4",
        )
        chosen = str(tmp_path / "elsewhere" / "operator_choice.mp4")
        path, _ = MUX.OTRMasterAudioMux().mux(
            episode["video"], episode["audio"], output_path=chosen)["result"]  # {"ui", "result"} envelope since 2026-09-13
        assert seen["out"] == chosen
        assert path == chosen

    def test_an_ELIGIBLE_episode_publishes(self, episode, monkeypatch):
        """The other half. Without this, "nothing published" would pass for
        both answers and the test above would prove nothing."""
        self._write(episode, _CLEARED)
        path, report, published = self._run_mux(episode, monkeypatch)
        assert path == episode["final"]
        assert published == [episode["final"]]
        assert "obs_publish OK" in report


class TestTheReceiptSurvivesTheEpisodeRename:
    """The live regression, 2026-08-15, and the most expensive kind: my own
    guard withholding correct episodes.

    The freeze stamps the publication verdict while the episode is still
    `pending_<ts>`; the cascade then renames it to its real slug. The mux
    compared the receipt's episode id against the live ledger's, saw
    `pending_...` vs `signal_lost_...`, read it as a STALE SINGLETON and
    withheld the OBS copy. On EVERY episode, because every episode is renamed.
    Two finished, correct episodes stayed unpublished with their archival
    finals on disk.

    `rename_episode` already owns rebasing every episode-local durable pointer;
    the receipt was simply not on the list. It re-decides nothing -- the verdict
    and reasons are untouched, only the name it files itself under moves.
    """

    def _ledger_obj(self, tmp_path, ep_id):
        from nodes import production_ledger as PL
        audio = tmp_path / "output" / "otr" / "episodes" / ep_id / "audio"
        audio.mkdir(parents=True)
        led = PL.Ledger(episode_id=ep_id, out_dir=str(audio))
        led.data.setdefault("meta", {})["source_bank"] = "public_domain"
        led.data["meta"]["source_meta"] = dict(_NAMED)
        led.data["meta"]["provenance"] = dict(_CLEARED)
        PE.stamp_publication_eligibility(led.data)
        return led

    def test_the_receipt_follows_the_episode_to_its_new_name(self, tmp_path):
        led = self._ledger_obj(tmp_path, "pending_20260815_115325")
        receipt = led.data["meta"][PE.PUBLICATION_ELIGIBILITY_META_KEY]
        assert receipt["episode_id"] == "pending_20260815_115325"
        led._rebase_publication_eligibility("signal_lost_the_real_slug")
        assert receipt["episode_id"] == "signal_lost_the_real_slug"
        # and the VERDICT is untouched -- the rename moves a name, not a right
        assert receipt["eligible"] is True
        assert receipt["reasons"] == [
            PE.REASON_RIGHTS_CLEARED, PE.REASON_IDENTITY_COMPLETE]

    def test_a_renamed_episode_is_PUBLISHABLE_again(self, tmp_path):
        led = self._ledger_obj(tmp_path, "pending_20260815_115325")
        led.data["episode_id"] = "signal_lost_the_real_slug"
        before = PE.decide_from_meta(
            led.data["meta"], expected_episode_id="signal_lost_the_real_slug")
        assert before.publishable is False   # the shipped regression
        assert before.reason == PE.DECISION_EPISODE_MISMATCH
        led._rebase_publication_eligibility("signal_lost_the_real_slug")
        after = PE.decide_from_meta(
            led.data["meta"], expected_episode_id="signal_lost_the_real_slug")
        assert after.publishable is True

    def test_a_ledger_with_no_receipt_rebases_harmlessly(self, tmp_path):
        led = self._ledger_obj(tmp_path, "pending_1")
        led.data["meta"].pop(PE.PUBLICATION_ELIGIBILITY_META_KEY)
        led._rebase_publication_eligibility("whatever")   # must not raise
