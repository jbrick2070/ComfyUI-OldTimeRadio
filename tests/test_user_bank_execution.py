"""What a client source bank may execute: shipped entry points, and nothing else.

Client banks are data only. The laws under test:

  * no module that discovers, routes or resolves a source bank can import a
    file -- no `exec_module`, no `spec_from_file_location`, no `importlib`;
  * a client row reuses a REGISTERED shipped fetcher / interpreter and resolves
    exactly the way a shipped row does;
  * the retired "self" lane is not a registered entry point, so a row naming
    it is refused at the registry sweep (and, for a client bundle, earlier, at
    discovery -- see test_user_bank_bundles / test_user_bank_admission);
  * the resolvers take no owner bundle: there is no bundle code to hand them.
"""
from __future__ import annotations

import ast
import dataclasses
import inspect
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nodes import _otr_source_payload as osp
from nodes import _otr_story_routing as ROUTING


REPO = Path(__file__).resolve().parents[1]
CLIENT_ID = "client_reuser"
RETIRED_SELF_LANE = "self"

# Every module on the path from a bank folder to a resolved entry point.
SOURCE_BANK_MODULES = (
    "nodes/_otr_user_banks.py",
    "nodes/_otr_story_routing.py",
    "nodes/_otr_source_payload.py",
    "scripts/otr_check.py",
)


class _Row:
    """Duck-typed bank row -- resolution reads three attributes, nothing more."""

    def __init__(self, bank_id=CLIENT_ID, *, fetcher="", interpreter=""):
        self.source_bank_id = bank_id
        self.fetcher = fetcher
        self.interpreter = interpreter


# -- (a) no source-bank module can load a file as code -----------------------

@pytest.mark.parametrize("relpath", SOURCE_BANK_MODULES)
def test_no_source_bank_module_loads_code_from_a_file(relpath):
    tree = ast.parse((REPO / relpath).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            assert node.attr not in {"exec_module", "spec_from_file_location",
                                     "module_from_spec"}, (relpath, node.attr)
        if isinstance(node, ast.Name):
            assert node.id not in {"exec", "eval"}, (relpath, node.id)
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = ([alias.name for alias in node.names]
                     if isinstance(node, ast.Import) else [node.module or ""])
            assert not any(name.startswith("importlib") for name in names), (
                relpath, names)


# -- (b) the shipped registries are the whole menu ---------------------------

def test_shipped_registry_ids_are_unchanged():
    assert osp.registered_fetcher_ids() == frozenset({
        "science_rss", "media_archive_rss", "public_domain_source",
        "shakespeare_folger"})
    assert osp.registered_interpreter_ids() == frozenset({
        "news_interpreter", "media_archive_interpreter",
        "public_domain_interpreter", "shakespeare_interpreter"})


def test_the_retired_self_lane_is_not_a_registered_entry_point():
    assert RETIRED_SELF_LANE not in osp.registered_fetcher_ids()
    assert RETIRED_SELF_LANE not in osp.registered_interpreter_ids()


def test_resolvers_take_no_owner_bundle():
    for resolver in (osp.resolve_fetcher, osp.resolve_interpreter):
        assert list(inspect.signature(resolver).parameters) == ["bank"]


# -- (c) resolution ------------------------------------------------------------

def test_a_client_bank_reuses_a_shipped_entry_point():
    reuser = _Row(fetcher="science_rss", interpreter="news_interpreter")
    assert osp.resolve_fetcher(reuser).seed_source == "rss_fetch"
    assert callable(osp.resolve_interpreter(reuser))


def test_a_self_row_fails_resolution_as_an_unregistered_id():
    """Defense in depth: discovery refuses these long before resolution, but a
    synthetic caller still meets the router's own loud error."""
    row = _Row(fetcher=RETIRED_SELF_LANE, interpreter=RETIRED_SELF_LANE)
    with pytest.raises(osp.UnknownFetcherError):
        osp.resolve_fetcher(row)
    with pytest.raises(osp.UnknownInterpreterError):
        osp.resolve_interpreter(row)


def test_empty_ids_still_fail_with_the_contract_missing_error():
    blank = _Row()
    with pytest.raises(osp.SourceContractMissingError):
        osp.resolve_fetcher(blank)
    with pytest.raises(osp.SourceContractMissingError):
        osp.resolve_interpreter(blank)


def test_shipped_bank_resolution_is_unaffected():
    shipped = _Row("scifi_news_pro", fetcher="science_rss",
                   interpreter="news_interpreter")
    assert osp.resolve_fetcher(shipped).seed_source == "rss_fetch"
    assert callable(osp.resolve_interpreter(shipped))
    unknown = _Row("scifi_news_pro", fetcher="not_a_fetcher")
    with pytest.raises(osp.UnknownFetcherError):
        osp.resolve_fetcher(unknown)


# -- (d) the registry sweep holds every row to the shipped menu --------------
#
# Driven against the REAL registry rows and packs.

@pytest.fixture
def live_registry():
    ROUTING._clear_caches()
    reg = ROUTING._ensure_loaded()
    yield reg
    ROUTING._clear_caches()


@pytest.mark.parametrize("lane", ["fetcher", "interpreter"])
def test_a_row_declaring_self_is_an_unregistered_id(live_registry, lane):
    row = dataclasses.replace(live_registry.banks["media_archive"],
                              **{lane: RETIRED_SELF_LANE})
    with pytest.raises(ROUTING.RegistryValidationError) as err:
        ROUTING._crossref_bank(row, live_registry.pipelines,
                               live_registry.pack_dirs,
                               origin="client bundle probe")
    assert "is not registered" in str(err.value)


def test_a_client_row_cannot_invent_an_unregistered_id(live_registry):
    row = dataclasses.replace(live_registry.banks["media_archive"],
                              fetcher="my_own_special_fetcher")
    with pytest.raises(ROUTING.RegistryValidationError):
        ROUTING._crossref_bank(row, live_registry.pipelines,
                               live_registry.pack_dirs,
                               origin="client bundle probe")


# -- (e) the writer resolves without an owner --------------------------------

def test_writer_resolves_both_lanes_without_an_owner():
    """Drift guard: no call site still threads a bundle into resolution."""
    seen = {}
    for name_of_file in ("OTR_LedgerScriptWriter.py", "_otr_writer_inputs.py",
                         "_otr_verbatim_lane.py"):
        tree = ast.parse((REPO / "nodes" / name_of_file).read_text(
            encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else None
            if name in ("resolve_fetcher", "resolve_interpreter"):
                seen.setdefault(name, []).append(
                    {kw.arg for kw in node.keywords})
    assert set(seen) == {"resolve_fetcher", "resolve_interpreter"}, seen
    for name, calls in seen.items():
        for kwargs in calls:
            assert "owner" not in kwargs, name
