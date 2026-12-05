"""otr_check -- the client source-bank checker (independent source banks v1, wave 4).

    otr_check.py bank <path> [--activate] [--json]
    otr_check.py bank --all [--json]

`--activate` is the CONSENT ACT: it is the moment a client's bundle becomes
something boot will admit. It validates the bundle's authored bytes and every
admission contract boot enforces, checks the recorded fixtures, and only then
publishes a content-addressed snapshot plus `.otr_receipt.json`. Source banks
are data only: nothing in a bundle is imported or executed, here or at boot.

This file owns the CLI -- argument parsing, exit codes, and the sentences a
client reads. It owns NO format: every digest, receipt, snapshot-name and
quarantine decision comes from `nodes/_otr_user_banks.py`, and every bank-row
judgement comes from the one routing authority via `shipped_bank_seed()`. A
second copy of either is a second thing that can drift from what boot actually
enforces.

Exit codes: 0 the bank is activated (or already was); 1 the bundle was
REFUSED, with a named issue; 2 the checker itself could not run.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from nodes import _otr_story_routing as _routing  # noqa: E402
from nodes import _otr_user_banks as _ub  # noqa: E402

EXIT_OK = 0
EXIT_REFUSED = 1
EXIT_USAGE = 2


class _FixtureRefusal(Exception):
    """A named, client-actionable refusal of one recorded fixture."""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


def _check_fixtures(fixtures_dir: Path) -> int:
    """Validate recorded fetch payloads with the runtime's OWN validator.

    `fixtures/` is optional. When it is present, every JSON in it is a recorded
    fetch payload and is judged by `normalize_fetch_result` -- the same
    function that judges every live fetch result at run time. Checking
    fixtures with a checker-local copy of the envelope rules would let a
    fixture pass here and fail at run time, which is the one thing activation
    exists to prevent."""
    from nodes import _otr_source_payload as _osp

    if not fixtures_dir.is_dir():
        return 0
    count = 0
    for path in sorted(fixtures_dir.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise _FixtureRefusal(
                "bad_fixture",
                f"fixtures/{path.name} is not readable UTF-8 JSON: {exc}")
        try:
            _osp.normalize_fetch_result(data, f"fixtures/{path.name}")
        except Exception as exc:
            raise _FixtureRefusal(
                "bad_fixture",
                f"fixtures/{path.name} is not a valid fetch payload "
                f"({type(exc).__name__}: {exc})")
        count += 1
    return count


# ---------------------------------------------------------------------------
# the `bank` command
# ---------------------------------------------------------------------------


def _refused(bundle_root: Path, code: str, detail: str, bank_id: str) -> dict:
    return {"bank_id": bank_id, "path": str(bundle_root), "status": _ub.BROKEN,
            "code": code, "detail": detail, "activated": False}


def _contract_refusal(pre) -> "dict | None":
    """Run the admission contracts `discover` does NOT run, or None.

    `_admit_user_banks` validates a bundle's story packs and cross-references
    AFTER discovery. Skipping them here is how a checker publishes a receipt
    for a bank that quarantines at boot -- so this runs before any write, under
    boot's own stable code."""
    try:
        _routing.validate_client_bundle_contract(_ub.preflight_bundle_record(pre))
    except Exception as exc:
        return _refused(pre.root, "bad_bundle_contract",
                        f"{type(exc).__name__}: {exc}", pre.bank_id)
    return None


def _inspect(bundle_root: Path, *, base: "Path | None") -> dict:
    """What boot would say about this bundle, without writing anything.

    Consent has a direction: describing a bundle is not the same act as
    activating it. Only `--activate` writes a snapshot and a receipt."""
    parse_row, shipped_ids = _routing.shipped_bank_seed()
    pre = _ub.preflight_bundle(bundle_root, parse_row=parse_row,
                               protected_ids=shipped_ids, base=base)
    if not pre.ok:
        return _refused(bundle_root, pre.issue.code, pre.issue.detail,
                        pre.issue.bank_id)
    contract = _contract_refusal(pre)
    if contract is not None:
        return contract
    status, detail = _ub.activation_status(bundle_root, base=base)
    return {"bank_id": pre.bank_id, "path": str(bundle_root), "status": status,
            "code": "", "detail": detail, "digest": pre.digest,
            "activated": status == _ub.ACTIVATED}


def _activate(bundle_root: Path, *, base: "Path | None") -> dict:
    """Validate -> check fixtures -> publish -> PROVE. The last step is not
    ceremony.

    Activation reports success only when a fresh `activation_status` says
    ACTIVATED, i.e. when the same conditions boot enforces are satisfied by
    what we just wrote. Anything less is a checker that congratulates itself.
    A bundle that changes while it is being copied is caught by
    `write_activation`, which hashes the snapshot copy against the validated
    digest before publishing it."""
    parse_row, shipped_ids = _routing.shipped_bank_seed()
    pre = _ub.preflight_bundle(bundle_root, parse_row=parse_row,
                               protected_ids=shipped_ids, base=base)
    if not pre.ok:
        return _refused(bundle_root, pre.issue.code, pre.issue.detail,
                        pre.issue.bank_id)
    contract = _contract_refusal(pre)
    if contract is not None:
        return contract
    try:
        fixtures = _check_fixtures(pre.fixtures_dir)
    except _FixtureRefusal as exc:
        return _refused(bundle_root, exc.code, exc.detail, pre.bank_id)
    receipt = _ub.write_activation(bundle_root, digest=pre.digest, base=base)
    status, detail = _ub.activation_status(bundle_root, base=base)
    return {"bank_id": pre.bank_id, "path": str(bundle_root), "status": status,
            "code": "" if status == _ub.ACTIVATED else "activation_unproven",
            "detail": detail, "digest": pre.digest,
            "snapshot": receipt["snapshot"],
            "fixtures": fixtures,
            "activated": status == _ub.ACTIVATED}


def _render(report: dict) -> str:
    """One bundle, one human paragraph. The code is always visible: it is the
    stable handle a client quotes when they ask for help."""
    head = f"{report['bank_id']}: {report['status']}"
    if report.get("code"):
        head += f" ({report['code']})"
    lines = [head, f"  path      {report['path']}"]
    if report.get("detail"):
        lines.append(f"  detail    {report['detail']}")
    if report.get("snapshot"):
        lines.append(f"  snapshot  {report['snapshot']}")
    if report.get("fixtures"):
        lines.append(f"  fixtures  {report['fixtures']} recorded payload(s) "
                     f"validated")
    return "\n".join(lines)


def _emit(reports: "list[dict]", as_json: bool) -> None:
    if as_json:
        print(json.dumps(reports, indent=2, sort_keys=True))
        return
    print("\n\n".join(_render(report) for report in reports))


def _cmd_bank(args) -> int:
    base = Path(args.base) if args.base else None
    if args.all:
        if args.activate:
            print("otr_check: --all never activates; consent is per bundle. "
                  "Activate each bank by path.", file=sys.stderr)
            return EXIT_USAGE
        banks_root = _ub.user_banks_root(base)
        if not banks_root.is_dir():
            _emit([], args.as_json)
            print(f"otr_check: no client banks ({banks_root} does not exist)",
                  file=sys.stderr)
            return EXIT_OK
        roots = [p for p in sorted(banks_root.iterdir()) if p.is_dir()]
        reports = [_inspect(root, base=base) for root in roots]
        _emit(reports, args.as_json)
        return EXIT_OK if all(r["activated"] for r in reports) else EXIT_REFUSED
    if not args.path:
        print("otr_check: bank needs a path, or --all", file=sys.stderr)
        return EXIT_USAGE
    bundle_root = Path(args.path).expanduser()
    if args.activate:
        report = _activate(bundle_root, base=base)
    else:
        report = _inspect(bundle_root, base=base)
    _emit([report], args.as_json)
    return EXIT_OK if report["activated"] else EXIT_REFUSED


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="otr_check",
        description="Validate and activate a client-authored OTR source bank.")
    sub = ap.add_subparsers(dest="command", required=True)

    bank = sub.add_parser(
        "bank", help="validate, activate, or report a client source bank")
    bank.add_argument("path", nargs="?",
                      help="the bundle directory under user_packs/source_banks")
    bank.add_argument("--all", action="store_true",
                      help="report every client bank (never activates)")
    bank.add_argument("--activate", action="store_true",
                      help="validate the bundle and publish snapshot + receipt")
    bank.add_argument("--json", action="store_true", dest="as_json",
                      help="machine-readable report")
    # Test hook: point the checker at a throwaway user_packs tree.
    bank.add_argument("--base", default=None, help=argparse.SUPPRESS)
    return ap


def main(argv: "list[str] | None" = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return _cmd_bank(args)
    except _ub.UserBankActivationError as exc:
        # The publish itself failed. Loud, named, and NOT reported as success --
        # the bundle stays UNCHECKED, which is the honest state.
        print(f"otr_check: {exc}", file=sys.stderr)
        return EXIT_USAGE


if __name__ == "__main__":
    sys.exit(main())
