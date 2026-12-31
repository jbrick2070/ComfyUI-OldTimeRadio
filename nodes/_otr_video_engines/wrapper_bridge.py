"""Shared ComfyUI wrapper-node bridge for the in-process video motion engines.

The in-process motion engines (humo / ltx_8gb / ltx25) render by driving the
installed ComfyUI wrapper NODE CLASSES directly (no GraphBuilder, no HTTP server,
V invariant): resolve the node class out of ComfyUI's ``NODE_CLASS_MAPPINGS``,
execute a small DECLARATIVE node graph in dependency order, pull the decoded
IMAGE batch, and encode it to the platform's ALWAYS-SILENT bt709 / yuv420p MP4
(V-1: only OTR_MasterAudioMux ever adds audio; the terminal mux is -c:a copy).
This module factors those mechanics so each adapter file stays a thin declarative
spec and every mechanic is unit-tested ONCE on the CPU box.

CPU-testable here (tests/test_video_wrapper_bridge.py):
  * resolve_node_class / resolve_graph_classes -- pure NODE_CLASS_MAPPINGS lookup
    by ordered candidate names; NAMED fail-closed (WrapperNodeMissing) when absent;
  * run_graph -- a generic declarative executor (topo-order instantiate + call
    FUNCTION + wire tuple outputs by slot), driven with fake node classes;
  * quantize_frames_4n1 -- the Wan 2.1 VAE 4n+1 latent rule (legacy-proven);
  * images_to_uint8 -- a ComfyUI IMAGE batch (B,H,W,C float 0..1) -> uint8 frames;
  * ffmpeg_silent_mp4_cmd / ffmpeg_still_motion_cmd / ffmpeg_lavfi_floor_cmd --
    the exact ffmpeg arg lists for the silent bt709 / yuv420p clip contract.

The GPU / ffmpeg leaves (encode_frames_to_silent_mp4, run_ffmpeg, run_graph over
real wrapper nodes) need ffmpeg / torch on the box; the arg + topo mechanics
around them are proven on CPU. Cold-import clean (V-12): module scope imports only
the stdlib; numpy / torch / the ComfyUI ``nodes`` registry / folder_paths are
imported LAZILY inside the functions that need them. UTF-8, no BOM, ASCII-only.
"""
from __future__ import annotations

import json
import logging
import os
import shutil

try:
    from .._otr_shared import env as otr_env
except ImportError:  # pragma: no cover -- flat test imports
    from _otr_shared import env as otr_env  # type: ignore
try:
    from .._otr_shared import proc as otr_proc
except ImportError:  # pragma: no cover -- flat test imports
    from _otr_shared import proc as otr_proc  # type: ignore

_LOG = logging.getLogger("OTR.video.wrapper_bridge")

#: The CanonicalClip pixel/colour contract the engines' canonicalize() emits.
PIX_FMT = "yuv420p"
COLOR_PRIMARIES = "bt709"


class WrapperNodeMissing(RuntimeError):
    """A required ComfyUI wrapper node class is not installed / registered.

    Raised fail-closed and NAMED. It ESCALATES: the selected engine is the one
    that renders, and a missing wrapper node stops that beat by name rather
    than sliding down a chain."""


class GraphExecutionError(RuntimeError):
    """A declarative node graph could not be executed (bad spec, a missing class,
    a cycle, or a node raising). Always NAMED; never a silent failure."""


# --------------------------------------------------------------------------- #
# Node-class resolution (pure; ComfyUI NODE_CLASS_MAPPINGS lookup)
# --------------------------------------------------------------------------- #
def node_class_mappings(mapping=None):
    """Return the ComfyUI NODE_CLASS_MAPPINGS (lazy import) or an injected map.

    Importing ``nodes`` reaches ComfyUI's node registry, not a heavy lib; it is
    imported LAZILY (never at module scope) so the cold-import invariant (V-12)
    holds. A missing registry (the headless CPU box / pytest) returns an empty
    dict, so resolution fails closed with a NAMED WrapperNodeMissing rather than
    an ImportError leaking out."""
    if mapping is not None:
        return mapping
    try:
        import nodes as _comfy_nodes  # ComfyUI's node registry module (lazy)
        return getattr(_comfy_nodes, "NODE_CLASS_MAPPINGS", {}) or {}
    except Exception:  # noqa: BLE001 -- absent registry -> fail closed downstream
        return {}


#: Class-name prefix -> the ComfyUI node pack that provides it.
#: WHY THIS EXISTS: the missing-class error named `ADE_AnimateDiffLoaderGen1`
#: and told the operator to "install the wrapper", which is only actionable if
#: they already know which pack that is. The haunted lane needs
#: ComfyUI-AnimateDiff-Evolved and that requirement was documented NOWHERE --
#: not README, not requirements.txt, not pyproject.toml, and it cannot go in
#: either of the latter two because a ComfyUI node pack is not a pip dist.
#: It was found only because the 4060 had git-cloned the pack by hand while
#: assembling the lane, so the PROVEN path and the DOCUMENTED path had quietly
#: diverged (PBUG-20260829-09). Naming the pack in the error is the cheapest
#: place to close that gap: it reaches the user who never reads the README.
_PACK_FOR_PREFIX = (
    ("ADE_", "ComfyUI-AnimateDiff-Evolved",
     "https://github.com/Kosinkadink/ComfyUI-AnimateDiff-Evolved"),
    ("VHS_", "ComfyUI-VideoHelperSuite",
     "https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite"),
)


def _pack_hint(names) -> str:
    """Name the PACK behind a missing class, so the error is actionable."""
    packs = {}
    for name in names:
        for prefix, pack, url in _PACK_FOR_PREFIX:
            if isinstance(name, str) and name.startswith(prefix):
                packs[pack] = url
    if not packs:
        return ""
    return " -- provided by %s; install it into ComfyUI/custom_nodes and restart" % (
        ", ".join("%s (%s)" % (pack, url) for pack, url in sorted(packs.items())))


def resolve_node_class(candidates, mapping=None):
    """Return the first installed node class among ``candidates`` (ordered names).

    ``candidates`` is a str or an ordered iterable of registered class names; the
    first present in NODE_CLASS_MAPPINGS wins (an engine can prefer a wrapper node
    but accept a core fallback). Raises WrapperNodeMissing (NAMED; lists what it
    looked for) when none is installed -- the fail-closed path the engine fallback
    chain consumes."""
    if isinstance(candidates, str):
        candidates = (candidates,)
    names = [c for c in candidates if c]
    m = node_class_mappings(mapping)
    for name in names:
        if name in m:
            return m[name]
    raise WrapperNodeMissing(
        "none of the ComfyUI node classes %r are installed (install the wrapper "
        "+ restart ComfyUI); %d node classes registered%s"
        % (names, len(m), _pack_hint(names)))


def resolve_graph_classes(specs, mapping=None):
    """Resolve a dict ``{node_id: candidates}`` -> ``{node_id: class}``.

    Aggregates EVERY missing node into ONE NAMED error so the operator sees the
    full install list at once, not one-at-a-time."""
    m = node_class_mappings(mapping)
    out, missing = {}, []
    for node_id, candidates in specs.items():
        if isinstance(candidates, str):
            candidates = (candidates,)
        hit = next((c for c in candidates if c and c in m), None)
        if hit is None:
            missing.append("%s=%r" % (node_id, [c for c in candidates if c]))
        else:
            out[node_id] = m[hit]
    if missing:
        every_name = [c for cands in specs.values()
                      for c in ((cands,) if isinstance(cands, str) else cands) if c]
        raise WrapperNodeMissing(
            "missing ComfyUI node classes for: %s (install the wrapper + restart "
            "ComfyUI)%s" % ("; ".join(sorted(missing)), _pack_hint(every_name)))
    return out


# --------------------------------------------------------------------------- #
# Generic declarative node-graph executor (ComfyUI's execution model, in-process)
# --------------------------------------------------------------------------- #
class Wire(tuple):
    """An edge in a declarative graph: the ``slot``-th output of node ``src``.

    A 2-tuple subclass so a graph spec stays plain data and a Wire is trivially
    distinguishable from a literal input value (it is checked BEFORE a generic
    tuple everywhere below)."""

    __slots__ = ()

    def __new__(cls, src, slot=0):
        return super().__new__(cls, (src, int(slot)))

    @property
    def src(self):
        return self[0]

    @property
    def slot(self):
        return self[1]


def _iter_wires(val):
    """Yield every Wire reachable inside an input value (recursing list/tuple/
    dict containers). A Wire is matched BEFORE the generic tuple branch."""
    if isinstance(val, Wire):
        yield val
    elif isinstance(val, dict):
        for v in val.values():
            for w in _iter_wires(v):
                yield w
    elif isinstance(val, (list, tuple)):
        for v in val:
            for w in _iter_wires(v):
                yield w


def _resolve_value(val, results):
    """Resolve Wires in an input value to concrete node outputs (recursing
    containers); literals pass through. Wire is matched BEFORE generic tuple."""
    if isinstance(val, Wire):
        # The LOOKUP has to be inside the guard too, so a source missing from
        # ``results`` raises the NAMED GraphExecutionError this module promises,
        # not a bare KeyError -- "a source went missing mid-graph" is exactly
        # the failure class the beat-scoped loader hoist had to fix once already
        # (segment 0's cleanup evicting a handle segment 1 still needed). Losing
        # the name there costs the next person the diagnosis.
        try:
            out = results[val.src]
        except KeyError:
            raise GraphExecutionError(
                "wire source %r has no result -- it was never executed, is not "
                "an external result, or its output was already freed"
                % (val.src,))
        try:
            return out[val.slot]
        except (TypeError, IndexError, KeyError):
            raise GraphExecutionError(
                "node %r output slot %d unavailable (output was %r)"
                % (val.src, val.slot, type(out).__name__))
    if isinstance(val, dict):
        return {k: _resolve_value(v, results) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return type(val)(_resolve_value(v, results) for v in val)
    return val


def _topo_order(graph, external_keys=None):
    """Deterministic Kahn topo-sort of node ids by their Wire dependencies.

    Raises GraphExecutionError on a dangling Wire source or a cycle. Ties break
    on the sorted node id, so execution order is reproducible (determinism).

    ``external_keys`` are ids whose outputs are supplied by the CALLER rather
    than produced by this graph (the beat-scoped loader handles a multi-segment
    session hoists out of its per-segment graphs). They are legal Wire sources
    and start out SATISFIED, but they are never scheduled -- there is nothing to
    execute. Without seeding ``satisfied`` a segment graph that omits its loader
    nodes has no ready node on the first pass and reports a phantom cycle."""
    external_keys = set(external_keys or ())
    deps = {nid: set() for nid in graph}
    for nid, node in graph.items():
        for val in (node.get("inputs") or {}).values():
            for w in _iter_wires(val):
                if w.src not in graph and w.src not in external_keys:
                    raise GraphExecutionError(
                        "node %r wires from unknown source %r" % (nid, w.src))
                deps[nid].add(w.src)
    order, satisfied, remaining = [], set(external_keys), set(graph)
    while remaining:
        ready = sorted(n for n in remaining if deps[n] <= satisfied)
        if not ready:
            raise GraphExecutionError(
                "graph has a cycle among %r" % sorted(remaining))
        for n in ready:
            order.append(n)
            satisfied.add(n)
            remaining.discard(n)
    return order


def _run_coroutine(coro):
    """Run a coroutine to completion on a private event loop. ComfyUI's V3 node
    API exposes an async node's FUNCTION as ``EXECUTE_NORMALIZED_ASYNC`` (a
    coroutine); the in-process render driver runs in a worker thread with no
    running loop, so a fresh loop drives it to completion."""
    import asyncio
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


def normalize_node_output(out):
    """Normalize a node FUNCTION's return into a plain output tuple.

    ComfyUI's V3 node API (``comfy_api``) makes a node's ``FUNCTION`` the
    classmethod ``EXECUTE_NORMALIZED`` / ``EXECUTE_NORMALIZED_ASYNC``, which
    returns a ``NodeOutput`` wrapper (its positional outputs live on ``.args``)
    -- or, for an async ``execute``, a coroutine of one. The legacy V1 API
    returns a plain tuple. This unwraps both to the raw output tuple
    :func:`run_graph` wires by slot (duck-typed -- never imports comfy)."""
    import inspect
    if inspect.iscoroutine(out):
        out = _run_coroutine(out)
    if (out.__class__.__name__ == "NodeOutput"
            and hasattr(out, "args") and hasattr(out, "block_execution")):
        return tuple(out.args)
    return out


def _soft_free():
    """Lightweight reclaim of dropped intermediates: GC + ComfyUI's soft cache
    empty. Deliberately does NOT force-unload resident models: the proven HuMo
    path (BUG-265 low_vram_default) keeps the 1.7B stack FULLY RESIDENT with zero
    offload, and an aggressive ``free_memory`` here only fragments the 16 GB
    allocator into the OOM/thrash it was meant to avoid. A no-op off the ComfyUI
    box (comfy import guarded)."""
    import gc
    gc.collect()
    try:
        import comfy.model_management as _mm
        _mm.soft_empty_cache()
    except Exception:  # noqa: BLE001 -- not inside ComfyUI / no torch -> skip
        pass


def _evict_dropped_models(node_id, out_tuple):
    """Unload every ComfyUI model a dropped node output carries, THROUGH ComfyUI's own
    registry, while it is still registered (``comfy.model_management.
    unload_model_and_clones``). This is the DynamicVRAM-safe eviction: under aimdo a
    ``ModelPatcherDynamic`` keeps its weights in a VBAR owned by the nn.Module, and
    dropping the pack's last reference only cleans the weakref out of
    ``current_loaded_models`` -- the VBAR pages stay allocated until ANOTHER dynamic
    model applies pressure. A classic (non-dynamic) diffusion model never applies that
    pressure, so it is loaded with
    ``0.00 MB usable`` and streamed from host RAM every step (4060 clean room,
    2026-09-02: ~2 min per step, ~42 min per still). ``unload_model_and_clones`` runs
    ``free_memory(1e30, device, keep_loaded=<every OTHER model>)`` -> ``model_unload``
    -> ``detach(unpatch_weights=True)`` -> the dynamic patcher's ``unpatch_model`` ->
    ``partially_unload`` -> ``vbar.free_memory`` (measured: free 620 MB -> 6998 MB on
    the 8 GB card). Nothing else resident is touched. A no-op off the ComfyUI box.

    Gated on ``patcher.is_dynamic()``: a CLASSIC patcher is released by the reference
    drop alone (measured on the 8 GB card with aimdo off and on the 5080), and the
    explicit unload would only add a device-to-host copy of the whole encoder
    (``ModelPatcher.unpatch_model`` -> ``model.to(offload_device)``), so classic-path
    boxes keep exactly the pre-existing behaviour. ``unload_model_and_clones`` is a
    public but multigpu-scoped entry point (ComfyUI 0.34.0 / 0.34.2 proven); if a
    future ComfyUI renames it the executor degrades to the reference drop with a LOUD
    warning rather than failing the render. Returns the number of patchers unloaded."""
    try:
        import comfy.model_management as _mm
    except Exception:  # noqa: BLE001 -- not inside ComfyUI -> nothing registered
        return 0
    unload = getattr(_mm, "unload_model_and_clones", None)
    if not callable(unload):
        _LOG.warning("[OTR graph-exec] evict_after_use %r: this ComfyUI has no "
                     "comfy.model_management.unload_model_and_clones; falling back to "
                     "the reference drop (a DynamicVRAM encoder may stay resident)", node_id)
        return 0
    unloaded = 0
    for value in (out_tuple if isinstance(out_tuple, tuple) else (out_tuple,)):
        patcher = value if callable(getattr(value, "detach", None)) and hasattr(value, "model") \
            else getattr(value, "patcher", None)
        if patcher is None or not callable(getattr(patcher, "detach", None)):
            continue
        is_dynamic = getattr(patcher, "is_dynamic", None)
        if callable(is_dynamic) and not is_dynamic():
            _LOG.info("[OTR graph-exec] evict_after_use %r: classic patcher %s -- the "
                      "reference drop releases it; no explicit unload", node_id,
                      type(getattr(patcher, "model", patcher)).__name__)
            continue
        if not callable(is_dynamic):
            # A ComfyUI old enough to lack is_dynamic() (pre-DynamicVRAM) cannot have an
            # orphaned VBAR, so the unload is a whole-encoder device-to-host copy it
            # would not otherwise pay. Unload anyway (correct, never silent) rather than
            # skip (which would reintroduce the 42-minute still on a box that needs it).
            _LOG.warning("[OTR graph-exec] evict_after_use %r: patcher %s has no "
                         "is_dynamic(); unloading unconditionally", node_id,
                         type(getattr(patcher, "model", patcher)).__name__)
        try:
            unload(patcher)
            unloaded += 1
        except Exception as exc:  # noqa: BLE001 -- LOUD, never silent
            _LOG.warning("[OTR graph-exec] evict_after_use %r: unload_model_and_clones "
                         "raised %s: %s", node_id, type(exc).__name__, exc)
    if unloaded:
        _LOG.info("[OTR graph-exec] evict_after_use %r: unloaded %d dynamic model "
                  "patcher(s) through comfy.model_management before the drop",
                  node_id, unloaded)
    return unloaded


def _execution_shape(value):
    """JSON-safe tensor-shape tree for executor evidence, without torch.

    Comfy node outputs normalize to tuples. IMAGE nodes put a tensor directly
    in that tuple; LATENT nodes put one under ``{"samples": tensor}``. Only
    shape-bearing descendants are retained, so logging proof never walks or
    stringifies MODEL/CLIP objects.
    """
    shape = getattr(value, "shape", None)
    if shape is not None:
        try:
            return [int(v) for v in tuple(shape)]
        except (TypeError, ValueError):
            return None
    if isinstance(value, dict):
        out = {}
        for key, child in value.items():
            shaped = _execution_shape(child)
            if shaped is not None:
                out[str(key)] = shaped
        return out or None
    if isinstance(value, (tuple, list)):
        out = [_execution_shape(child) for child in value]
        return out if any(child is not None for child in out) else None
    return None


def reclaim_idle_models(reason=""):
    """Evict every currently-loaded ComfyUI model's weights off the GPU, the
    proven HuMo VRAM discipline the in-process refactor dropped.

    This is the BUG-291 reclaim ported from the legacy
    ``_otr_vram_levers.free_otr_pipeline_residue`` step 3a: walk
    ``comfy.model_management.current_loaded_models`` and ``detach(unpatch_all=
    True)`` each patcher -- which moves its weights to the offload (CPU) device
    even though a wrapper ref survives -- so the umt5 CLIP + whisper encoders'
    VRAM is reclaimed after a render and the resident heavy stack drops back
    under the single-resident-engine ceiling. It deliberately does NOT call
    ``unload_all_models`` (forbidden by V-4/V-5); the detach is the actual VRAM
    move, the registry clear is not needed. LOUD by contract. Returns the number
    detached. A no-op off the ComfyUI box (comfy import guarded)."""
    try:
        import comfy.model_management as _mm
    except Exception:  # noqa: BLE001 -- not inside ComfyUI -> nothing to reclaim
        return 0
    try:
        loaded = list(getattr(_mm, "current_loaded_models", None) or [])
    except Exception:  # noqa: BLE001
        loaded = []
    detached = 0
    for lm in loaded:
        patcher = getattr(lm, "model", lm)        # LoadedModel.model is the patcher
        try:
            det = getattr(patcher, "detach", None)
            if callable(det):
                try:
                    det(unpatch_all=True)
                except TypeError:
                    det()                         # older signature: no kwargs
                detached += 1
                continue
        except Exception:  # noqa: BLE001
            pass
        try:                                      # fallback: move weights to CPU
            inner = getattr(patcher, "model", None)
            if inner is not None and hasattr(inner, "to"):
                inner.to("cpu")
                detached += 1
        except Exception:  # noqa: BLE001
            pass
    try:
        import gc
        gc.collect()
        _mm.soft_empty_cache()
    except Exception:  # noqa: BLE001
        pass
    _LOG.warning(
        "[OTR video] LOUD VRAM reclaim%s: detached %d resident model(s) "
        "(encoder eviction; no unload_all_models)",
        (" (%s)" % reason) if reason else "", detached)
    return detached


def _torch_inference_mode():
    """``torch.inference_mode`` if torch is importable, else a no-op context.

    Torch is imported LAZILY throughout this module (see the module docstring)
    so the pure helpers stay testable without it. A box with no torch cannot
    execute a graph anyway, but it can still import this module, and a hard
    import here would break that.
    """
    try:
        import torch
    except Exception:  # noqa: BLE001 - no torch means no graph to run
        import contextlib
        return contextlib.nullcontext
    return torch.inference_mode


def run_graph(graph, classes=None, *, terminal=None, free_after_use=False,
              keep=None, external_results=None, on_result=None,
              audit_node_ids=None, execution_records=None, evict_after_use=None):
    """Execute a declarative node graph in dependency order; return the results.

    ``graph`` maps ``node_id -> {"class": <class|name>, "inputs": {name: literal |
    Wire(src, slot)}, "function": optional}``. A class may be a resolved class
    object OR a name to look up in ``classes`` (the dict from resolve_graph_classes).
    Each node is instantiated, its ``FUNCTION`` method called with the resolved
    inputs, and its return normalised to a tuple. Returns ``{node_id: out_tuple}``;
    when ``terminal`` is given returns that node's tuple directly. Fail-closed: a
    missing class / cycle / a node raising becomes a NAMED GraphExecutionError
    (never a silent partial render).

    ``free_after_use`` mirrors ComfyUI's executor memory model: a node's outputs
    are dropped (and a soft VRAM reclaim run) once every later consumer has run,
    so a big intermediate (e.g. the umt5 CLIP / whisper encoder) is freed before
    the sampler instead of pinning the whole graph resident (the A-S7.5
    single-resident-engine VRAM ceiling). ``keep`` is the set of node ids never
    freed (the terminal + the MODEL nodes an engine retains for V-4 teardown).

    ``evict_after_use`` names node ids (a text-encoder loader, typically ``"clip"``)
    whose outputs, when ``free_after_use`` drops them, are first UNLOADED through
    ComfyUI's registry (``_evict_dropped_models``) so the weights leave the GPU even
    under DynamicVRAM, where a plain reference drop leaves an orphaned VBAR resident.
    Explicit by node id, never by type: the Z-Image / Lumina ``sampling`` output is a
    clone of the diffusion model and the VAE also carries a patcher, and neither must
    be evicted mid-graph. Only DYNAMIC patchers are unloaded (``is_dynamic()``); a
    classic patcher is released by the reference drop alone, so the classic path is
    unchanged. Requires ``free_after_use``; every id must exist in the graph and must
    not be in ``keep`` -- both are NAMED errors, not silent no-ops.

    ``external_results`` maps node id -> an ALREADY-PRODUCED output tuple the
    caller owns (a BeatSession's beat-scoped MODEL/CLIP/VAE handles). Those ids
    are legal Wire sources, are never executed, and are added to ``keep`` so a
    ``free_after_use`` pass cannot evict a handle the NEXT segment still needs --
    without that the first segment's cleanup drops them and segment 1 dies on
    "output slot unavailable". An id present in both ``graph`` and
    ``external_results`` is a NAMED error, not a silent precedence rule. Values
    are normalised to tuples exactly like an executed node's output. This stays
    ENGINE-AGNOSTIC: it knows nothing about which ids or arities any adapter
    hoists -- that contract belongs to the adapter's ``prepare()``.

    ``on_result(node_id, out_tuple)`` fires immediately after each EXECUTED
    node's output is normalised (never for an external), so a caller can
    register a detachable handle the moment it exists. A raising callback is
    surfaced NAMED and aborts the graph -- the caller is telling us it cannot
    take ownership, which is a reason to unwind, not to continue.

    ``audit_node_ids`` opts named nodes into executor-owned positive evidence.
    After the real FUNCTION returns, the executor appends one structured record
    to the caller's EMPTY ``execution_records`` list and writes the same record
    as a compact ``[OTR graph-exec]`` JSON log line. Externals never count.
    The adapter chooses what it needs proved; only this executor can say the
    node actually returned and what shape it returned."""
    classes = classes or {}
    audit_ids = set(audit_node_ids or ())
    if execution_records is not None:
        if not isinstance(execution_records, list):
            raise GraphExecutionError("execution_records must be a list")
        if execution_records:
            raise GraphExecutionError(
                "execution_records must be empty at graph start -- prefilled "
                "records are not execution proof")
    if execution_records is not None and not audit_ids:
        raise GraphExecutionError(
            "execution_records was supplied without audit_node_ids")
    audit_ordinal = 0
    keep = set(keep or ())
    if terminal is not None:
        keep.add(terminal)
    evict = set(evict_after_use or ())
    if evict:
        if not free_after_use:
            raise GraphExecutionError(
                "evict_after_use=%r requires free_after_use=True -- eviction happens "
                "at the drop, and nothing is dropped otherwise" % (sorted(evict),))
        missing = sorted(n for n in evict if n not in graph)
        if missing:
            raise GraphExecutionError(
                "evict_after_use names node(s) not in the graph: %r" % (missing,))
        kept = sorted(evict & keep)
        if kept:
            raise GraphExecutionError(
                "evict_after_use and keep both name %r -- a node cannot be evicted at "
                "its drop and never dropped" % (kept,))
    ext = {}
    for nid, out in (external_results or {}).items():
        if nid in graph:
            raise GraphExecutionError(
                "external result %r collides with a node in the graph -- "
                "the caller and the graph both claim to produce it" % (nid,))
        ext[nid] = out if isinstance(out, tuple) else (out,)
    keep |= set(ext)
    # Remaining-consumer count per source node (for free_after_use).
    node_srcs = {}
    remaining = {nid: 0 for nid in graph}
    for nid in graph:
        srcs = set()
        for val in (graph[nid].get("inputs") or {}).values():
            for w in _iter_wires(val):
                srcs.add(w.src)
        node_srcs[nid] = srcs
        for s in srcs:
            remaining[s] = remaining.get(s, 0) + 1
    results = dict(ext)
    # THE WHOLE EXECUTION RUNS UNDER torch.inference_mode(), AS COMFYUI RUNS IT.
    #
    # ComfyUI's executor wraps its ENTIRE ``execute_async`` body -- cache,
    # model cleanup, every node -- in one ``with torch.inference_mode():``
    # (execution.py). A node is written against that contract. This bridge
    # wrapped nothing, which is not a missing optimisation: it is a different
    # execution environment, and a node that is correct under ComfyUI is wrong
    # here.
    #
    # It cost a render to find. The LTX 2.5 VAE's ``process_output`` is
    # ``lambda image: image.add_(1.0).div_(2.0).clamp_(0.0, 1.0)`` (comfy/sd.py)
    # -- three IN-PLACE ops on the decode result. ``tiled_scale_multidim`` is
    # itself decorated ``@torch.inference_mode()``, so it returns an inference
    # tensor and its context EXITS before ``process_output`` touches it; torch
    # then refuses the update unless an outer mode is still in force. The graph
    # sampled both stages perfectly and died on its very last node.
    #
    # THE FIRST VERSION OF THIS FIX WRAPPED ONLY THE NODE CALL, and a cursor QA
    # lane reproduced the very error the fix exists to kill: ``on_result`` ran
    # outside the wrap, was handed an inference tensor, and any in-place write
    # in a callback raised. The comment there claimed callbacks "may
    # legitimately mutate" what they are given -- they may not, and narrowing
    # the boundary is what created the hole. ComfyUI does not narrow it either.
    _inference_mode = _torch_inference_mode()
    with _inference_mode():
        for nid in _topo_order(graph, external_keys=set(ext)):
            node = graph[nid]
            cls = node.get("class")
            if isinstance(cls, str):
                if cls not in classes:
                    raise GraphExecutionError(
                        "node %r class %r unresolved" % (nid, cls))
                cls = classes[cls]
            if cls is None:
                raise GraphExecutionError("node %r has no class" % nid)
            fn_name = node.get("function") or getattr(cls, "FUNCTION", None)
            if not fn_name:
                raise GraphExecutionError(
                    "node %r class %r has no FUNCTION" % (nid, getattr(cls, "__name__", cls)))
            inst = cls() if isinstance(cls, type) else cls
            fn = getattr(inst, fn_name, None)
            if not callable(fn):
                raise GraphExecutionError(
                    "node %r function %r not callable" % (nid, fn_name))
            kwargs = {k: _resolve_value(v, results)
                      for k, v in (node.get("inputs") or {}).items()}
            try:
                out = normalize_node_output(fn(**kwargs))
            except Exception as exc:  # noqa: BLE001 -- surfaced NAMED, never silent
                raise GraphExecutionError(
                    "node %r (%s) raised %s: %s"
                    % (nid, fn_name, type(exc).__name__, exc))
            results[nid] = out if isinstance(out, tuple) else (out,)
            if nid in audit_ids:
                audit_ordinal += 1
                record = {
                    "class_name": getattr(cls, "__name__", type(cls).__name__),
                    "node_id": str(nid),
                    "ordinal": audit_ordinal,
                    "output_shapes": _execution_shape(results[nid]),
                }
                if execution_records is not None:
                    execution_records.append(record)
                _LOG.info("[OTR graph-exec] %s", json.dumps(
                    record, sort_keys=True, separators=(",", ":")))
            if on_result is not None:
                try:
                    on_result(nid, results[nid])
                except Exception as exc:  # noqa: BLE001 -- surfaced NAMED
                    raise GraphExecutionError(
                        "node %r on_result callback raised %s: %s"
                        % (nid, type(exc).__name__, exc))
            if free_after_use:
                did_free = False
                for s in node_srcs.get(nid, ()):
                    remaining[s] -= 1
                    if remaining[s] <= 0 and s not in keep and s in results:
                        if s in evict:
                            _evict_dropped_models(s, results[s])
                        del results[s]
                        did_free = True
                if did_free:
                    _soft_free()
    if terminal is not None:
        # Validate against GRAPH, not results. `results` is seeded with the
        # externals, so checking membership there let an id that exists ONLY in
        # external_results masquerade as the terminal: a graph whose real
        # terminal was missing or mistyped returned SUCCESSFULLY, handing back
        # the caller's own handle tuple instead of a rendered output. A terminal
        # names something this graph PRODUCES.
        if terminal not in graph:
            raise GraphExecutionError(
                "terminal node %r is not in the graph%s"
                % (terminal,
                   " (it is an external result -- externals are inputs the "
                   "caller already owns, never this graph's output)"
                   if terminal in ext else ""))
        return results[terminal]
    return results


# --------------------------------------------------------------------------- #
# Frame-count / dimension quantization (pure)
# --------------------------------------------------------------------------- #
def quantize_frames_4n1(target, min_frames=1, max_frames=None):
    """Smallest valid Wan-2.1-VAE length (4n+1) >= ``target``, clamped.

    The Wan 2.1 VAE compresses 4 frames into 1 latent, so a HuMo / Wan length
    widget must satisfy ``(length - 1) % 4 == 0`` (legacy render_humo_batch). This
    returns the smallest ``4n+1 >= max(1, target)``, floored at ``min_frames`` and
    (if given) capped at ``max_frames`` snapped DOWN to a valid 4n+1."""
    t = max(1, int(target))
    frames = 4 * ((t - 1 + 3) // 4) + 1            # smallest 4n+1 >= t
    mn = int(min_frames)
    if frames < mn:
        frames = 4 * ((mn - 1 + 3) // 4) + 1       # snap min UP to a valid 4n+1
    if max_frames is not None and frames > int(max_frames):
        frames = 4 * ((int(max_frames) - 1) // 4) + 1   # snap DOWN to a valid 4n+1
    return frames


def even_dim(x):
    """Round to the nearest even int >= 2 (model-stride / yuv420p mod-2 safe)."""
    n = int(round(float(x)))
    n -= n % 2
    return max(2, n)


# --------------------------------------------------------------------------- #
# IMAGE-batch -> uint8 frames (numpy lazy; CPU-testable with a numpy array)
# --------------------------------------------------------------------------- #
def images_to_uint8(images):
    """A ComfyUI IMAGE batch -> a contiguous uint8 numpy array shaped (B,H,W,C).

    ComfyUI IMAGE tensors are float32 in [0,1], shape (B,H,W,C) with C=3 (RGB).
    Accepts a torch tensor (duck-typed via .detach().cpu().numpy()) OR a numpy
    array, so the conversion math is CPU-testable without torch. numpy is imported
    lazily (kept off the cold-import path)."""
    import numpy as np
    arr = images
    for attr in ("detach", "cpu"):
        m = getattr(arr, attr, None)
        if callable(m):
            arr = m()
    npy = getattr(arr, "numpy", None)
    if callable(npy):
        arr = npy()
    arr = np.asarray(arr)
    if arr.ndim == 3:                              # a single frame -> a batch of 1
        arr = arr[None, ...]
    if arr.dtype == np.uint8:
        return np.ascontiguousarray(arr)
    # ONE FRAME AT A TIME INTO ONE uint8 BUFFER. The whole-batch form built a
    # clipped float copy and a scaled float copy of the entire clip before the
    # cast -- two extra full-size float32 arrays (a 97-frame 1280x720 clip is
    # ~1.07 GB each), on a host that may share its memory with the GPU. Per
    # frame, the temporaries are one frame's worth; the bytes are identical
    # (same clip, same *255+0.5, same truncating cast).
    out = np.empty(arr.shape, dtype=np.uint8)
    broken = 0
    for i in range(arr.shape[0]):
        frame = np.clip(arr[i], 0.0, 1.0)
        if np.isnan(frame.sum()):
            broken += 1
            np.nan_to_num(frame, copy=False)
        frame *= 255.0
        frame += 0.5
        out[i] = frame.astype(np.uint8)
    if broken:
        _LOG.warning("[OTR video] %d of %d pictures came out of the model broken (NaN) and "
                     "are black where they are", broken, arr.shape[0])
    return out


# The operator's standing directive: "no mirrors, no ping-pongs -- we need
# original video for every second of audio." A mirror cycle plays the back half
# of the render in REVERSE: a mouth speaking backwards over forward speech on a
# lip-synced lane, motion running backwards under dialogue on a scene lane. So
# nothing here pads a short render: a beat the engine cannot render in one
# affordable pass is SPLIT by coverage planning into multiple native segments,
# each rendered forward, joined by chain or jump, and where a render still comes
# up short the answer is TERMINAL and LOUD (:class:`MirrorExtensionForbidden`)
# with the remedy named in the message -- route the beat, shorten the line, or
# raise the tier's cap.
#
# The ONE sanctioned reuse in the tree is the closing-theme BACKDROP, a
# COMPOSITE decision about a tail (gated on a manifest-declared frame window),
# never anything an adapter does to its own frames.


class MirrorExtensionForbidden(ValueError):
    """A short render on an AUDIO-SYNCED lane cannot be mirror-extended.

    Raised by :func:`fit_frames_to_target` when the render is shorter than the
    audio target. Carries the numbers so the caller can name the tier and the
    remedy.
    """

    def __init__(self, rendered, target):
        self.rendered = int(rendered)
        self.target = int(target)
        super().__init__(
            "audio-synced render is %d frame(s) but the beat's audio needs %d; "
            "mirror-extension is FORBIDDEN on a lip-synced lane (it would play "
            "the mouth backwards)" % (self.rendered, self.target))


def fit_frames_to_target(frames, target_frame_count):
    """EXACT-FIT ``frames`` to ``target_frame_count``: TRIM when over, RAISE when
    short, identity on a match.

    Trimming is always legal -- it never reverses time, and a render that
    overshot its ladder rung is exactly what the coverage planner expects to
    hand back. A SHORT render is TERMINAL: :class:`MirrorExtensionForbidden`,
    with the remedy in the caller's message.

    No mirror/ping-pong option exists: the operator's directive is unconditional
    ("no mirrors, no ping-pongs -- original video for every second of audio"),
    so the capability is absent rather than defaulted off. A rule enforced by a
    default is a rule with a hole in it.

    ``frames`` is the uint8 ``[N,H,W,C]`` array from :func:`images_to_uint8`;
    numpy is imported lazily (cold-import V-12). Pure; CPU-testable.
    """
    import numpy as np
    arr = np.asarray(frames)
    n = int(arr.shape[0]) if arr.ndim else 0
    target = int(target_frame_count or 0)
    if n == 0 or target <= 0 or n == target:
        return arr
    if n > target:
        return np.ascontiguousarray(arr[:target])
    raise MirrorExtensionForbidden(n, target)


# --------------------------------------------------------------------------- #
# ffmpeg command builders (pure) + runners (the ffmpeg leaf)
# --------------------------------------------------------------------------- #
def _bt709_encode_args(crf):
    """The shared silent-clip encode tail: H.264, yuv420p, bt709, NO audio
    (V-1). One definition so every builder emits the identical CanonicalClip
    colour contract.

    ``-pix_fmt yuv420p`` alone does NOT force that pixel format: a JPEG-range
    input (``yuvj420p`` / ``color_range=pc``, typical of Vidu Q2) makes
    libx264 keep ``yuvj420p`` even with the pix_fmt flag, and
    ``validate_silent_clip_contract`` then refuses the assembled beat.
    ``-color_range tv`` is the missing half of the pin.
    """
    return [
        "-an",                                     # V-1: only the mux adds audio
        "-c:v", "libx264", "-crf", str(int(crf)), "-pix_fmt", PIX_FMT,
        "-color_primaries", COLOR_PRIMARIES, "-color_trc", COLOR_PRIMARIES,
        "-colorspace", COLOR_PRIMARIES, "-color_range", "tv",
        "-movflags", "+faststart",
    ]


def ffmpeg_silent_mp4_cmd(out_path, width, height, fps, *, ffmpeg="ffmpeg", crf=18):
    """ffmpeg arg list: raw rgb24 frames on stdin -> a SILENT bt709 / yuv420p
    H.264 MP4. Frames are piped as width*height*3 byte rgb24 images at ``fps``.

    THE DECLARED SIZE IS THE PIPED SIZE (2026-07-28). This used to declare
    ``even_dim(width) x even_dim(height)`` while
    :func:`encode_frames_to_silent_mp4` piped ``frames.tobytes()`` at the
    array's REAL dimensions -- two derivations of one fact, and on an odd
    canvas they disagree. ffmpeg then slices the byte stream on the wrong
    boundaries: a measured ``(5,63,47,3)`` batch encoded "successfully" to a
    46x62 clip with skewed content, and the frame-count proof PASSED it,
    because 5 frames went in and 5 frames came out. The count was never the
    thing that was wrong.

    ``even_dim`` still belongs on the three builders that SCALE or PAD to a
    target (still motion/static, the lavfi floor) -- there ffmpeg is being told
    what to produce, and rounding to even is the yuv420p requirement. Here it
    described the INPUT, which is not ours to round. An odd canvas is refused
    by name at the encoder instead; see :func:`encode_frames_to_silent_mp4`.
    """
    return [
        ffmpeg, "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", "%dx%d" % (int(width), int(height)),
        "-r", str(fps), "-i", "pipe:0",
    ] + _bt709_encode_args(crf) + [out_path]


def ffmpeg_still_motion_cmd(still_path, out_path, width, height, fps, frame_count,
                            *, ffmpeg="ffmpeg", zoom_to=1.08, crf=18):
    """Slow pan: a slow zoom over ONE still -> a silent bt709 clip of exactly
    ``frame_count`` frames. The still is scaled to COVER the canvas with one
    uniform scale (no stretch) and centre-cropped, then zoompan eases the zoom."""
    n = max(1, int(frame_count))
    w, h = even_dim(width), even_dim(height)
    step = max(0.0, (float(zoom_to) - 1.0)) / n
    vf = (
        "scale=%d:%d:force_original_aspect_ratio=increase,crop=%d:%d,"
        "zoompan=z='min(zoom+%.6f,%.4f)':d=%d:s=%dx%d:fps=%d"
        % (w, h, w, h, step, float(zoom_to), n, w, h, int(fps))
    )
    return [
        ffmpeg, "-y", "-loop", "1", "-i", still_path,
        "-frames:v", str(n), "-vf", vf,
    ] + _bt709_encode_args(crf) + [out_path]


def ffmpeg_still_static_cmd(still_path, out_path, width, height, fps, frame_count,
                            *, ffmpeg="ffmpeg", crf=18, pad_color="black"):
    """Flat hold: ONE still shown STATIC (NO pan/zoom) for exactly ``frame_count``
    frames -> a silent bt709 clip. Unlike the slow-pan ``ffmpeg_still_motion_cmd``
    (which scales to COVER + centre-CROPs -> can cut a face), this scales to FIT
    (``force_original_aspect_ratio=decrease``) and PADs (letterboxes) so the WHOLE
    image is always visible and NOTHING is cropped -- the flat-still contract for
    'I just want stills, no motion'. Deterministic; no RNG."""
    n = max(1, int(frame_count))
    w, h = even_dim(width), even_dim(height)
    vf = (
        "scale=%d:%d:force_original_aspect_ratio=decrease,"
        "pad=%d:%d:(ow-iw)/2:(oh-ih)/2:color=%s,setsar=1,fps=%d"
        % (w, h, w, h, pad_color, int(fps))
    )
    return [
        ffmpeg, "-y", "-loop", "1", "-i", still_path,
        "-frames:v", str(n), "-vf", vf,
    ] + _bt709_encode_args(crf) + [out_path]


def ffmpeg_lavfi_floor_cmd(out_path, width, height, fps, frame_count,
                           *, source=None, ffmpeg="ffmpeg", crf=20):
    """Synthesize a silent bt709 floor clip of exactly ``frame_count`` frames from
    a libavfilter ``source`` (default a dark slate field). No input file is
    required, so this command always succeeds once it is REACHED.

    A missing still is a REFUSAL on every cheap family (never a black beat), so
    NO registered engine reaches this on a missing still. The command is KEPT
    for a ``uses_still = False`` family that synthesises its own picture -- a
    documented capability of the cheap shelf with no occupant today -- and
    `tests/test_video_cheap_render.py` asserts both that nothing reaches it and
    that it still works when something does."""
    n = max(1, int(frame_count))
    w, h = even_dim(width), even_dim(height)
    src = source or ("color=c=0x0A0E14:s=%dx%d:r=%d" % (w, h, int(fps)))
    return [
        ffmpeg, "-y", "-f", "lavfi", "-i", src, "-frames:v", str(n),
    ] + _bt709_encode_args(crf) + [out_path]


def ffmpeg_concat_segments_cmd(segments, out_path, *, ffmpeg="ffmpeg", crf=18):
    """ffmpeg arg list: several rendered SEGMENTS -> ONE silent bt709 beat clip.

    Multi-clip coverage chunk 6d (2026-07-26). ``segments`` is a sequence of
    ``(path, drop_head, keep_frames)``: the assembler drops ``drop_head`` frames
    from the front of that segment and keeps exactly ``keep_frames`` after it.

    FRAME-EXACT BY SELECTION, not by time. Every trim is expressed as
    ``select='between(n, first, last)'`` over the frame INDEX -- a
    seconds-based trim rounds, and rounding a beat's length is the drift the
    exact-sum partitioner exists to refuse. ``setpts`` restamps each kept run
    so concat sees contiguous timestamps.

    The output goes through the SAME ``_bt709_encode_args`` tail as every other
    OTR clip, so an assembled beat is a CanonicalClip like any other -- not a
    special case the mux has to know about.
    """
    rows = [(str(p), int(d), int(k)) for p, d, k in segments]
    if not rows:
        raise GraphExecutionError(
            "concat was handed NO segments -- an assembled beat with nothing "
            "in it is not a beat")
    # REFUSE, do not clamp (2026-07-26 QA panel, both seats). An earlier draft
    # wrote ``max(1, int(k))``, which turned a segment that keeps zero or fewer
    # frames -- a plan the partitioner would never emit -- into a segment that
    # keeps exactly one, and then assembled a beat of the wrong length without
    # a word. This build refuses clamps everywhere else; it refuses here too.
    for i, (path, drop, keep) in enumerate(rows):
        if drop < 0 or keep < 1:
            raise GraphExecutionError(
                "concat segment %d (%s) keeps %d frame(s) after dropping %d -- "
                "a segment must keep at least one frame and cannot drop a "
                "negative number. NO CLAMP." % (i, path, keep, drop))
    args = [ffmpeg, "-y"]
    for path, _drop, _keep in rows:
        args += ["-i", path]
    chains = []
    for i, (_path, drop, keep) in enumerate(rows):
        chains.append(
            "[%d:v]select='between(n\\,%d\\,%d)',setpts=N/FRAME_RATE/TB[v%d]"
            % (i, drop, drop + keep - 1, i))
    joined = "".join("[v%d]" % i for i in range(len(rows)))
    graph = ";".join(chains) + ";" + joined + "concat=n=%d:v=1:a=0[out]" % len(rows)
    args += ["-filter_complex", graph, "-map", "[out]"]
    return args + _bt709_encode_args(crf) + [out_path]


def ffmpeg_terminal_frame_cmd(clip_path, out_path, *, ffmpeg="ffmpeg"):
    """ffmpeg arg list: a rendered clip -> ONE image file holding its LAST frame.

    Multi-clip coverage chunk 6c (2026-07-26). A CHAIN successor begins exactly
    on its predecessor's terminal frame, and segment N+1 needs that frame
    SYNCHRONOUSLY -- inside the render loop, not from a post-episode pass. This
    is the seam that produces it.

    DECODES THE WHOLE CLIP ON PURPOSE, rather than seeking with ``-sseof``.
    ``-update 1`` rewrites the same output file for every decoded frame, so the
    file that survives IS the last frame -- exactly, for any clip, including a
    9-frame segment where a one-second tail seek has nothing to land on and a
    non-seekable container where it lands somewhere else entirely. A segment is
    tens of frames; a wrong "last" frame is a visible jump at every cut.

    ACCURATE yuv420p -> RGB, or every join starts darker (2026-09-28). With
    swscale's default flags the extracted frame came back 1.31 luma darker than
    the frame that was encoded (every channel down, saturation up), measured
    with this module's own encode and this command; four chained hops drifted
    -4.94. On the operator's episodes 93% of ltx_8gb joins and 68% of LTX 2.5
    joins opened darker than the frame before them. ``accurate_rnd`` +
    ``full_chroma_int`` brings one hop to +0.06 and four to +0.10 (what is left
    is the 4:2:0 detail loss, which has no bias). It must be an OUTPUT option,
    after the input: placed before ``-i`` it measured no effect at all.
    """
    return [
        ffmpeg, "-y", "-i", clip_path,
        "-an",                                # V-1: never carry audio around
        "-sws_flags", "accurate_rnd+full_chroma_int",
        "-update", "1", "-f", "image2", out_path,
    ]


#: Beats needing at least this many segments get the surreal flip (operator
#: 2026-08-01, "for beats that need 4 or more clips").
FEAR_CAPE_MIN_SEGMENTS = 4


def fear_cape_enabled():
    """Is the FEAR CAPE on? DEFAULT: YES.

    THE FEAR CAPE (operator's name, 2026-08-01): on a beat long enough to need
    several clips, the still handed to the FINAL segment is colour-INVERTED, so
    that last stretch is GENERATED from an inverted frame instead of having a
    filter painted over it. The model animates the surreal turn itself.

    The name is the operator's, after the negative-image treatment Scorsese uses
    in Cape Fear -- colour inversion as dread rather than as a glitch. Recorded
    here because "fear cape" tells a future reader nothing on its own, and the
    reference is the whole intent: this is a deliberate stylistic choice, not a
    debugging artifact someone left switched on.

    Operator 2026-08-01: "a flag but defaulted on would be good so people can
    easily turn it off". So this is opt-OUT, not opt-in --
    ``OTR_FEAR_CAPE=0`` (or ``false`` / ``off`` / ``no``) disables it.
    An unset or unrecognised value leaves the effect ON, because the default is
    the shipped creative choice and a typo must not silently remove it."""
    raw = (otr_env.get("OTR_FEAR_CAPE") or "").strip().lower()
    return raw not in ("0", "false", "off", "no")


def fear_cape_min_segments():
    """The segment-count threshold for the penultimate-still inversion.

    Env ``OTR_FEAR_CAPE_MIN_SEGMENTS`` (default 4). A beat split into fewer
    segments than this is left alone -- the flip is meant for a LONG beat, where
    there is enough runway for the surreal turn to read as deliberate."""
    raw = (otr_env.get("OTR_FEAR_CAPE_MIN_SEGMENTS") or "").strip()
    try:
        value = int(raw) if raw else FEAR_CAPE_MIN_SEGMENTS
    except (TypeError, ValueError):
        return FEAR_CAPE_MIN_SEGMENTS
    return max(2, value)          # a flip needs a predecessor and a successor


def ffmpeg_negate_image_cmd(src_path, out_path, *, ffmpeg="ffmpeg"):
    """ffmpeg arg list: one image -> its colour-inverted twin."""
    return [ffmpeg, "-y", "-i", src_path, "-vf", "negate", out_path]


def negate_image(src_path, out_path, *, ffmpeg="ffmpeg"):
    """Write the colour INVERSE of ``src_path`` to ``out_path``. Prove it landed.

    THE FEAR CAPE (operator's name, 2026-08-01). On a long chained beat the
    still handed to the FINAL segment is inverted, so that segment is GENERATED
    from an inverted frame rather than having a filter painted over it -- the
    model animates the surreal look instead of the compositor faking it.

    DELIBERATELY BREAKS THE SEAMLESS CUT. Every other chained successor begins
    exactly on its predecessor's terminal frame; this one begins on that frame's
    inverse, so there IS a visible flip at that seam. That is the effect, not a
    defect -- but it is the one place the chain invariant is knowingly violated,
    so it is written down here rather than discovered later.

    THE PROMPT IS DELIBERATELY NOT TOUCHED (operator, 2026-08-01). Only the init
    image changes; the text prompt, the recipe and every other input go through
    exactly as they would for any other segment. The model has no notion of what
    the "normal" colour of this scene was, so there is nothing to warn it about
    and nothing to compensate for -- it simply animates the frame it is given.
    Hinting the prompt would be steering the result toward what we imagined
    instead of letting the model answer the image. That is the art, and it is
    why there is no companion prompt tweak to look for.

    Same proof discipline as :func:`extract_terminal_frame`: ffmpeg can exit 0
    having written nothing, and a 0-byte still handed on as the next segment's
    init image is a black frame at the cut with a clean exit code in front of it.
    """
    run_ffmpeg(ffmpeg_negate_image_cmd(src_path, out_path, ffmpeg=ffmpeg))
    if not os.path.exists(out_path) or os.path.getsize(out_path) <= 0:
        raise GraphExecutionError(
            "chain-still inversion produced no usable image from %r (ffmpeg "
            "exited 0 but wrote %s). The final segment would have begun on "
            "nothing. NO FALLBACK."
            % (src_path,
               "no file" if not os.path.exists(out_path) else "0 bytes"))
    return out_path


def extract_terminal_frame(clip_path, out_path, *, ffmpeg="ffmpeg"):
    """Write ``clip_path``'s LAST frame to ``out_path`` and PROVE it landed.

    Returns ``out_path``. Raises a NAMED :class:`GraphExecutionError` if ffmpeg
    fails, or if it exits 0 having written nothing usable -- ffmpeg reports
    success for an input it decoded zero frames from, and a 0-byte file handed
    on as the next segment's init image is a black frame at the cut with a
    clean exit code in front of it. Asset existence proves completion, never
    the return code.
    """
    run_ffmpeg(ffmpeg_terminal_frame_cmd(clip_path, out_path, ffmpeg=ffmpeg))
    if not os.path.exists(out_path) or os.path.getsize(out_path) <= 0:
        raise GraphExecutionError(
            "terminal-frame extraction produced no usable image for %r (ffmpeg "
            "exited 0 but wrote %s). The next segment would have begun on "
            "nothing. NO FALLBACK."
            % (clip_path,
               "no file" if not os.path.exists(out_path) else "0 bytes"))
    return out_path


def resolve_ffmpeg(ffmpeg="ffmpeg"):
    """The binary an ffmpeg command should actually run -- the pack's ONE
    owner's answer (``_otr_shared.ffmpeg.resolve_ffmpeg``: an explicit
    choice, then ``OTR_FFMPEG``, then PATH; a bare ``ffmpeg`` is a default,
    not a choice) kept as a STRING, so argv[0] is never None and a missing
    binary still surfaces as subprocess's FileNotFoundError -> the named
    GraphExecutionError in :func:`run_ffmpeg`.

    Applied at the two EXECUTION points below rather than in the ten pure arg
    builders, so their tested arg lists are unchanged. Without it this bridge
    ran a literal ``"ffmpeg"``: the cheap-family preflight VALIDATES
    ``OTR_FFMPEG`` and then the render dropped it, so an install where ffmpeg
    is reachable only through that variable passed preflight and died later,
    after the expensive work. Every heavy lane (still families, HuMo, LTX,
    MiniMax, Wan, Ghost Signal) encodes through here.
    """
    try:
        from .._otr_shared.ffmpeg import resolve_ffmpeg as _resolve
    except ImportError:  # pragma: no cover -- flat (sys.path) test import
        from _otr_shared.ffmpeg import resolve_ffmpeg as _resolve  # type: ignore
    cand = (ffmpeg or "").strip()
    # The fallback is a CONSTANT, never `cand` (2026-09-04): reflecting an
    # unresolved argument back into argv[0] is how a rejected path gets
    # spawned anyway. The bare literal is kept deliberately -- argv[0] must
    # not be None so subprocess raises FileNotFoundError and `run_ffmpeg`
    # turns it into a NAMED GraphExecutionError.
    return _resolve(cand) or "ffmpeg"


def _with_resolved_ffmpeg(cmd):
    """Return ``cmd`` with argv[0] resolved through :func:`resolve_ffmpeg`."""
    if not cmd:
        return cmd
    out = list(cmd)
    out[0] = resolve_ffmpeg(out[0])
    return out


def run_ffmpeg(cmd):
    """Run an ffmpeg command (no stdin); raise a NAMED GraphExecutionError on a
    non-zero exit or a missing ffmpeg. Returns ``cmd`` on success."""
    cmd = _with_resolved_ffmpeg(cmd)
    try:
        proc = otr_proc.run(cmd, stdout=otr_proc.DEVNULL,
                              stderr=otr_proc.PIPE)
    except FileNotFoundError as exc:
        raise GraphExecutionError("ffmpeg not found: %s" % exc)
    if proc.returncode != 0:
        raise GraphExecutionError(
            "ffmpeg failed rc=%s: %s"
            % (proc.returncode,
               (proc.stderr or b"").decode("utf-8", "replace")[-400:]))
    return cmd


def proven_frame_count(out_path, declared, *, ffprobe="ffprobe",
                       preprobed_fields=None):
    """How many frames the CLIP ON DISK holds -- not how many were piped at it.

    ``encode_frames_to_silent_mp4`` used to return ``len(frames)``, the length
    of the array it handed to ffmpeg. For a single-render beat that number IS
    ``CanonicalClip.frame_count``, the integer timing authority the composite
    positions the beat by, so a clip that came out short would drift against
    its own audio behind a clean exit code. Multi-segment beats were already
    covered -- :func:`wan_shared.assemble_beat_segments` decode-counts every
    assembled beat -- and single-render beats were the half left open when the
    M7 sweep landed the colour/stream proof at ``58e288af``.

    THIS DOES NOT PAY A DECODE, which is the whole reason it can be
    unconditional. ``nb_frames`` is the muxer's own record and it comes out of
    the SAME stream read ``ffprobe_clip_fields`` already runs on every emitted
    clip -- the same argument that put width/height in that query. A container
    header can disagree with the picture data on a CONCATENATED file, which is
    exactly why ``assemble_beat_segments`` decodes and must keep decoding; this
    file was written by ONE ffmpeg pass from a rawvideo pipe, where "did the
    muxer write what it was piped" is precisely the question being asked.

    When the container carries no count at all, the proof falls back to the
    DECODE rather than back to the array: paying for a decode in the rare case
    beats returning an unproven number in every case. Measured on this box
    2026-07-28 -- header 37-45ms per clip (that is the ffprobe process, not the
    counting), decode 43-132ms, against real beat renders of 744-842 SECONDS in
    the 2026-07-27 ltx sweep. The cost was never the reason not to do this.

    ``preprobed_fields`` is for a caller that has JUST run
    ``ffprobe_clip_fields`` on this same finished file with the same
    ``ffprobe``: it hands that result in instead of paying for an identical
    second probe. ``None`` (omitted) probes here. An empty mapping is a real
    answer -- probed, no count -- and goes straight to the decode.
    """
    from . import wan_shared as _ws
    if preprobed_fields is None:
        preprobed_fields = _ws.ffprobe_clip_fields(out_path, ffprobe=ffprobe)
    counted = preprobed_fields.get("nb_frames")
    how = "the container's own count"
    if counted is None:
        counted = _ws.ffprobe_counted_frames(out_path, ffprobe=ffprobe)
        how = "a decode (the container recorded no count)"
    if int(counted) != int(declared):
        raise GraphExecutionError(
            "encode wrote %d frame(s) for %r but %d were piped into it (%s). "
            "That number becomes CanonicalClip.frame_count -- the integer "
            "timing authority -- so the beat would drift against its own audio "
            "behind a clean exit code. NO FALLBACK."
            % (int(counted), out_path, int(declared), how))
    return int(counted)


def encode_frames_to_silent_mp4(frames, out_path, fps, *, ffmpeg="ffmpeg",
                                ffprobe="ffprobe", crf=18):
    """Encode a uint8 (B,H,W,3) frame batch to a silent bt709 MP4 via ffmpeg.

    Returns ``(out_path, frame_count)``, where the count is PROVEN against the
    file (:func:`proven_frame_count`) rather than reported from the input
    array. The arg build is tested via ffmpeg_silent_mp4_cmd; this runs the
    encoder (the ffmpeg leaf) and raises a NAMED GraphExecutionError on
    failure."""
    import numpy as np
    frames = np.ascontiguousarray(frames)
    if frames.ndim != 4 or frames.shape[-1] != 3:
        raise GraphExecutionError(
            "expected (B,H,W,3) uint8 frames, got shape %r" % (frames.shape,))
    if frames.shape[0] == 0:
        # ndim==4 is satisfied by a batch of ZERO frames, and ffmpeg accepts
        # the empty pipe and exits 0 -- writing a container with no video
        # stream in it at all. The pre-2026-07-28 encoder then returned a
        # frame_count of 0 for that file and the beat carried on. Refused HERE,
        # by name, rather than one call later where the count proof would find
        # no stream to count and report it in the language of a failed
        # multi-segment ASSEMBLY, which is not what happened.
        raise GraphExecutionError(
            "asked to encode ZERO frames to %r -- there is no clip here to "
            "write or to prove. NO FALLBACK (a 0-frame beat is a planning bug "
            "upstream, not an empty video)." % out_path)
    # Every producer feeds an exact-size uint8 buffer through images_to_uint8,
    # so this guards a future wider-dtype caller: the rawvideo pipe is 8-bit, so
    # float32 sends 4x the bytes for the same frames and ffmpeg consumes them as
    # a different number of frames. The assert names the CAUSE at the point a
    # caller can fix it, and it is cheaper and clearer than making the count
    # check below diagnose a dtype mistake from an arithmetic mismatch.
    if frames.dtype != np.uint8:
        raise GraphExecutionError(
            "expected uint8 frames, got dtype %r (%d bytes per sample): the "
            "rawvideo pipe is 8-bit, so this would send %dx the bytes and the "
            "returned frame_count would describe the array rather than the "
            "clip. Convert with images_to_uint8 first."
            % (frames.dtype, frames.dtype.itemsize, frames.dtype.itemsize))
    b, h, w, _ = frames.shape
    # AN ODD CANVAS IS REFUSED HERE, BY NAME (2026-07-28). yuv420p subsamples
    # chroma 2x2 and cannot encode an odd dimension at all. Rounding to even
    # here would declare a size the pipe does not carry, and ffmpeg would
    # re-slice every row. Measured: (5,63,47,3) wrote a 46x62 clip of skewed
    # pixels and passed the frame count. The fix belongs with whoever chose the
    # canvas, which is why this names them.
    if h % 2 or w % 2:
        raise GraphExecutionError(
            "refusing to encode an ODD canvas %dx%d for %r: yuv420p cannot "
            "represent an odd dimension, and declaring an even size while "
            "piping the real odd rows makes ffmpeg slice every row on the "
            "wrong boundary -- it writes a skewed clip with a clean exit code "
            "and the correct frame count. Fix the CANVAS upstream (round the "
            "render size to even), not the stride. NO FALLBACK."
            % (w, h, out_path))
    cmd = _with_resolved_ffmpeg(
        ffmpeg_silent_mp4_cmd(out_path, w, h, fps, ffmpeg=ffmpeg, crf=crf))
    # STREAMED, FRAME BY FRAME. `communicate(frames.tobytes())` first copied the
    # whole clip into one bytes object (a second full copy of the uint8 clip).
    # Writing each frame's own buffer sends the same bytes in the same order.
    # stderr goes to a FILE: a piped stderr that is not drained while we write
    # stdin can fill its OS buffer, block ffmpeg, and then block us with no
    # exception (the scope_draw encoder documents the same hazard).
    import tempfile
    err_sink = tempfile.TemporaryFile()
    proc = None
    try:
        try:
            proc = otr_proc.popen(cmd, stdin=otr_proc.PIPE,
                                    stdout=otr_proc.DEVNULL, stderr=err_sink)
        except FileNotFoundError as exc:
            raise GraphExecutionError("ffmpeg not found: %s" % exc)
        try:
            for i in range(int(b)):
                proc.stdin.write(memoryview(frames[i]).cast("B"))
        except OSError as exc:
            # ffmpeg quit early; its stderr below says why. Windows can report
            # a closed pipe as EINVAL rather than EPIPE (CPython's own
            # subprocess._stdin_write tolerates both).
            import errno
            if not (isinstance(exc, BrokenPipeError)
                    or exc.errno in (errno.EPIPE, errno.EINVAL)):
                raise
        try:
            proc.stdin.close()
        except OSError:
            pass
        proc.wait()
    except BaseException:
        if proc is not None and proc.poll() is None:
            proc.kill()
            proc.wait()
        err_sink.close()
        raise
    err_sink.seek(0)
    err = err_sink.read()
    err_sink.close()
    if proc.returncode != 0 or not os.path.exists(out_path):
        raise GraphExecutionError(
            "ffmpeg frame encode failed rc=%s: %s"
            % (proc.returncode, (err or b"").decode("utf-8", "replace")[-400:]))
    return out_path, proven_frame_count(out_path, int(b), ffprobe=ffprobe)


# --------------------------------------------------------------------------- #
# Staging inputs into ComfyUI's input dir (the proven legacy LoadImage pattern)
# --------------------------------------------------------------------------- #
def comfy_input_dir():
    """ComfyUI's input directory (where LoadImage / LoadAudio resolve filenames).
    Lazy folder_paths import; falls back to ``<ComfyUI>/input`` headless."""
    try:
        import folder_paths
        return folder_paths.get_input_directory()
    except Exception:  # noqa: BLE001 -- headless fallback
        here = os.path.abspath(__file__)
        comfy = os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.dirname(os.path.dirname(here)))))     # ...\ComfyUI
        return os.path.join(comfy, "input")


def stage_into_comfy_input(src_path, dst_name=None):
    """Copy ``src_path`` into ComfyUI's input dir and return the staged BASENAME.

    The in-process motion engines feed a portrait / audio into the wrapper graph
    by filename (the proven legacy render_humo_batch pattern). Raises a NAMED
    GraphExecutionError on a missing source."""
    import shutil
    if not src_path or not os.path.exists(src_path):
        raise GraphExecutionError("input file missing: %r" % src_path)
    dst_dir = comfy_input_dir()
    os.makedirs(dst_dir, exist_ok=True)
    name = dst_name or os.path.basename(src_path)
    if os.path.basename(name) != name or name in ("", ".", ".."):
        raise GraphExecutionError("staged name %r is not a bare file name" % name)
    # THE DESTINATION IS PROVEN INSIDE THE INPUT DIR, RESOLVED, before the copy
    # (registry policy review, 2026-10-22): a symlink planted at a predictable
    # staged name would otherwise carry this overwrite anywhere on the box.
    try:
        from .._otr_paths import confine_to_output_tree
    except ImportError:  # pragma: no cover -- flat test imports
        from _otr_paths import confine_to_output_tree  # type: ignore
    try:
        dst = confine_to_output_tree(os.path.join(dst_dir, name), "staged input",
                                     roots=[dst_dir])
    except Exception as exc:  # noqa: BLE001 -- one named failure for callers
        raise GraphExecutionError("refusing to stage %r: %s" % (name, exc)) from exc
    shutil.copy2(src_path, dst)
    return name


__all__ = [
    "PIX_FMT", "COLOR_PRIMARIES",
    "WrapperNodeMissing", "GraphExecutionError",
    "node_class_mappings", "resolve_node_class", "resolve_graph_classes",
    "Wire", "run_graph",
    "reclaim_idle_models",
    "quantize_frames_4n1", "even_dim", "images_to_uint8",
    "ffmpeg_silent_mp4_cmd", "ffmpeg_still_motion_cmd", "ffmpeg_lavfi_floor_cmd",
    "ffmpeg_terminal_frame_cmd", "extract_terminal_frame",
    "run_ffmpeg", "encode_frames_to_silent_mp4",
    "comfy_input_dir", "stage_into_comfy_input",
]
