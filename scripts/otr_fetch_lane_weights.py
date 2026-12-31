"""Preflight weight fetcher for the VIDEO lanes -- the one manual step left.

WHY THIS EXISTS. Every OTR video engine is fail-closed: a missing weight is a
NAMED refusal and nothing is fetched at render time. That rule is correct and
this script does not weaken it -- it fetches BEFORE a render, on purpose, when
the operator asks. The writer, image and audio models already auto-download
through the HF cache; the video lanes were the only manual step in the pack.

Kokoro VOICES are deliberately absent: `nodes/_otr_kokoro_voice_prefetch.py`
already fetches them before the first Kokoro episode, and duplicating that
here would write to a second models root the engine does not read.

Every source below is UNGATED (verified against the HF API 2026-08-29): no
account, no licence click, no token -- the native LTX 2.5 stack included,
which comes from ungated mirrors of Lightricks' own gated repo.

Usage:
    python scripts/otr_fetch_lane_weights.py --list
    python scripts/otr_fetch_lane_weights.py haunted
    python scripts/otr_fetch_lane_weights.py minimax_h3 --dry-run
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import os
import sys
import urllib.parse
import urllib.request
from typing import NamedTuple


class WeightSpec(NamedTuple):
    """One fetchable artifact.

    Older lanes predate reproducible source receipts, so ``revision``,
    ``expected_bytes`` and ``expected_sha256`` remain optional for them. New
    promoted lanes must fill all three. Receipt-bearing lanes prove both remote
    identity and landed bytes before the final filename becomes visible to
    ComfyUI.
    """

    repo: str
    path_in_repo: str
    destination: str
    revision: str = "main"
    expected_bytes: int | None = None
    expected_sha256: str | None = None


def _queue_time_pinned_specs() -> dict:
    """``{basename: WeightSpec}`` for every source the queue-time preflight
    fetches at an exact pin (``_PINNED_SOURCES`` in
    ``nodes/_otr_visual_assets.py``).

    ONE SOURCE OF TRUTH. A lane built from this table cannot pin a different
    revision, size or SHA-256 from the one the graph downloads at queue time.
    The module is loaded BY PATH: it imports only the standard library at
    module scope, so this works in a fresh interpreter with no ComfyUI.
    """
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "nodes", "_otr_visual_assets.py")
    spec = importlib.util.spec_from_file_location("_otr_fetch_queue_time_pins", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    out = {}
    for category, repo, filename, revision, size, sha256 in module._PINNED_SOURCES:
        name = filename.rsplit("/", 1)[-1]
        out[name] = WeightSpec(repo, filename, "%s/%s" % (category, name),
                               revision, size, sha256)
    return out


_PINNED = _queue_time_pinned_specs()

#: lane -> list of (hf_repo, path_in_repo, models_subfolder)
#: Sizes in the comments are the real blob sizes read from the HF API.
#: THE PICK LIST. What each lane gives you and what it costs, so a person can
#: choose BEFORE spending the bandwidth instead of discovering the bill after.
#: Sizes are the sum of the per-file figures in LANES below; keep them in step
#: when a lane changes. A wrong number here is worse than no number, because it
#: is the one thing somebody uses to decide.
LANE_INFO = {
    "haunted": (3.65, "AnimateDiff video -- SD1.5 + motion module. The cheapest "
                      "complete video lane."),
    "lightning": (3.14, "AnimateDiff DISTILLED -- SD1.5 + the ByteDance 8-step "
                        "module. Same graph as `haunted` minus the adapter, at "
                        "8 sampler steps and cfg 1.0 instead of 20 and 8.0, so "
                        "8 UNet passes a beat where the golden recipe takes 40. "
                        "The smallest complete video lane in the pack, and the "
                        "reason it exists is Apple Silicon: AnimateDiff renders "
                        "correctly there but was measured at 122-134 s/it. NOTE "
                        "cfg 1.0 means ComfyUI skips the unconditional pass "
                        "entirely, so the negative prompt is inert."),
    "z_image_blackwell": (12.00, "IMAGE model, nvfp4. Blackwell (sm_120) only."),
    "z_image_int8": (13.58, "IMAGE model, int8. Smallest universal precision."),
    "z_image": (19.26, "IMAGE model, bf16. Any NVIDIA; largest download."),
    "stable_audio_3": (3.46, "THE MUSIC MODEL. Sits on the shared path, so "
                             "without it EVERY profile fails at the music node."),
    "ltx_8gb": (16.13, "LTX 2b distilled + T5 encoder. Real video diffusion."),
    "sd15": (1.99, "IMAGE model, SD 1.5 fp16. The 16 GB Mac rows' still engine."),
    "flux3_klein": (10.26, "IMAGE model, FLUX 3 Image Klein int8 + Qwen3-VL-4B "
                           "int8 encoder + Flux 2 VAE. The 8 GB NVIDIA and 24 GB "
                           "foley rows' still engine (FLUX Kommunity License)."),
    "moss_image": (12.67, "IMAGE model, MOSS-Image SFT int8 + its 4-step LoRA + "
                          "Qwen3.5-9B w4a8 encoder + small Flux 2 VAE. The 16 GB "
                          "NVIDIA and 24 GB Mac rows' still engine (Apache-2.0)."),
    "qwen_image_21": (16.10, "IMAGE model, Qwen-Image 2.1 int8 + Qwen3-VL-8B int8 "
                             "encoder + VAE. Opt-in; no shipped workflow selects it "
                             "(Qwen Research License: non-commercial only)."),
    "krea2_turbo": (17.33, "IMAGE model, Krea 2 Turbo int8 + Qwen3-VL-4B int8 encoder "
                           "+ Qwen-Image VAE. Opt-in; no shipped workflow selects it "
                           "(Krea 2 Community License)."),
    "ltx25_16gb": (25.38, "LTX 2.5, mix4x8 DiT + w4a8 encoder + VAEs + "
                                 "upscaler. The 16 GB silent, foley, mime and "
                                 "audio-in lanes all load exactly these."),
    "ltx25_24gb": (32.54, "LTX 2.5, int8 DiT. The 24 GB lanes."),
    "ltx25_blackwell": (24.16, "LTX 2.5, nvfp4 DiT. Blackwell (sm_120) "
                                      "only."),
    "humo": (26.74, "HuMo 14B talking-face lane. Locally episode-proven on "
                    "a 16 GB Blackwell 5080 at 13.06 GiB VRAM / 27.53 GiB "
                    "host RAM; use at least 32 GiB host RAM. Other NVIDIA "
                    "families remain lab candidates until a live receipt."),
    "minimax_h3_video": (38.99, "MiniMax H3 FL2VA (h3_low_video): DiT + NVFP4 "
                                "encoder + video VAE. The encoder is not "
                                "Blackwell-only; 8 GB is unqualified."),
    "minimax_h3_audio_in": (39.55, "MiniMax H3 REF2VA (h3_low_audio_in): the "
                                   "same encoder and video VAE, its own DiT, "
                                   "plus the audio VAE."),
}

#: The least you can install and still render an episode. Everything else is a
#: choice, not a prerequisite.
MINIMUM_HINT = ("haunted + flux3_klein (or one z_image precision) + "
                "stable_audio_3 = about 17-20 GB and one complete episode")


LANES = {
    # ~3.8 GB total. No image model needed: the haunted lane is text_to_video
    # (accepts_still = False), so it also skips z_image entirely.
    #
    # THESE ARE THE v3 WEIGHTS, AND `mm-p_0.5.pth` IS NOT ONE OF THEM. The
    # first version of this bundle fetched mm-p_0.5 and no adapter, which
    # would have handed a fresh user 1.7 GB of the wrong file and left the
    # lane unable to start. The lane is `animatediff15_v3_haunted_video` ->
    # `GhostSignalV3HauntedEngine`, which extends the **V3** engine
    # (`motion_module_name = MM_V3_NAME = "v3_sd15_mm.ckpt"`) and is the one
    # sibling that also sets `lora_name = ADAPTER_V3_NAME`. Read off the
    # classes, not the docs. `mm-p_0.5.pth` belongs to the GOLDEN lane
    # (`GhostSignalEngine`), a different engine this bundle does not install.
    #
    # The adapter is small and easy to skip, and skipping it is not harmless:
    # the haunted lane's whole difference from the clean v3 lane is that LoRA
    # on the model path. Without it the render either fails the artifact check
    # or -- worse -- produces the CLEAN picture while stamping a haunted
    # receipt, which the engine's own docstring calls the one outcome the lane
    # may never produce.
    #
    # guoyww/animatediff is UNGATED (verified against the HF API, gated:False),
    # so both files download with no token and no licence click.
    "haunted": [
        ("Comfy-Org/stable-diffusion-v1-5-archive",
         "v1-5-pruned-emaonly-fp16.safetensors", "checkpoints"),        # 2.0 GB
        # The two pickles fetch only at the pinned commit and SHA-256
        # (_otr_visual_assets._PINNED_SOURCES, registry review 2026-11-29).
        _PINNED["v3_sd15_mm.ckpt"],                                     # 1.67 GB
        _PINNED["v3_sd15_adapter.ckpt"],                                # 0.10 GB
    ],
    # THE LIGHTNING LANE'S OWN BUNDLE, AND IT IS A SEPARATE KEY ON PURPOSE.
    # `animatediff15_lightning_video` shares only the SD1.5 checkpoint with the
    # haunted bundle above; routing it to "haunted" -- the obvious shortcut,
    # since both are AnimateDiff -- would install the v3 module and the v3
    # adapter and NONE of the artifact this lane actually loads. The lane would
    # then fail its byte-floor check against a file that was never fetched,
    # while 1.77 GB of the wrong weights sat on disk looking like success.
    #
    # TWO artifacts, not three. There is no adapter here: ByteDance's own
    # ComfyUI workflow has no LoRA node, and the v3 adapter is v3-PAIRED --
    # see the lane's docstring. Fetching it would be 0.10 GB nobody loads.
    #
    # ByteDance/AnimateDiff-Lightning is CreativeML Open RAIL-M and UNGATED, so
    # the module downloads with no token and no licence click, exactly like the
    # guoyww artifacts above.
    # FULLY PINNED, and on THIS lane the SHA is not belt-and-braces -- it is the
    # only thing that can catch the wrong artifact at all. Upstream publishes
    # 1-step, 2-step, 4-step and 8-step ComfyUI checkpoints that are ALL EXACTLY
    # 908,929,664 bytes, so a byte check cannot distinguish them and the wrong
    # one loads silently, sampling a schedule those weights were not distilled
    # for. Revision + bytes + SHA-256 are what make this bundle reproducible;
    # WeightSpec's own docstring requires all three of a new lane.
    "lightning": [
        WeightSpec(
            "Comfy-Org/stable-diffusion-v1-5-archive",
            "v1-5-pruned-emaonly-fp16.safetensors", "checkpoints",
            revision="9cfd069101959ca3828bf9c04a4419870832b74f",
            expected_bytes=2132696762,
            expected_sha256=(
                "e9476a13728cd75d8279f6ec8bad753a66a1957ca375a1464dc63b37"
                "db6e3916")),                                          # 1.99 GB
        WeightSpec(
            "ByteDance/AnimateDiff-Lightning",
            "animatediff_lightning_8step_comfyui.safetensors",
            "animatediff_models",
            revision="027c893eec01df7330f5d4b733bc9485ee02e8b2",
            expected_bytes=908929664,
            expected_sha256=(
                "5173ea8209053dd5de9b973baefac1801fbe7a433d07fa012266412"
                "1751885cf")),                                         # 0.85 GB
        # THE EXTERNAL DECODER. MIT-licensed and ungated, and pinned to the same
        # three fields as the rest of this bundle. Verified against the file on
        # disk and the Hub API, not copied from a summary.
        WeightSpec(
            "stabilityai/sd-vae-ft-mse-original",
            "vae-ft-mse-840000-ema-pruned.safetensors", "vae",
            revision="629b3ad3030ce36e15e70c5db7d91df0d60c627f",
            expected_bytes=334641190,
            expected_sha256=(
                "735e4c3a447a3255760d7f86845f09f937809baa529c17370d83e4c"
                "3758f3c75")),                                         # 0.31 GB
    ],
    # 26.74 GiB. COMPLETE 14B HuMo recipe: every destination is read from
    # HuMoEngine._loader_names(), and the primary UNET is exactly
    # eng_humo._HUMO_DEFAULT_UNET. This is intentionally Kijai's
    # `...scaled_KJ` file, not Comfy-Org's similarly named humo_17B artifact.
    # That wrong download was a fresh-install breaker: it consumed ~16 GB and
    # the engine still reported not installed.
    #
    # THE ROWS ARE NOT WRITTEN HERE: like the MiniMax H3 stack below, their
    # repo, revision, bytes and SHA-256 are `_PINNED_SOURCES` in
    # nodes/_otr_visual_assets.py, which the canonical graph fetches from at
    # queue time. fetch() verifies the temporary file before os.replace(), so
    # neither a moved upstream ref nor an interrupted transfer can become a
    # loadable final checkpoint.
    "humo": [
        _PINNED["Wan2_1-HuMo-14B_fp8_e4m3fn_scaled_KJ.safetensors"],
        _PINNED["umt5_xxl_fp8_e4m3fn_scaled.safetensors"],
        _PINNED["whisper_large_v3_fp16.safetensors"],
        _PINNED["wan_2.1_vae.safetensors"],
        _PINNED["lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors"],
    ],
    # THE MINIMAX H3 STACK, one lane per DiT like LTX 2.5 below. FL2VA
    # (h3_low_video) loads its DiT, the NVFP4 Qwen3-VL encoder and the video
    # VAE; REF2VA (h3_low_audio_in) loads its own DiT, the same two, and the
    # audio VAE it uses to ENCODE reference audio. The `minimax_h3` bundle
    # fetches both: 63,440,965,087 bytes (59.084 GiB) for all five files.
    #
    # THE ROWS ARE NOT WRITTEN HERE. Their repo, revision, bytes and SHA-256
    # are `_PINNED_SOURCES` in nodes/_otr_visual_assets.py -- the table the
    # canonical graph fetches from at queue time -- so a registry install and
    # this script land the same bytes. The NVFP4 encoder is documented by
    # Comfy-Org as usable without Blackwell. The local receipts are 124 model /
    # 129 canvas frames on a 16 GB card; they do not qualify a physical 8 GB
    # card. No shipped workflow selects either lane.
    # FLUX 3 IMAGE KLEIN (2026-10-18): the 8 GB NVIDIA and 24 GB foley still engine
    # (the 16 GB rows moved to moss_image on 2026-10-19). All
    # three files are `_PINNED_SOURCES` rows -- the two Klein files from the
    # ungated ml-resources mirror (byte-identical to BFL's gated repo), the VAE
    # from the Ideogram 4 repackage with the same SHA-256 -- so this lane and
    # the queue-time preflight cannot pin different bytes.
    "flux3_klein": [
        _PINNED["flux3-image-klein-int8-convrot.safetensors"],
        _PINNED["qwen3vl_4b_int8_convrot.safetensors"],
        _PINNED["flux2-vae.safetensors"],
    ],
    # MOSS-IMAGE SFT (2026-10-19): the 16 GB NVIDIA still engine (operator, by
    # eye, after an A/B against Klein), four steps a still since 2026-12-31. The
    # model, encoder and VAE are Comfy-Org's ungated Apache-2.0 repackage and the
    # LoRA its author's own ungated Apache-2.0 repo; all four are
    # `_PINNED_SOURCES` rows, so this lane and the queue-time preflight cannot
    # pin different bytes.
    "moss_image": [
        _PINNED["moss_image_sft_int8_convrot.safetensors"],
        _PINNED["moss_sft_4step_rank_64_lora_comfyui.safetensors"],
        _PINNED["qwen3.5_9b_w4a8_gptq.safetensors"],
        _PINNED["flux2-vae_small.safetensors"],
    ],
    # QWEN-IMAGE 2.1 (2026-11-22): an opt-in still engine, no shipped workflow
    # selects it. All three files are `_PINNED_SOURCES` rows from Comfy-Org's
    # ungated repackage, so this lane and the queue-time preflight cannot pin
    # different bytes.
    "qwen_image_21": [
        _PINNED["qwen_image_2.1_int8_convrot.safetensors"],
        _PINNED["qwen3vl_8b_int8_convrot.safetensors"],
        _PINNED["qwen_image_2.1_vae_bf16.safetensors"],
    ],
    # KREA 2 TURBO (2026-12-31): an opt-in still engine, no shipped workflow
    # selects it. All three files are `_PINNED_SOURCES` rows; the text encoder is
    # the FLUX 3 Klein one, the same bytes, so a machine that has it keeps it.
    "krea2_turbo": [
        _PINNED["krea2_turbo_int8_convrot.safetensors"],
        _PINNED["qwen3vl_4b_int8_convrot.safetensors"],
        _PINNED["qwen_image_vae.safetensors"],
    ],
    "minimax_h3_video": [
        _PINNED["minimax_h3_fl2va_pruned_int8_convrot.safetensors"],
        _PINNED["qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"],
        _PINNED["minimax_h3_video_vae_fp16.safetensors"],
    ],
    "minimax_h3_audio_in": [
        _PINNED["minimax_h3_ref2va_pruned_int8_convrot.safetensors"],
        _PINNED["qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"],
        _PINNED["minimax_h3_video_vae_fp16.safetensors"],
        _PINNED["minimax_h3_audio_vae_fp32.safetensors"],
    ],
    # THE NATIVE LTX 2.5 STACK, one lane per DiT. Every lane of a card class
    # loads the same five files -- the 16 GB foley lane's mix4x8 DiT is also
    # what the silent, mime and audio-in 16 GB lanes open. All UNGATED
    # (PBUG-20260923-03): the DiT and encoder from joeygambino/LTX-2.5-Quantized,
    # the VAEs and upscaler from yuvraj108c/LTX-2.5 (stored at the repo root,
    # which keeps the HF cache path inside the Windows MAX_PATH budget),
    # byte-identical to Lightricks' own gated copies (same SHA-256). Revisions, sizes and hashes
    # read off the Hub API on 2026-09-25. `nodes/_otr_visual_assets.py`
    # allowlists the same files, so a registry install fetches them at queue
    # time without this script.
    "ltx25_16gb": [
        WeightSpec(
            "joeygambino/LTX-2.5-Quantized",
            "LTX25-distilled-DiT-comfy-mix4x8-13.8GB.safetensors",
            "diffusion_models/LTX25-distilled-DiT-comfy-mix4x8-13.8GB.safetensors",
            "00f505424717d526f7b00f51c415de789c3f661c",
            13_810_250_240,
            "00c0d93a9223a25d78b08dd1828b9846d81b654cf42acb8c209055529d391fba",
        ),
        WeightSpec(
            "joeygambino/LTX-2.5-Quantized",
            "gemma4-12b-ltx25-comfy-w4a8.safetensors",
            "text_encoders/gemma4-12b-ltx25-comfy-w4a8.safetensors",
            "00f505424717d526f7b00f51c415de789c3f661c",
            10_604_342_914,
            "bdd2d205d795b9692d2beea357dd28f3c530cccadcdf88ce64f5d978e3573a68",
        ),
        WeightSpec(
            "yuvraj108c/LTX-2.5",
            "ltx-2.5-video-vae-bf16.safetensors",
            "vae/ltx-2.5-video-vae-bf16.safetensors",
            "9a165b41a60dd72000d756c71c32ff30a52e6ffa",
            1_472_223_346,
            "847e14ca7f3355debca0cea4eaa24ac0fbcdf0061da054ac89ca638a869ddba3",
        ),
        WeightSpec(
            "yuvraj108c/LTX-2.5",
            "ltx-2.5-audio-vae-bf16.safetensors",
            "vae/ltx-2.5-audio-vae-bf16.safetensors",
            "9a165b41a60dd72000d756c71c32ff30a52e6ffa",
            364_866_540,
            "c52733d37f6a7fb7949c3dc0fb468c6cb2169e4d836983a73babb9f0d54837a5",
        ),
        WeightSpec(
            "yuvraj108c/LTX-2.5",
            "ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors",
            "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors",
            "9a165b41a60dd72000d756c71c32ff30a52e6ffa",
            995_778_752,
            "eb5a71fe4068ee87ccdb1c3aa635e547ca76bd2d30ae20ae889f2c325c0677e8",
        ),
    ],
    "ltx25_24gb": [
        WeightSpec(
            "joeygambino/LTX-2.5-Quantized",
            "LTX25-distilled-DiT-comfy-int8.safetensors",
            "diffusion_models/LTX25-distilled-DiT-comfy-int8.safetensors",
            "00f505424717d526f7b00f51c415de789c3f661c",
            21_504_050_168,
            "a9adb1c33604ea90c2023f7855bc5b5300b5156b257a6aa3756a2b34ba8d0326",
        ),
        WeightSpec(
            "joeygambino/LTX-2.5-Quantized",
            "gemma4-12b-ltx25-comfy-w4a8.safetensors",
            "text_encoders/gemma4-12b-ltx25-comfy-w4a8.safetensors",
            "00f505424717d526f7b00f51c415de789c3f661c",
            10_604_342_914,
            "bdd2d205d795b9692d2beea357dd28f3c530cccadcdf88ce64f5d978e3573a68",
        ),
        WeightSpec(
            "yuvraj108c/LTX-2.5",
            "ltx-2.5-video-vae-bf16.safetensors",
            "vae/ltx-2.5-video-vae-bf16.safetensors",
            "9a165b41a60dd72000d756c71c32ff30a52e6ffa",
            1_472_223_346,
            "847e14ca7f3355debca0cea4eaa24ac0fbcdf0061da054ac89ca638a869ddba3",
        ),
        WeightSpec(
            "yuvraj108c/LTX-2.5",
            "ltx-2.5-audio-vae-bf16.safetensors",
            "vae/ltx-2.5-audio-vae-bf16.safetensors",
            "9a165b41a60dd72000d756c71c32ff30a52e6ffa",
            364_866_540,
            "c52733d37f6a7fb7949c3dc0fb468c6cb2169e4d836983a73babb9f0d54837a5",
        ),
        WeightSpec(
            "yuvraj108c/LTX-2.5",
            "ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors",
            "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors",
            "9a165b41a60dd72000d756c71c32ff30a52e6ffa",
            995_778_752,
            "eb5a71fe4068ee87ccdb1c3aa635e547ca76bd2d30ae20ae889f2c325c0677e8",
        ),
    ],
    "ltx25_blackwell": [
        WeightSpec(
            "joeygambino/LTX-2.5-Quantized",
            "LTX25-distilled-DiT-comfy-nvfp4.safetensors",
            "diffusion_models/LTX25-distilled-DiT-comfy-nvfp4.safetensors",
            "00f505424717d526f7b00f51c415de789c3f661c",
            12_499_335_336,
            "a1232b3abfbe8f0ae23f590bd0c07a107c790cf3c8ba0396464027cb1abe8dfc",
        ),
        WeightSpec(
            "joeygambino/LTX-2.5-Quantized",
            "gemma4-12b-ltx25-comfy-w4a8.safetensors",
            "text_encoders/gemma4-12b-ltx25-comfy-w4a8.safetensors",
            "00f505424717d526f7b00f51c415de789c3f661c",
            10_604_342_914,
            "bdd2d205d795b9692d2beea357dd28f3c530cccadcdf88ce64f5d978e3573a68",
        ),
        WeightSpec(
            "yuvraj108c/LTX-2.5",
            "ltx-2.5-video-vae-bf16.safetensors",
            "vae/ltx-2.5-video-vae-bf16.safetensors",
            "9a165b41a60dd72000d756c71c32ff30a52e6ffa",
            1_472_223_346,
            "847e14ca7f3355debca0cea4eaa24ac0fbcdf0061da054ac89ca638a869ddba3",
        ),
        WeightSpec(
            "yuvraj108c/LTX-2.5",
            "ltx-2.5-audio-vae-bf16.safetensors",
            "vae/ltx-2.5-audio-vae-bf16.safetensors",
            "9a165b41a60dd72000d756c71c32ff30a52e6ffa",
            364_866_540,
            "c52733d37f6a7fb7949c3dc0fb468c6cb2169e4d836983a73babb9f0d54837a5",
        ),
        WeightSpec(
            "yuvraj108c/LTX-2.5",
            "ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors",
            "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors",
            "9a165b41a60dd72000d756c71c32ff30a52e6ffa",
            995_778_752,
            "eb5a71fe4068ee87ccdb1c3aa635e547ca76bd2d30ae20ae889f2c325c0677e8",
        ),
    ],
    # ~2.0 GB. THE MAC ROWS' STILL ENGINE: `otr_mac16_still` and
    # `otr_mac16_video` mint their stills on sd15, which loads this one
    # checkpoint through CheckpointLoaderSimple. Ungated; the same file the
    # AnimateDiff lanes open, so a box holding either already has it.
    "sd15": [
        WeightSpec(
            "Comfy-Org/stable-diffusion-v1-5-archive",
            "v1-5-pruned-emaonly-fp16.safetensors",
            "checkpoints/v1-5-pruned-emaonly-fp16.safetensors",
            "9cfd069101959ca3828bf9c04a4419870832b74f",
            2_132_696_762,
            "e9476a13728cd75d8279f6ec8bad753a66a1957ca375a1464dc63b37db6e3916",
        ),
    ],
    # ~16.1 GB. COMPLETE: `eng_ltx_8gb` names exactly these two files, and the
    # destinations are read off its own resolver -- the checkpoint from
    # ("checkpoints",) and the encoder from ("text_encoders", "clip").
    #
    # This lane was added 2026-08-30 after the asset
    # index made the real gap visible: OTR's engines name FILES but almost never
    # name SOURCES. Only three lanes had a recorded provenance, so every other
    # weight on the reference machine had been placed there by hand and could
    # not be obtained by anyone else from anything in the repo. Sizes below were
    # read from the Hub, not estimated.
    #
    # The checkpoint carries the pin the retired download_ltx_0_9_8.ps1 held:
    # the repo commit that carries this weight (HF api, 2025-07-16), its size
    # and its SHA-256. The encoder is unpinned, as it always was.
    "ltx_8gb": [
        WeightSpec(
            "Lightricks/LTX-Video",
            "ltxv-2b-0.9.8-distilled.safetensors", "checkpoints",
            revision="8984fa25007f376c1a299016d0957a37a2f797bb",
            expected_bytes=6340744492,
            expected_sha256=(
                "76aa8c4786af752fa6f951947129d5290c3c6c0b2fadcadea6b5e114"
                "ae2cad8f")),                                          # 6.34 GB
        ("comfyanonymous/flux_text_encoders",
         "t5xxl_fp16.safetensors", "text_encoders"),                    # 9.79 GB
    ],
    # ~3.4 GB. THE MUSIC MODEL, and it blocks far more than a "music lane":
    # OTR_StableAudioTheme runs on the shared path, so a machine without this
    # fails EVERY profile that reaches the music node, about twelve minutes
    # in, after the script, cast and voices are already done.
    #
    # USE THE COMFY-ORG REPACKAGE, NOT STABILITY'S RAW REPO -- and note the
    # engine's own error message says exactly this ("fetch Comfy-Org/
    # stable-audio-3").
    #
    # The raw repo LOOKS right and fails at render time. Its checkpoint is
    # byte-identical (2,270,384,940 either way), but its text encoder is not:
    #
    #   stabilityai .../t5gemma-b-b-ul2/model.safetensors   1,183,022,944
    #   Comfy-Org   .../t5gemma_b_b_ul2.safetensors         1,187,264,003
    #                                             difference     4,241,003
    #
    # which is exactly the size of `tokenizer.model` in the raw repo. ComfyUI's
    # SA3 CLIP wants the SentencePiece model EMBEDDED in the state dict as
    # `spiece_model` (see comfy/text_encoders/sa3.py and spiece_tokenizer.py);
    # the raw safetensors has no such key, so the loader reaches the file-path
    # branch, finds nothing, and raises a bare `ValueError: invalid tokenizer`
    # from deep inside sd1_clip -- a message that names neither SA3 nor the
    # missing tokenizer. Both repos are ungated, so there is no reason to prefer
    # the raw one.
    # ~19.3 GB. THE DEFAULT IMAGE ENGINE: a machine without it fetches video
    # weights and then dies at OTR_ImageGenDispatcher with 'z_image_turbo
    # diffusion model not found'. It is the `image` value for EVERY class in
    # the machine
    # matrix, so a missing image model fails far more lanes than a missing
    # video model does. bf16 is the universal choice: the adapter RANKS
    # installed z_image_turbo*.safetensors nvfp4 > fp8 > bf16, so a Blackwell
    # box that also fetches `z_image_blackwell` gets the faster file
    # automatically and this one simply stops being chosen.
    "z_image": [
        ("Comfy-Org/z_image_turbo",
         "split_files/diffusion_models/z_image_turbo_bf16.safetensors",
         "diffusion_models"),                                       # 11.46 GB
        ("Comfy-Org/z_image_turbo",
         "split_files/text_encoders/qwen_3_4b.safetensors",
         "text_encoders"),                                          # 7.49 GB
        ("Comfy-Org/z_image_turbo",
         "split_files/vae/ae.safetensors", "vae"),                  # 0.31 GB
    ],
    # ~12.0 GB. Blackwell (sm_120) only -- nvfp4 needs hardware fp4 and an
    # 8 GB 4060 (sm_89) cannot execute it. Fetch this INSTEAD of `z_image` on
    # such a card, never as well: the ranking prefers nvfp4 whenever it is
    # present, so installing it on a card that cannot run it makes the engine
    # choose the one file that fails. CLIP and VAE are not ranked -- they
    # resolve by exact filename -- so they are the same two files either way.
    # ~13.6 GB. The smallest UNIVERSAL precision -- smaller download and less
    # offload pressure than bf16, on any NVIDIA card.
    #
    # It is NOT a fits/does-not-fit choice. z_image_turbo is the low-VRAM lane
    # and is proven at 8 GB (the 4060, nine published episodes); the adapter
    # offloads the text encoder before the diffusion peak. A reading of
    # 19.3 GB memory.used on a 20 GB card was briefly mistaken here for a
    # requirement -- it was ComfyUI expanding into free memory, and the 8 GB
    # proof already contradicted it.
    #
    # The TEXT ENCODER is the full qwen_3_4b, not the fp8 variant, and that is
    # deliberate: the CLIP is NOT ranked -- it resolves by the exact filename
    # `qwen_3_4b.safetensors` unless OTR_ZIMAGE_CLIP is set -- so shipping
    # qwen_3_4b_fp8_mixed alone would resolve to nothing on a machine whose
    # owner never set that variable.
    #
    # Fetch this INSTEAD of `z_image`, never alongside it: the DiT ranking is
    # nvfp4 > fp8 > bf16 > other, and `z_image_turbo_int8_convrot` matches
    # none of the first three, so it sorts LAST. With bf16 also present the
    # ranking picks bf16 and the saving is lost.
    "z_image_int8": [
        ("Comfy-Org/z_image_turbo",
         "split_files/diffusion_models/z_image_turbo_int8_convrot.safetensors",
         "diffusion_models"),                                       # 5.78 GB
        ("Comfy-Org/z_image_turbo",
         "split_files/text_encoders/qwen_3_4b.safetensors",
         "text_encoders"),                                          # 7.49 GB
        ("Comfy-Org/z_image_turbo",
         "split_files/vae/ae.safetensors", "vae"),                  # 0.31 GB
    ],
    "z_image_blackwell": [
        ("Comfy-Org/z_image_turbo",
         "split_files/diffusion_models/z_image_turbo_nvfp4.safetensors",
         "diffusion_models"),                                       # 4.20 GB
        ("Comfy-Org/z_image_turbo",
         "split_files/text_encoders/qwen_3_4b.safetensors",
         "text_encoders"),                                          # 7.49 GB
        ("Comfy-Org/z_image_turbo",
         "split_files/vae/ae.safetensors", "vae"),                  # 0.31 GB
    ],
    # THE BASE CHECKPOINT, NOT THE POST-TRAINED ONE (2026-09-12). The engine
    # prefers the base file because it is the only one whose cfg and negative
    # prompt do anything (PBUG-20260912-03); fetching the post-trained file
    # here handed every fresh install the checkpoint the fix exists to escape.
    # Same repo, same byte count, one word.
    "stable_audio_3": [
        ("Comfy-Org/stable-audio-3",
         "checkpoints/stable_audio_3_small_music_base.safetensors",
         "checkpoints"),                                                 # 2.27 GB
        ("Comfy-Org/stable-audio-3",
         "text_encoders/t5gemma_b_b_ul2.safetensors",
         "text_encoders"),                                               # 1.19 GB
    ],
}

#: Convenience bundles: everything a named profile needs that is not already
#: auto-fetched by transformers (writer, musicgen) on first use, plus
#: `minimax_h3`, the complete five-file H3 stack both H3 lanes load.
BUNDLES = {
    "otr_8gb_animatediff": ["haunted"],
    "minimax_h3": ["minimax_h3_video", "minimax_h3_audio_in"],
}


def models_root() -> str:
    """Where weights live, resolved in a way that cannot silently be wrong.

    Order: an EXPLICIT environment setting wins outright, because an operator
    who names a path means it and should not be overridden by an import that
    may or may not succeed; then the pack's models-root owner, which needs
    ComfyUI's own `folder_paths` and so raises when this script is run
    standalone, exactly as its own README invocation says to (a bare
    `except Exception` must not turn that into a silent hardcoded
    `C:\\ComfyUI-Models` on a machine that never saw a C: drive); then the
    sibling `models/` of a ComfyUI checkout. The last resort announces itself
    on stderr instead of pretending to be an answer.
    """
    for var in ("OTR_COMFYUI_MODELS_ROOT", "COMFYUI_MODELS_ROOT"):
        explicit = os.environ.get(var)
        if explicit:
            return explicit

    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if here not in sys.path:
        sys.path.insert(0, here)
    try:
        from nodes._otr_models_root import _models_root
        return str(_models_root())
    except Exception:
        pass

    # A ComfyUI checkout puts custom_nodes/ beside models/, so when this pack
    # sits where it is installed the sibling directory IS the answer and needs
    # no environment variable at all. This is what makes the common Linux and
    # Docker case work out of the box.
    sibling = os.path.join(os.path.dirname(os.path.dirname(here)), "models")
    if os.path.isdir(sibling):
        return sibling

    sys.stderr.write(
        "[otr-fetch] could not resolve a models root: no env pin, no folder\n"
        "  named in ComfyUI's model-paths config, and no models/ directory\n"
        "  beside this checkout. Set OTR_COMFYUI_MODELS_ROOT to your ComfyUI\n"
        "  models directory, e.g.\n"
        "    OTR_COMFYUI_MODELS_ROOT=/root/ComfyUI/models %s ...\n"
        % os.path.basename(sys.argv[0] or "otr_fetch_lane_weights.py")
    )
    raise SystemExit(2)


def human(n: float) -> str:
    return "%.2f GB" % (n / 1073741824.0)


#: Extensions that mark the third manifest element as a full destination PATH
#: rather than a bare folder.
_WEIGHT_SUFFIXES = (".safetensors", ".ckpt", ".pth", ".bin", ".onnx")


def weight_spec(entry) -> WeightSpec:
    """Normalize a legacy three-tuple or a receipt-bearing WeightSpec."""
    if isinstance(entry, WeightSpec):
        return entry
    if len(entry) != 3:
        raise ValueError("lane artifact rows must be WeightSpec or legacy 3-tuples")
    return WeightSpec(*entry)


def destination_path(root: str, entry) -> str:
    """Return the exact final path this manifest row lands on."""
    spec = weight_spec(entry)
    if spec.destination.endswith(_WEIGHT_SUFFIXES):
        return os.path.join(root, *spec.destination.replace("\\", "/").split("/"))
    return os.path.join(root, spec.destination,
                        spec.path_in_repo.rsplit("/", 1)[-1])


def _sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            block = fh.read(8 * 1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _validate_file(path: str, entry, *, verify_hash: bool) -> tuple[bool, str]:
    spec = weight_spec(entry)
    try:
        actual_bytes = os.path.getsize(path)
    except OSError:
        return False, "missing"
    if spec.expected_bytes is not None and actual_bytes != spec.expected_bytes:
        return False, "wrong bytes %d != %d" % (actual_bytes, spec.expected_bytes)
    if spec.expected_bytes is None and actual_bytes <= 1_000_000:
        return False, "file is too small (%d bytes)" % actual_bytes
    if verify_hash and spec.expected_sha256:
        actual_sha = _sha256_file(path)
        if actual_sha.lower() != spec.expected_sha256.lower():
            return False, "SHA-256 %s != %s" % (actual_sha, spec.expected_sha256)
    return True, "%d bytes%s" % (
        actual_bytes, ", SHA-256 verified" if verify_hash and spec.expected_sha256 else "")


def _already_present(root, entry, *, verify_hash=False):
    """Is this exact file on disk already?

    So the pick list can say what you ALREADY have. Someone choosing what to
    download needs to see that half a lane is present, not be told a size and
    left to guess whether they would be paying it again. Mirrors the naming
    rule in fetch(): a destination ending in a weight suffix names the file.
    """
    ok, _detail = _validate_file(
        destination_path(root, entry), entry, verify_hash=verify_hash)
    return ok


def fetch(entry, root: str, dry_run: bool) -> bool:
    """Fetch one manifest row into its exact destination.

    Some engines look for names upstream does not use -- Stability's own
    Stable Audio 3 repos ship ``model.safetensors`` and OTR asks for
    ``stable_audio_3_small_music_base.safetensors`` -- so a row can name the
    final file directly. A bare directory such as
    ``"checkpoints"`` keeps the legacy behaviour of taking the upstream
    basename, which is what every pre-existing lane row relies on.
    """
    spec = weight_spec(entry)
    dest = destination_path(root, spec)
    dest_dir = os.path.dirname(dest)
    name = os.path.basename(dest)
    url = "https://huggingface.co/%s/resolve/%s/%s" % (
        spec.repo,
        urllib.parse.quote(spec.revision, safe=""),
        urllib.parse.quote(spec.path_in_repo, safe="/"),
    )

    present, present_detail = _validate_file(dest, spec, verify_hash=True)
    if present:
        print("  PRESENT  %-52s %s" % (name[:52], present_detail))
        return True
    if os.path.isfile(dest):
        print("  MISMATCH %-52s %s" % (name[:52], present_detail))
    if dry_run:
        print("  WOULD GET %-51s <- %s@%s" %
              (name[:51], spec.repo, spec.revision))
        return True

    os.makedirs(dest_dir, exist_ok=True)
    tmp = dest + ".part"
    print("  FETCHING %-52s <- %s@%s" %
          (name[:52], spec.repo, spec.revision), flush=True)
    try:
        # Download to .part and rename only on success, so an interrupted
        # fetch never leaves a truncated file the engine would load.
        urllib.request.urlretrieve(url, tmp)
        valid, detail = _validate_file(tmp, spec, verify_hash=True)
        if not valid:
            raise ValueError("download integrity check failed: %s" % detail)
        os.replace(tmp, dest)
        print("  OK       %-52s %s" % (name[:52], detail))
        return True
    except Exception as exc:
        for leftover in (tmp,):
            try:
                os.remove(leftover)
            except OSError:
                pass
        print("  FAILED   %-52s %s" % (name[:52], str(exc)[:60]))
        return False


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("lane", nargs="?", help="lane to fetch (see --list)")
    ap.add_argument("--list", action="store_true", help="list known lanes")
    ap.add_argument("--dry-run", action="store_true",
                    help="say what would be fetched, download nothing")
    args = ap.parse_args()

    if args.list or not args.lane:
        root = models_root()
        print("PICK WHAT YOU NEED. Nothing here is fetched unless you name it.")
        print("  %-20s %8s %7s  %s"
              % ("lane", "size", "on disk", "what it gives you"))
        print("  " + "-" * 96)
        for lane, files in LANES.items():
            gb, what = LANE_INFO.get(lane, (0.0, ""))
            # Listing is intentionally cheap: exact byte count when supplied,
            # never a multi-gigabyte SHA pass. Naming a lane performs the full
            # hash verification before it reports PRESENT.
            have = sum(1 for entry in files if _already_present(root, entry))
            mark = "all" if have == len(files) else "%d/%d" % (have, len(files))
            size = ("%.1f GB" % gb) if gb else "varies"
            print("  %-20s %8s %7s  %s" % (lane, size, mark, what[:52]))
            if len(what) > 52:
                print("  %-37s  %s" % ("", what[52:110]))
        print("")
        print("  minimum for one episode: %s" % MINIMUM_HINT)
        print("")
        print("bundles (several lanes under one name):")
        for b, lanes in BUNDLES.items():
            print("  %-24s = %s" % (b, " + ".join(lanes)))
        return 0

    if args.lane in BUNDLES:
        lanes = BUNDLES[args.lane]
    elif args.lane in LANES:
        lanes = [args.lane]
    else:
        print("unknown lane %r; try --list" % args.lane)
        return 2

    root = models_root()
    print("models root: %s" % root)
    print("target: %s -> %s" % (args.lane, ", ".join(lanes)))
    ok = True
    # Lanes in one bundle can share files (both H3 lanes load the same
    # encoder and video VAE), so each destination is fetched and hashed once.
    seen = set()
    for lane in lanes:
        for entry in LANES[lane]:
            dest = destination_path(root, entry)
            if dest in seen:
                continue
            seen.add(dest)
            ok = fetch(entry, root, args.dry_run) and ok
    print("DONE" if ok else "INCOMPLETE -- see failures above")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
