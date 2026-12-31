"""Pre-writer native visual-weight readiness for the shipped canonical graph.

No model imports or network at module import. Only the allowlisted files in
``_SOURCES`` below can be fetched: the z_image_turbo, ltx_8gb, stable_audio_3,
sd15 and lumina_image weights (the Flux ae VAE is the z_image row), the native
LTX 2.5 and AnimateDiff lane weights (AnimateDiff's SD 1.5 checkpoint is the sd15
row), and -- at an exact pinned revision -- the two MiniMax H3 lanes' weights,
the Ideogram 4 and Flux.1-dev image weights, the HuMo tiers' weights, and the
Comfy-native Gemma 4 writer's text encoder. The list is the count; this
paragraph deliberately does not repeat a total that would drift.
Existing native loader choices are preserved, not rehash-qualified, and
readiness is NOT a claim of GPU/render compatibility. Other engines keep
their existing adapter checks with explicit uncovered logs.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
import re
import time

log = logging.getLogger(__name__)

#: SOURCES FETCHED AT AN EXACT PIN: ``(category, repo, filename, revision,
#: bytes, sha256)``. Every other row in ``_SOURCES`` pins whatever commit the
#: Hub serves at queue time and verifies against that commit's own LFS SHA-256;
#: a row here is requested at THIS revision and refused unless the Hub still
#: serves exactly these bytes (``_pin_metadata``). The rows are appended to
#: ``_SOURCES`` below, so this table is the only place their names live.
#: ``scripts/otr_fetch_lane_weights.py`` builds its H3 lanes from it, so the
#: dev-tree fetcher and the queue-time preflight cannot pin different bytes.
#:
#: MINIMAX H3, added 2026-09-26 (operator: "keep them as long as they are auto
#: download"; "MiniMax 3 is popular, so people have it"). The five files the two
#: H3 lanes load: FL2VA and REF2VA DiTs, the NVFP4 Qwen3-VL encoder and video
#: VAE they share, and the audio VAE only REF2VA loads. Comfy-Org/MiniMax-H3 is
#: public and ungated (anonymous 302 on this revision, measured 2026-09-25).
#: Revision, sizes and hashes are the ones the lane-19/20 receipts were
#: measured on. Each lane asks for its own files through ``_weight_rows()``, so
#: h3_low_video never pulls the REF2VA DiT or the audio VAE.
_PINNED_SOURCES = (
    ("diffusion_models", "Comfy-Org/MiniMax-H3",
     "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors",
     "4cc1d817b6184899b41293954329f576cb5ae86b", 20_970_379_616,
     "e889202c41dafb67b10d67b97f0d8541508036a6090af23425a5c2615d03c47a"),
    ("diffusion_models", "Comfy-Org/MiniMax-H3",
     "diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors",
     "4cc1d817b6184899b41293954329f576cb5ae86b", 20_970_379_616,
     "9255f52b6677845ad238f20dfaafa94727053694127ab7f255c048f0f9365779"),
    ("text_encoders", "Comfy-Org/MiniMax-H3",
     "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
     "4cc1d817b6184899b41293954329f576cb5ae86b", 15_687_142_551,
     "35a88d51044231fe332301d7a62aa81e3f2cba62febeb446e2c1e3e0ef76f2c6"),
    ("vae", "Comfy-Org/MiniMax-H3",
     "vae/minimax_h3_video_vae_fp16.safetensors",
     "4cc1d817b6184899b41293954329f576cb5ae86b", 5_207_808_496,
     "7c1f131492e7eddacaac9069a61b81bdd39de5cc96561e677c5eab1cdce5e522"),
    ("vae", "Comfy-Org/MiniMax-H3",
     "vae/minimax_h3_audio_vae_fp32.safetensors",
     "4cc1d817b6184899b41293954329f576cb5ae86b", 605_254_808,
     "8e505d95dd1561d47abd43d4238fd40d9bb1ae9e147ed0a4cba778d76ae4db48"),
    # THE COMFY-NATIVE GEMMA 4 WRITER (plan row 0n, 2026-09-26). Not a video
    # weight: the writer's own text model, which ComfyUI loads through the stock
    # CLIPLoader from `text_encoders`. It rides this table because the pinned
    # fetch, the progress bar and the native re-resolve are exactly what a
    # stranger's first episode needs, and a second downloader would be a second
    # thing to get wrong. Separate from the LTX 2.5 Gemma encoder file: the two
    # share a folder, not an identity. Pin read from the Hub API, token-less
    # (gated False); _otr_comfy_textgen_backend names the same file.
    ("text_encoders", "Comfy-Org/gemma-4",
     "text_encoders/gemma4_e2b_it_int8_convrot.safetensors",
     "63d0f7c476756b88910170c1df75e2384ea1af31", 5_199_997_904,
     "efeca0fcad2f863e5ed0a75e3af952b72bc963604c1dda6d20aee87a32b17566"),
    # The larger native writers (same repo, same revision; the backend's
    # NATIVE_WRITER_FILES names the same files).
    ("text_encoders", "Comfy-Org/gemma-4",
     "text_encoders/gemma4_e4b_it_int8_convrot.safetensors",
     "63d0f7c476756b88910170c1df75e2384ea1af31", 8_090_965_702,
     "974d0c838ef4ac1a989b06ccb4e57691c21b6270dd8e345ffa7531f9388f117c"),
    ("text_encoders", "Comfy-Org/gemma-4",
     "text_encoders/gemma4_12b_int8_convrot.safetensors",
     "63d0f7c476756b88910170c1df75e2384ea1af31", 12_055_234_634,
     "bf77dc0b435c487a638909d8f2ccf5a7e4c9838e7bc56545ea6e251a603c5793"),
    # IDEOGRAM 4, added 2026-09-29 (operator: "all of our models should be
    # auto-download ability"). Comfy-Org/Ideogram-4 is public and ungated
    # (Hub API gated:false at this revision). Two precisions of each ladder
    # rung the adapter can pick with nothing installed: nvfp4 for a Blackwell
    # card, fp8 for any other NVIDIA card (ideogram4_local._default_for_this_card).
    # int8 is not fetched: the repo has no int8 text encoder, and fp8 already
    # serves every card nvfp4 does not.
    ("diffusion_models", "Comfy-Org/Ideogram-4",
     "diffusion_models/ideogram4_nvfp4_mixed.safetensors",
     "2aa6c75ce6d5fabded0ca4d0f76abbfaf8edc87d", 5_490_550_037,
     "e7923b4b0a1129ae5afcc09e63046185688c8b09eb9a1a748cccdbde5d381609"),
    ("diffusion_models", "Comfy-Org/Ideogram-4",
     "diffusion_models/ideogram4_unconditional_nvfp4_mixed.safetensors",
     "2aa6c75ce6d5fabded0ca4d0f76abbfaf8edc87d", 5_490_550_037,
     "639e37bd1dd7ee35e23c7cfccf93a518ddc7f4587818956ec42b31e659fd6ac0"),
    ("text_encoders", "Comfy-Org/Ideogram-4",
     "text_encoders/qwen3vl_8b_nvfp4.safetensors",
     "2aa6c75ce6d5fabded0ca4d0f76abbfaf8edc87d", 6_305_221_764,
     "e462e9e0c3b9313ae17f82040d7c77beb92d7aef3e40692d7803228dab7c3b98"),
    ("diffusion_models", "Comfy-Org/Ideogram-4",
     "diffusion_models/ideogram4_fp8_scaled.safetensors",
     "2aa6c75ce6d5fabded0ca4d0f76abbfaf8edc87d", 9_280_741_285,
     "49a946f1b0f8bcf5eab7d3b1ecc7b453c104e034cb1b592032745692724bd306"),
    ("diffusion_models", "Comfy-Org/Ideogram-4",
     "diffusion_models/ideogram4_unconditional_fp8_scaled.safetensors",
     "2aa6c75ce6d5fabded0ca4d0f76abbfaf8edc87d", 9_280_741_293,
     "9b359007dae162cca7591d00868feea733eb7c56e56e3a214a4d5a9a2a07cd60"),
    ("text_encoders", "Comfy-Org/Ideogram-4",
     "text_encoders/qwen3vl_8b_fp8_scaled.safetensors",
     "2aa6c75ce6d5fabded0ca4d0f76abbfaf8edc87d", 10_588_637_512,
     "4ba424cf62e51392e4d1a39933e803706f4e823c1065f36aaf149c6453f66bcd"),
    ("vae", "Comfy-Org/Ideogram-4", "vae/flux2-vae.safetensors",
     "2aa6c75ce6d5fabded0ca4d0f76abbfaf8edc87d", 336_211_292,
     "868fe7b343cc8f3a19dbcfcafbc3d5f888802be3f89bd81b65b3621a066ce8f3"),
    # FLUX 3 IMAGE KLEIN, added 2026-10-18 (operator: add it as an optional
    # still-image dropdown, auto-download proven BEFORE it is baked into any
    # workflow JSON). BFL's own repos are GATED (HTTP 401 without a token), so the
    # pack fetches from the ungated third-party mirror ml-resources/
    # flux-3-image-klein-comfy (Hub API gated:false, anonymous 302, 2026-10-18).
    # It is a straight copy: for every file under diffusion_models/,
    # text_encoders/ and vae/ the mirror's git blob id and size equal BFL's gated
    # repo's (the blob id is the hash of the LFS pointer, which embeds the
    # SHA-256), and its LICENSE.md / NOTICE.md are the same blobs. The int8
    # ConvRot pair is the smallest universal precision (nvfp4 is Blackwell-only).
    # The Flux 2 VAE is NOT a new row: `vae/flux2-vae.safetensors` above carries
    # the identical SHA-256 (868fe7b3...) from the Ideogram 4 repackage, and
    # MANIFEST is keyed on (category, basename).
    # LICENCE: FLUX Kommunity License v1.0 -- apple/FLUX3_KLEIN_LICENSE_ATTESTATION.md.
    ("diffusion_models", "ml-resources/flux-3-image-klein-comfy",
     "diffusion_models/flux3-image-klein-int8-convrot.safetensors",
     "3ba0f7064cbb1666a71e2820d3cc5c2273bb6cd0", 5_827_874_779,
     "847d8933548afd93df4af2cac2498e70891bf28d9dae06d695f536992e168fe2"),
    ("text_encoders", "ml-resources/flux-3-image-klein-comfy",
     "text_encoders/qwen3vl_4b_int8_convrot.safetensors",
     "3ba0f7064cbb1666a71e2820d3cc5c2273bb6cd0", 4_858_559_240,
     "32de113cbf8282b02cbff0794b637b9d6676da09314a1db5a30bcea9bf4ee01c"),
    # MOSS-IMAGE SFT, added 2026-10-19; the 16 GB NVIDIA graphs' still engine
    # since 7a8bdce8. Comfy-Org/MOSS-Image is Comfy's own repackage of OpenMOSS-
    # Team's Apache-2.0 weights: public and ungated (Hub API gated:false, tag
    # license:apache-2.0, read 2026-10-19). The int8 ConvRot SFT model and the
    # w4a8 GPTQ Qwen3.5-9B encoder are the files Comfy's own template loads.
    # The VAE is a NEW row, not the Ideogram 4 one above: `flux2-vae_small` is a
    # different file (249,521,340 bytes, its own SHA-256) from `flux2-vae`.
    ("diffusion_models", "Comfy-Org/MOSS-Image",
     "diffusion_models/moss_image_sft_int8_convrot.safetensors",
     "3284a1dbb351e3396d70f39f2a71cbf6ed2ef1bb", 5_413_698_958,
     "b4d1475bc7eeffd7b809e82ea13a1fba1fb85c4e18365af3813722faa5c0fe4f"),
    ("text_encoders", "Comfy-Org/MOSS-Image",
     "text_encoders/qwen3.5_9b_w4a8_gptq.safetensors",
     "3284a1dbb351e3396d70f39f2a71cbf6ed2ef1bb", 7_343_591_088,
     "4cc6a1543ad2061806da46f35f90cadb4801dcba246c44782cf42ec0feb6407c"),
    ("vae", "Comfy-Org/MOSS-Image", "vae/flux2-vae_small.safetensors",
     "3284a1dbb351e3396d70f39f2a71cbf6ed2ef1bb", 249_521_340,
     "d8d52ba036475f5fb07c8b435e176d3d97ebfa82f0d1a1c317f9cc1e25bd013b"),
    # The 4-step LoRA that recipe runs on since 2026-12-31: Apache-2.0, public
    # and ungated (Hub API gated:false, read 2026-12-31). This is the author's
    # ComfyUI file, not the diffusers one beside it.
    ("loras", "lvladikov/MOSS-SFT-Distill-4step-LoRA",
     "moss_sft_4step_rank_64_lora_comfyui.safetensors",
     "a4d7d0e0fdb301ff373ef5db0dc3a51294d6a18c", 594_633_680,
     "173c30d319b18d7dfda78e53883a8953d747696a5ad17dae06d389891c0c5628"),
    # QWEN-IMAGE 2.1, added 2026-11-22 (operator: "an image model can fulfil
    # announcer, character or music slot"). Comfy-Org/Qwen-Image-2.1 is Comfy's
    # own repackage of Alibaba Qwen's weights: public and ungated (Hub API
    # gated:false, read 2026-11-22). The int8 ConvRot model and the Qwen3-VL-8B
    # int8 ConvRot encoder are the files Comfy's own t2i template loads. All three
    # SHA-256s were also recomputed from the downloaded bytes on the 5080.
    # LICENCE: Qwen RESEARCH LICENSE AGREEMENT, non-commercial only --
    # apple/QWEN_IMAGE_21_LICENSE_ATTESTATION.md. The longest HF cache tail is 141
    # characters, inside the 162 that _otr_hf_env.py budgets for MAX_PATH.
    ("diffusion_models", "Comfy-Org/Qwen-Image-2.1",
     "diffusion_models/qwen_image_2.1_int8_convrot.safetensors",
     "aacf31a6d48e707f352ecba714cee0680da3479b", 7_256_783_064,
     "cb74113cb03faecd79611b01fd7fd642f0aa60d6f0b95086abee214d75eaa57d"),
    ("text_encoders", "Comfy-Org/Qwen-Image-2.1",
     "text_encoders/qwen3vl_8b_int8_convrot.safetensors",
     "aacf31a6d48e707f352ecba714cee0680da3479b", 9_350_798_360,
     "8bfd0f6e12abf2d2d697ecc888e5e90b0d6741d6708f05799f53afa560452e8f"),
    ("vae", "Comfy-Org/Qwen-Image-2.1", "vae/qwen_image_2.1_vae_bf16.safetensors",
     "aacf31a6d48e707f352ecba714cee0680da3479b", 675_509_688,
     "bb21f7473051e1ac368515dd3f2e15cd44d7a11748ee8823e1ddca3e4876b7c9"),
    # KREA 2 TURBO, added 2026-12-31 (operator: "Add Krea 2", opt-in beside
    # moss_image). Comfy-Org/Krea-2 is Comfy's own repackage: public and ungated
    # (Hub API gated:false, read 2026-12-31), where Krea's own repo is gated. The
    # int8 ConvRot model is the file Comfy's own int8 template loads. Both SHA-256s
    # were recomputed from the downloaded bytes on the 5080. The text encoder is
    # NOT a new row: `text_encoders/qwen3vl_4b_int8_convrot.safetensors` above
    # carries the identical SHA-256 (32de113c...) from the FLUX 3 Klein mirror.
    # LICENCE: Krea 2 Community License v.1 -- apple/KREA2_LICENSE_ATTESTATION.md.
    ("diffusion_models", "Comfy-Org/Krea-2",
     "diffusion_models/krea2_turbo_int8_convrot.safetensors",
     "588feaf955b08b9ac4723eeb751752ab045dba71", 13_492_686_496,
     "8e4eeda70dd5037ab1ba2bef6b417f9f901e26093117cf397f741fc1fdaaf3f1"),
    ("vae", "Comfy-Org/Krea-2", "vae/qwen_image_vae.safetensors",
     "588feaf955b08b9ac4723eeb751752ab045dba71", 253_806_246,
     "a70580f0213e67967ee9c95f05bb400e8fb08307e017a924bf3441223e023d1f"),
    # FLUX.1-DEV, added 2026-09-29 for the same directive. The all-in-one fp8
    # checkpoint flux_gen1 loads through CheckpointLoaderSimple (model, CLIP
    # and VAE in one file). Comfy-Org/flux1-dev is public and ungated, unlike
    # black-forest-labs/FLUX.1-dev; the 5080's installed copy has this exact
    # SHA-256.
    ("checkpoints", "Comfy-Org/flux1-dev", "flux1-dev-fp8.safetensors",
     "83c446ef27a6ac1e9e36ecf13257283aa12cf22a", 17_246_524_772,
     "8e91b68084b53a7fc44ed2a3756d821e355ac1a7b6fe29be760c1db532f3d88a"),
    # HUMO, added 2026-09-29 for the same directive. The 14B tiers' five files
    # (the pins scripts/otr_fetch_lane_weights.py carried alone until now, and
    # which it now reads from here) and the 1.7B tiers' own DiT; the 1.7B
    # tiers share the encoder, VAE and Whisper and run without the LoRA. All
    # five repos are public and ungated. The 14B DiT is deliberately Kijai's
    # `..._scaled_KJ` file, the one eng_humo._HUMO_DEFAULT_UNET loads.
    ("diffusion_models", "Kijai/WanVideo_comfy_fp8_scaled",
     "HuMo/Wan2_1-HuMo-14B_fp8_e4m3fn_scaled_KJ.safetensors",
     "033a4e487f60220b3d6e469599a6aebc46e13cee", 17_892_294_098,
     "a67ed82a7c008892f9192cdc5b23bbfe2e2a8e2f87d0b5b8dfb0226fafec022d"),
    ("diffusion_models", "Comfy-Org/HuMo_ComfyUI",
     "split_files/diffusion_models/humo_1.7B_fp16.safetensors",
     "14c03e404cf05c4b334805f58942b463aeae9a22", 3_483_511_088,
     "3f8c08e7db17e807397b9a9ed9d9b28a6e42c8083029395674e95544191b1b15"),
    # The UMT5 encoder comes from a byte-identical mirror that keeps it at the
    # repo root, for the reason the LTX 2.5 rows use one: Comfy-Org's
    # `Wan_2.1_ComfyUI_repackaged/split_files/text_encoders/` copy (same
    # SHA-256) puts the HF cache tail at 165 characters, past the 162 that
    # _otr_hf_env.py budgets for Windows MAX_PATH. Here it is 134.
    ("text_encoders", "theunlikely/wan2.1-i2v-720p-fp8",
     "umt5_xxl_fp8_e4m3fn_scaled.safetensors",
     "b62c979714abecaa67814d8b9d081804ec508f0f", 6_735_906_897,
     "c3355d30191f1f066b26d93fba017ae9809dce6c627dda5f6a66eaa651204f68"),
    ("audio_encoders", "Comfy-Org/HuMo_ComfyUI",
     "split_files/audio_encoders/whisper_large_v3_fp16.safetensors",
     "3a5e6947d865c3910cb2407cf2dac6a8df506b5a", 3_087_130_976,
     "a8e94b85976e5864ba3e9525c7e6c83b2a1eca42d4b797a0c7c24d778e40fd95"),
    ("vae", "Comfy-Org/Wan_2.2_ComfyUI_Repackaged",
     "split_files/vae/wan_2.1_vae.safetensors",
     "c4f60d30c55a624e35427060fdd217579a6c1d77", 253_815_318,
     "2fc39d31359a4b0a64f55876d8ff7fa8d780956ae2cb13463b0223e15148976b"),
    ("loras", "Kijai/WanVideo_comfy",
     "Lightx2v/lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors",
     "8260d429d19fd7a72304cad059160b95d843913f", 738_005_744,
     "85c4a61c30e0497aa44b91d93a893b624708461a56fe5485183b28fa07e2dfb3"),
    # REAL-ESRGAN x2plus, added 2026-09-29 for the same directive: the
    # spandrel_esrgan upscaler's checkpoint. Upstream ships it as a GitHub
    # release asset; this Hub copy (public, ungated, BSD-3-Clause, since
    # 2022) has the SHA-256 eng_spandrel_esrgan pins. Fetched by the engine at
    # load through `ensure_upscale_weights`, not by the queue-time preflight.
    ("upscale_models", "nateraw/real-esrgan", "RealESRGAN_x2plus.pth",
     "42efb9c3eeed1f5c0c8a626cf5f7f4481dfbb094", 67_061_725,
     "49fafd45f8fd7aa8d31ab2a22d14d91b536c34494a5cfe31eb5d89c2fa266abb"),
    # THE TWO ANIMATEDIFF PICKLE CHECKPOINTS, pinned 2026-11-29 (registry
    # review): a .ckpt is a pickle, so it is fetched only at this exact commit
    # and only if its bytes hash to the LFS SHA-256 read from the Hub API
    # (token-less, gated false). The copies already on the dev box match both.
    ("animatediff_models", "guoyww/animatediff", "v3_sd15_mm.ckpt",
     "fdfe36afa161e51b3e9c24022b0e368d59e7345e", 1_673_262_583,
     "2412711886f61091846f53204aabc38aa6e09356d62a9808abe4daa802168343"),
    ("loras", "guoyww/animatediff", "v3_sd15_adapter.ckpt",
     "fdfe36afa161e51b3e9c24022b0e368d59e7345e", 102_134_097,
     "fd2d8e26480f6ab013c1e6af86fdf1dedbb1ed5baf850ccd5f365f39d6c3472c"),
    # THE NATIVE LTX 2.5 STACK'S SEVEN FILES, pinned 2026-12-04 (registry
    # review): both repos are personal Hugging Face namespaces, so a moved
    # branch must not change the bytes a user downloads. Commit, size and LFS
    # SHA-256 read from the Hub API that day (gated:false on both). Why these
    # repos at all is told at the LTX rows in `_SOURCES` below.
    ("diffusion_models", "joeygambino/LTX-2.5-Quantized",
     "LTX25-distilled-DiT-comfy-mix4x8-13.8GB.safetensors",
     "00f505424717d526f7b00f51c415de789c3f661c", 13_810_250_240,
     "00c0d93a9223a25d78b08dd1828b9846d81b654cf42acb8c209055529d391fba"),
    ("diffusion_models", "joeygambino/LTX-2.5-Quantized",
     "LTX25-distilled-DiT-comfy-int8.safetensors",
     "00f505424717d526f7b00f51c415de789c3f661c", 21_504_050_168,
     "a9adb1c33604ea90c2023f7855bc5b5300b5156b257a6aa3756a2b34ba8d0326"),
    ("diffusion_models", "joeygambino/LTX-2.5-Quantized",
     "LTX25-distilled-DiT-comfy-nvfp4.safetensors",
     "00f505424717d526f7b00f51c415de789c3f661c", 12_499_335_336,
     "a1232b3abfbe8f0ae23f590bd0c07a107c790cf3c8ba0396464027cb1abe8dfc"),
    ("text_encoders", "joeygambino/LTX-2.5-Quantized",
     "gemma4-12b-ltx25-comfy-w4a8.safetensors",
     "00f505424717d526f7b00f51c415de789c3f661c", 10_604_342_914,
     "bdd2d205d795b9692d2beea357dd28f3c530cccadcdf88ce64f5d978e3573a68"),
    ("vae", "yuvraj108c/LTX-2.5",
     "ltx-2.5-video-vae-bf16.safetensors",
     "9a165b41a60dd72000d756c71c32ff30a52e6ffa", 1_472_223_346,
     "847e14ca7f3355debca0cea4eaa24ac0fbcdf0061da054ac89ca638a869ddba3"),
    ("vae", "yuvraj108c/LTX-2.5",
     "ltx-2.5-audio-vae-bf16.safetensors",
     "9a165b41a60dd72000d756c71c32ff30a52e6ffa", 364_866_540,
     "c52733d37f6a7fb7949c3dc0fb468c6cb2169e4d836983a73babb9f0d54837a5"),
    ("latent_upscale_models", "yuvraj108c/LTX-2.5",
     "ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors",
     "9a165b41a60dd72000d756c71c32ff30a52e6ffa", 995_778_752,
     "eb5a71fe4068ee87ccdb1c3aa635e547ca76bd2d30ae20ae889f2c325c0677e8"),
)

_SOURCES = (
    ("diffusion_models", "Comfy-Org/z_image_turbo",
     "split_files/diffusion_models/z_image_turbo_bf16.safetensors"),
    ("text_encoders", "Comfy-Org/z_image_turbo",
     "split_files/text_encoders/qwen_3_4b.safetensors"),
    ("vae", "Comfy-Org/z_image_turbo", "split_files/vae/ae.safetensors"),
    ("checkpoints", "Lightricks/LTX-Video", "ltxv-2b-0.9.8-distilled.safetensors"),
    ("text_encoders", "comfyanonymous/flux_text_encoders", "t5xxl_fp16.safetensors"),
    # MUSIC, added 2026-09-06. stable_audio_3 is ungated and commercially
    # clean, and the engine already declares ["cuda", "mps"] -- but its ONLY
    # fetcher lived in scripts/, which .comfyignore strips from the published
    # bundle. So a registry install selecting it hit EngineUnusable "fetch
    # Comfy-Org/stable-audio-3 (ungated) first" with nothing able to do the
    # fetching. That left musicgen as the only music engine that self-supplies,
    # and musicgen is CC-BY-NC -- so every published episode carried a
    # non-commercial music bed by default. Filenames verified against the live
    # Hub listing.
    #
    # TWO CHECKPOINT ROWS FOR ONE ENGINE, AND THE PREFERENCE IS THE ENGINE'S,
    # NOT THIS TABLE'S (2026-09-12). `native_requests` downloads whatever
    # name `StableAudio3Engine.resolve_ckpt()` returns; this table only says
    # what it is ALLOWED to download. With nothing on disk the engine names
    # its fetch default -- the BASE checkpoint, the only one whose cfg and
    # negative prompt are live (PBUG-20260912-03) -- and a test pins that the
    # fetch default is a key here, because until 2026-09-12 the engine fell
    # through to the post-trained name and every fresh install fetched the
    # wrong file. The post-trained row stays so an explicit OTR_SA3_CKPT pin
    # (the A/B harness's control arm) can still be fetched on a box that
    # lacks it; it is never chosen by default.
    ("checkpoints", "Comfy-Org/stable-audio-3",
     "checkpoints/stable_audio_3_small_music_base.safetensors"),  # 2,270,384,940 B
    ("checkpoints", "Comfy-Org/stable-audio-3",
     "checkpoints/stable_audio_3_small_music.safetensors"),   # 2,270,384,940 B
    ("text_encoders", "Comfy-Org/stable-audio-3",
     "text_encoders/t5gemma_b_b_ul2.safetensors"),            # 1,187,264,003 B
    # SD 1.5, added 2026-09-12, and this one file gates more lanes than any
    # other row here. `sd15` mints the still that the four `still_*` lanes and
    # `ltx098_low_video` all consume -- LTX 0.9.8 is image-to-video, so its own
    # two weights self-fetching was never enough to make that lane one click.
    # Until now the ONLY route to this checkpoint was a `hf_hub_download` line
    # the adapter prints inside its refusal, plus a manual copy into
    # models/checkpoints/; `scripts/otr_fetch_lane_weights.py` can also do it,
    # and .comfyignore strips `scripts/*` from the published bundle, so a
    # registry install had no automated route at all.
    #
    # MEASURED COST OF NOT HAVING THIS: the 4060 clean-room drill
    # (CR-20260912-04) followed the README's 8 GB row by hand, produced a valid
    # ledger, six Kokoro clips, a music master and a 78-second 1,950-frame
    # intermediate video, then died on the first shot with DEPENDENCY_MISSING
    # naming this exact file. Nothing reached otr/obs.
    #
    # Ungated and public (verified against the Hub API, gated:false), 2.0 GB.
    # The engine still decides WHICH checkpoint it loads -- a visual pack may
    # name its own, and `_resolve_ckpt_name` only returns a pack name that is
    # already installed -- so this table permits the default and never overrides
    # a choice, exactly as the stable_audio_3 note above describes.
    ("checkpoints", "Comfy-Org/stable-diffusion-v1-5-archive",
     "v1-5-pruned-emaonly-fp16.safetensors"),                 # 2,132,696,762 B
    # LUMINA-IMAGE 2.0, added 2026-09-16. The 16 GB shipping graphs stamp
    # lumina_image on all three still slots. Until this row existed, a
    # registry install that picked Lumina (or loaded a 16 GB still/video/
    # foley/mime/animatediff graph) hit EngineUnusable "set OTR_LUMINA_CKPT"
    # with no fetch path -- the same hole sd15 and stable_audio_3 had.
    # Ungated Apache-2.0 (Hub gated:false, verified 2026-09-17). The VAE is
    # Flux ae.safetensors, already allowlisted on the z_image row above;
    # do not add a second (vae, ae.safetensors) key -- MANIFEST is a dict.
    ("diffusion_models", "Comfy-Org/Lumina_Image_2.0_Repackaged",
     "split_files/diffusion_models/lumina_2_model_bf16.safetensors"),  # 5.22 GB
    ("text_encoders", "Comfy-Org/Lumina_Image_2.0_Repackaged",
     "split_files/text_encoders/gemma_2_2b_fp16.safetensors"),        # 5.23 GB
    # THE NATIVE LTX 2.5 STACK, added 2026-09-25. Operator: the point was
    # "less friction for the end user, auto download things to work". Every file below is UNGATED and loads
    # through stock ComfyUI loaders, so a lane that selects LTX 2.5 now fetches
    # its own weights at queue time exactly like Z-Image and SD 1.5 do.
    # Lightricks' own LTX-2.5 repo is gated (401 without a token,
    # PBUG-20260923-03); the VAEs and the upscaler come from a byte-identical
    # ungated mirror (same SHA-256 as Lightricks' copies) that stores them at
    # the REPO ROOT -- chosen for that: the HF cache path of the upscaler under
    # a `latent_upscale_models/` subfolder is 169 characters, past the 162 that
    # _otr_hf_env.py budgets for Windows MAX_PATH, and would fail to
    # materialise on a stock ComfyUI Desktop root. At the root it is 138.
    # One DiT per card class; each lane names its own through `_dit_name()`, so a 16 GB lane
    # never pulls the 24 GB weight.
    # (The seven files moved to `_PINNED_SOURCES`, 2026-12-04: both repos are
    # personal namespaces, so they fetch only at an exact commit and SHA-256.)
    # THE ANIMATEDIFF LANES, added 2026-09-25 for the same reason as every row
    # above: a new user presses Run and the weights arrive. The SD 1.5
    # checkpoint was already the sd15 row; these are the rest of what
    # `_weight_tokens()` names. Until now only `scripts/otr_fetch_lane_weights.py`
    # fetched them, and .comfyignore strips scripts/ from the published
    # bundle, so both AnimateDiff graphs refused on a fresh install. All three
    # repos are ungated (Hub API gated:false, 2026-09-25): guoyww Apache-2.0,
    # ByteDance CreativeML Open RAIL-M, stabilityai MIT. The Lightning file is
    # one of four step-count variants of identical size; the pinned commit's
    # LFS SHA-256 is taken for THIS filename, so the 8-step file is the one
    # verified. `animatediff_models` is registered by ComfyUI-AnimateDiff-
    # Evolved, which these lanes need to run at all.
    # (The two guoyww .ckpt files moved to `_PINNED_SOURCES`, 2026-11-29.)
    ("animatediff_models", "ByteDance/AnimateDiff-Lightning",
     "animatediff_lightning_8step_comfyui.safetensors"),              #   908,929,664 B
    ("vae", "stabilityai/sd-vae-ft-mse-original",
     "vae-ft-mse-840000-ema-pruned.safetensors"),                     #   334,641,190 B
    # THE MINIMAX H3 LANES: the rows of `_PINNED_SOURCES` above, which carry
    # their exact revision, size and SHA-256.
) + tuple(row[:3] for row in _PINNED_SOURCES)
#: Windows MAX_PATH is 260 including the terminating NUL, so 259 is what a
#: path may actually occupy. Named here because _scrub_transfer_error reports
#: against it and _otr_hf_env.py decides the HF_HOME pin by it.
_WINDOWS_PATH_BUDGET = 259

#: ``(repo, filename) -> {"revision", "size", "sha256"}`` for the pinned rows.
_PINS = {(repo, filename): {"revision": revision, "size": size, "sha256": sha256}
         for _category, repo, filename, revision, size, sha256 in _PINNED_SOURCES}

#: ``(category, basename) -> spec``. A pinned row's spec also carries its
#: ``revision``, ``size`` and ``sha256``, which ``_pin_metadata`` enforces.
MANIFEST = {(category, filename.rsplit("/", 1)[-1]):
            dict({"repo_id": repo, "filename": filename},
                 **_PINS.get((repo, filename), {}))
            for category, repo, filename in _SOURCES}
_VIDEO_SLOTS = ("announcer_video_model", "music_video_model", "character_video_model")
_IMAGE_SLOTS = ("announcer_image_model", "music_image_model", "character_image_model")
_LTX_8GB_WEIGHT_ENGINES = frozenset({"ltx_8gb", "razzle_ltx_8gb"})
#: Every registered native LTX 2.5 lane. Each one is asked for its own file
#: names, so this set only says WHICH engines are covered, never what they load.
_LTX25_WEIGHT_ENGINES = frozenset({
    "ltx25_video",
    "ltx25_foley_16gb", "ltx25_foley_24gb",
    "ltx25_foley_blackwell",
    "ltx25_mime_16gb", "ltx25_mime_24gb",
    "ltx25_audio_in_16gb", "ltx25_audio_in_24gb",
    "ltx25_video_8gb", "ltx25_foley_8gb", "ltx25_mime_8gb",
    "ltx25_audio_in_8gb",
})
#: Every registered AnimateDiff lane. They load SD 1.5 INSIDE their own graph,
#: not through an image slot (``accepts_still = False``), so each lane is asked
#: for its own files through ``_weight_tokens()``.
_ANIMATEDIFF_WEIGHT_ENGINES = frozenset({
    "animatediff15_lightning_video",
    "animatediff15_v3_haunted_video",
})
#: Every registered MiniMax H3 lane. Each one is asked for its own rows through
#: ``_weight_rows()``, the table its assert_usable, byte floors and graph read.
_MINIMAX_H3_WEIGHT_ENGINES = frozenset({
    "minimax_h3_video",
    "minimax_h3_audio_in",
})
#: Every registered HuMo tier. Each one is asked for its own files through
#: ``_weight_tokens()``, so a 1.7B tier never pulls the 14B DiT or the LoRA.
_HUMO_WEIGHT_ENGINES = frozenset({"humo", "humo_14B_169", "humo_1.7B", "humo_1.7B_169"})
_COVERED = frozenset({"z_image_turbo", "stable_audio_3", "sd15", "lumina_image",
                      "ideogram4_local", "flux_gen1", "flux3_klein",
                      "flux3_klein_ref", "moss_image", "qwen_image_21",
                      "krea2_turbo"}
                     | _LTX_8GB_WEIGHT_ENGINES | _LTX25_WEIGHT_ENGINES
                     | _ANIMATEDIFF_WEIGHT_ENGINES | _MINIMAX_H3_WEIGHT_ENGINES
                     | _HUMO_WEIGHT_ENGINES)
#: The music node is scanned alongside OTR_VideoDirector. It is a DIFFERENT
#: class with a single ``engine`` widget rather than per-role slots, so it gets
#: its own pass; an absent node is a skip, not a refusal, because a graph
#: without theme music is legitimate.
_MUSIC_NODE = "OTR_StableAudioTheme"


class VisualAssetError(RuntimeError):
    """Early readiness refusal, before the writer or any visual model load."""


def _literal(inputs, name, default=None):
    value = inputs.get(name, default)
    if not isinstance(value, str):
        raise VisualAssetError(
            "visual asset preflight cannot inspect linked/dynamic %s before execution; "
            "no asset download or model substitution was performed" % name)
    return value.strip()


#: The dropdown sentinel that means "I will name my own engine". The directors
#: resolve it through their ``custom_models_json`` widget.
_ADD_CUSTOM = "+ Add Custom"


def _custom_models(inputs):
    """The director's ``custom_models_json`` as a slot -> engine_id mapping.

    Unparseable or absent JSON is an empty mapping, not a refusal: the caller
    below still refuses a sentinel with no entry, and that refusal names the
    slot, which is a far better message than a JSON error.
    """
    import json

    raw = inputs.get("custom_models_json")
    if not isinstance(raw, str) or not raw.strip():
        return {}
    try:
        parsed = json.loads(raw)
    except (ValueError, TypeError):
        return {}
    if not isinstance(parsed, dict):
        return {}
    return {str(k): str(v).strip() for k, v in parsed.items()
            if isinstance(v, (str, int, float)) and str(v).strip()}


def _resolve_slot(inputs, slot, custom, kind):
    """The engine a slot selects, resolving the custom-model escape hatch.

    A declared custom engine must NOT be refused here: `otr_video_director` and
    `otr_image_director` BOTH support ``+ Add Custom Model`` and resolve it
    through their ``custom_models_json`` widget, so an unconditional refusal on
    the sentinel would hard-refuse the documented escape hatch.

    A custom engine is simply not in `_COVERED`, so it flows on to the existing
    "automatic visual-weight coverage unavailable; existing adapter checks
    remain" note. That is the correct outcome: we cannot auto-download an engine
    we do not have an allowlisted manifest row for, and we must not pretend to.
    Refusing is still right when the sentinel is chosen and NOTHING declares it
    -- that is an incomplete graph, and the message says which slot.
    """
    picked = _literal(inputs, slot)
    if picked and not picked.startswith(_ADD_CUSTOM):
        return picked
    if picked.startswith(_ADD_CUSTOM):
        declared = custom.get(slot, "")
        if declared:
            return declared
        raise VisualAssetError(
            "visual asset preflight: %s is '+ Add Custom Model' but "
            "custom_models_json declares no '%s' entry; name the engine there "
            "or pick one from the dropdown" % (slot, slot))
    raise VisualAssetError("visual asset preflight requires an explicit %s "
                           "engine selection for %s" % (kind, slot))


#: ``_otr_smalltide_backend.MODEL_ID``, spelled here because this file loads with
#: no package around it (its isolation tests); a test holds the two together.
_SMALLTIDE_WRITER = "smalltide:qwen4-35b-a3b-nvfp4"
#: ``_otr_omlx_backend.MODEL_ID``, the same way.
_OMLX_WRITER = "omlx:qwen4-35b-a3b-mlx-24gb"


def _native_writer_lookup():
    """``(native_writer_weights, strip_label)`` for the writer's model picks, or
    None when neither the package nor the flat import context can reach them.

    Guarded exactly like :func:`_default_role_video_slots`, for the same reason:
    ``tests/test_visual_assets_stdlib.py`` loads this file with no parent
    package. Production always reaches both; the caller logs the None case."""
    try:
        from ._otr_comfy_textgen_backend import native_writer_weights
        from ._otr_model_catalog import _strip_label_suffix
    except Exception:  # noqa: BLE001 -- isolation harness / flat import context
        try:
            from _otr_comfy_textgen_backend import native_writer_weights  # type: ignore
            from _otr_model_catalog import _strip_label_suffix  # type: ignore
        except Exception:  # noqa: BLE001
            return None
    return native_writer_weights, _strip_label_suffix


def _default_role_video_slots():
    """``{role: video_slot}`` from the shared authority, or ``{}`` if it cannot
    be reached.

    THIS MODULE IS COLD-IMPORT CLEAN AND ISOLATION-TESTABLE BY CONTRACT -- its
    own docstring promises no model imports at module import, and
    ``tests/test_visual_assets_stdlib.py`` loads it with NO parent package to
    hold it to that. A hard ``from ._otr_shared.role_slots import ...`` inside
    ``plan_prompt`` broke that: run alone the file failed 19 tests, while a full
    suite run PASSED because an earlier test had already put ``_otr_shared`` in
    ``sys.modules``. An order-dependent green is worse than a red one.

    ``{}`` is the FAIL-SAFE value: no role pairs to a slot, so nothing is
    skipped and every image engine is required -- the same direction as
    :func:`_proven_no_still`. Production never takes that path;
    :func:`ensure_prompt_visual_assets` injects the real map explicitly.
    """
    try:
        from ._otr_shared.role_slots import ROLE_TO_VIDEO_SLOT
    except Exception:  # noqa: BLE001 -- isolation harness / flat import context
        try:
            from _otr_shared.role_slots import ROLE_TO_VIDEO_SLOT  # type: ignore
        except Exception:  # noqa: BLE001
            return {}
    return dict(ROLE_TO_VIDEO_SLOT)


def _image_slot_for(video_slot) -> str:
    """The image slot paired with a per-role VIDEO slot. Derived from the slot
    name rather than hand-listed, so a new role cannot pair itself wrongly."""
    return str(video_slot).replace("_video_model", "_image_model")


def _registry_consumes_still(engine_id) -> bool:
    """Does ``engine_id`` consume the role's still? THE ONE AUTHORITY, borrowed.

    Delegates to :func:`otr_image_gen_dispatcher.engine_consumes_still` -- the
    same predicate the still dispatcher itself keys on -- so the preflight's
    DEMAND and the dispatcher's MINTING are one decision, never two that can
    drift. Raises on an unknown/unregistered id; the caller fails safe.

    Lazy imports keep this module cold-import clean (no torch, no ComfyUI at
    import time), which the module docstring promises.
    """
    try:
        from .otr_image_gen_dispatcher import engine_consumes_still
        from . import _otr_video_engines  # noqa: F401 -- registers built-ins
        from ._otr_video_engines import registry as _vreg
    except ImportError:  # pragma: no cover -- flat test imports
        from otr_image_gen_dispatcher import engine_consumes_still
        import _otr_video_engines  # noqa: F401
        from _otr_video_engines import registry as _vreg
    eid = str(engine_id)
    if not _vreg.is_registered(eid):
        raise KeyError(eid)
    return bool(engine_consumes_still(_vreg.get_engine(eid)))


def _proven_no_still(engine_id, consumes_still) -> bool:
    """``True`` ONLY when the registry affirmatively proves ``engine_id`` mints
    no still, so that role's image weights are provably unused.

    **FAIL-SAFE IN EXACTLY ONE DIRECTION, deliberately.** An unknown engine, an
    unregistered id, or any registry/import failure returns ``False`` -- require
    the weights. Skipping a download that render then needs is a broken episode;
    requiring one it does not need costs only the bytes this function exists to
    stop spending. Absence of proof is never taken as proof of absence.
    """
    if not engine_id:
        return False
    probe = consumes_still if consumes_still is not None else _registry_consumes_still
    try:
        return probe(engine_id) is False
    except Exception:  # noqa: BLE001 -- any doubt at all -> require the weights
        return False


def walk_gate_consumers(prompt, unique_id):
    """Transitive ``gate_in`` walk from this validator (PBUG-20260907-02).

    Reachability starts at THIS validator and follows gate edges only, so
    another validator's subgraph stays unreachable. No source-slot constraint:
    audio hops pass the gate on output slot 2.
    """
    scoped = []
    if unique_id is None or not str(unique_id).strip():
        return scoped
    if not isinstance(prompt, dict) or not prompt:
        return scoped
    seen_ids = set()
    reachable = {str(unique_id)}
    pending = True
    while pending:
        pending = False
        for node_id, node in prompt.items():
            if not isinstance(node, dict) or node_id in seen_ids:
                continue
            gate = (node.get("inputs") or {}).get("gate_in")
            if (isinstance(gate, (list, tuple)) and len(gate) == 2
                    and str(gate[0]) in reachable):
                seen_ids.add(node_id)
                reachable.add(str(node_id))
                scoped.append(node)
                pending = True
    return scoped


def _producer_replay_needs(prompt):
    """The Scene Producer readiness resolver's answer for ``prompt``
    (``_otr_producer_direction.producer_replay_needs``), or None for every
    other prompt. Imported lazily, and None where the pack's modules cannot
    load: this module also loads standalone by file path."""
    try:
        from . import _otr_producer_direction as _pd
    except ImportError:
        try:
            import _otr_producer_direction as _pd  # type: ignore
        except ImportError:
            return None
    return _pd.producer_replay_needs(prompt)


def plan_prompt(prompt, unique_id, *, resolve_video, freeze_video,
                consumes_still=None, role_video_slots=None):
    """Inspect only this validator's direct gate consumers in the LIVE prompt.

    No saved-JSON reads or traversal of unrelated workflow branches. Replay
    bundles bind frozen selections, so their live widgets must not trigger
    downloads. Mixed replay/live writers behind one validator are ambiguous.
    """
    result = {"engines": set(), "writer_models": set(), "smalltide_device": None,
              "omlx_writer": False,
              "skipped": [], "replay": False}
    if unique_id is None or not str(unique_id).strip():
        result["skipped"].append("legacy call without live prompt context")
        return result
    if not isinstance(prompt, dict) or not prompt:
        raise VisualAssetError("visual asset preflight requires the live queued prompt")
    scoped = walk_gate_consumers(prompt, unique_id)
    writers = [n for n in scoped if n.get("class_type") == "OTR_LedgerScriptWriter"]
    replay = [bool(_literal(n.get("inputs") or {}, "replay_from", "")) for n in writers]
    if any(replay):
        if not all(replay):
            raise VisualAssetError("visual asset preflight refuses mixed replay/live writers "
                                   "behind one validator; frozen and live selections differ")
        result["replay"] = True
        # A SCENE PRODUCER replay renders something, so it plans exactly that:
        # a stills repaint the image engines its bundle's stills were painted
        # with, a video run its frozen plan's lanes (never the live dropdowns),
        # Publish nothing -- and no replay plans writer weights.
        needs = _producer_replay_needs(prompt)
        if needs is not None and (needs["image_engines"] or needs["video_engines"]):
            result["engines"].update(needs["image_engines"] + needs["video_engines"])
            result["skipped"].append("Scene Producer %s replay plans only the engines it "
                                     "renders with" % needs["stage"])
            for engine in sorted(result["engines"] - _COVERED):
                result["skipped"].append("%s: automatic visual-weight coverage unavailable; "
                                         "existing adapter checks remain" % engine)
            return result
        result["skipped"].append("replay uses frozen bundle assets, not live dropdowns")
        return result
    # THE WRITER'S OWN WEIGHTS (plan row 0n). Both slots are read: either may
    # name the Comfy-native writer, and one pick shared by both fetches once.
    # A label the catalog does not know is not this module's to refuse -- the
    # writer's own preflight does that -- so it simply needs nothing here. NOT
    # `_literal`: a linked or absent writer widget must never refuse the whole
    # readiness pass (and with it every video weight); it is noted and skipped.
    picks = []
    for node in writers:
        inputs = node.get("inputs") or {}
        for widget in ("creative_writing_model", "technical_model"):
            picked = inputs.get(widget)
            if isinstance(picked, str):
                if picked.split(" ", 1)[0] == _SMALLTIDE_WRITER:
                    device = inputs.get("llm_device")
                    result["smalltide_device"] = device if isinstance(device, str) else ""
                elif picked.split(" ", 1)[0] == _OMLX_WRITER:
                    result["omlx_writer"] = True
                elif picked.strip():
                    picks.append(picked)
            elif picked is not None:
                result["skipped"].append(
                    "%s is linked, so the weight it names is not planned here" % widget)
    lookup = _native_writer_lookup() if picks else None
    if picks and lookup is None:
        result["skipped"].append("native writer lookup unavailable in this import "
                                 "context; writer weights are not planned here")
    if lookup is not None:
        native_writer_weights, strip_label = lookup
        for picked in picks:
            model_id = strip_label(picked)
            if native_writer_weights(model_id):
                result["writer_models"].add(model_id)
    directors = [n for n in scoped if n.get("class_type") == "OTR_VideoDirector"]
    if not directors:
        result["skipped"].append("no directly gated VideoDirector; native adapter checks remain")
    for node in directors:
        inputs = node.get("inputs") or {}
        custom = _custom_models(inputs)
        videos = {}
        for slot in _VIDEO_SLOTS:
            picked = _resolve_slot(inputs, slot, custom, "video")
            videos[slot] = resolve_video(picked)
        effective = freeze_video(videos)
        result["engines"].update(resolve_video(v) for v in effective.values() if v)
        # AN IMAGE ENGINE IS ONLY REQUIRED IF ITS ROLE'S VIDEO LANE CONSUMES THE
        # STILL (PBUG-20260907-03). The four `viz_*` visualizers are procedural
        # and audio-reactive: they declare `accepts_still = False` and an
        # explicit `still_plan = ()`, the image dispatcher honours that and mints
        # nothing, and the VIDEO dropdown already tells the operator so in words
        # -- "(audio-reactive, no scene image)". Only this preflight disagreed,
        # and it demanded the full image set anyway.
        #
        # THE COST WAS NOT THEORETICAL. A 2026-09-07 4060 episode published as
        # `..._vmcp__none__...` -- image field `none`, because NOT ONE still was
        # minted -- after the preflight had downloaded 20.6 GB of z_image_turbo
        # weights to reach it. Both AMD profiles pair `viz_mxc_cpu` with
        # `z_image_turbo`, so the configuration that exists to be the LOW-friction
        # one carried the largest unused download in the pack.
        #
        # NOTHING IS HIDDEN FROM ANY DROPDOWN, and that is an operator rule, not
        # a preference: all 12 image engines stay listed and selectable, the pick
        # is still resolved here (so an empty or unresolvable slot refuses
        # exactly as loudly as before), and the ONLY thing that changes is
        # whether its weights are fetched. The skip is logged per role rather
        # than inferred silently.
        no_still = {}
        pairing = (role_video_slots if role_video_slots is not None
                   else _default_role_video_slots())
        for role, vslot in dict(pairing).items():
            lane = effective.get(role)
            lane = resolve_video(lane) if lane else ""
            if _proven_no_still(lane, consumes_still):
                no_still[_image_slot_for(vslot)] = lane
        for slot in _IMAGE_SLOTS:
            picked = _resolve_slot(inputs, slot, custom, "image")
            lane = no_still.get(slot)
            if lane:
                result["skipped"].append(
                    "%s=%s not downloaded: this role's video lane %s mints no still "
                    "(accepts_still=False), so its image weights are provably unused"
                    % (slot, picked, lane))
                continue
            result["engines"].add(picked)
    # MUSIC ENGINE, same prompt, its own node class. Read only; an absent node
    # or an unset widget is a skip so a graph without theme music still plans.
    for node in [n for n in scoped if n.get("class_type") == _MUSIC_NODE]:
        picked = _literal(node.get("inputs") or {}, "engine")
        if picked and not picked.startswith("+ Add Custom"):
            result["engines"].add(picked)
    for engine in sorted(result["engines"] - _COVERED):
        result["skipped"].append("%s: automatic visual-weight coverage unavailable; "
                                 "existing adapter checks remain" % engine)
    return result


def _native_path(folder_paths, category, token):
    path = folder_paths.get_full_path(category, token)
    if path is None:
        return None
    path = Path(path)
    if not path.is_file() or path.stat().st_size <= 0:
        raise VisualAssetError("native loader file is absent/empty: %s/%s; preserved, "
                               "not overwritten" % (category, token))
    return path


def _same_file(left, right):
    try:
        return left is not None and right is not None and os.path.samefile(left, right)
    except OSError:
        return False


def native_requests(engines, *, folder_paths, zimage=None, ltx=None, sa3=None,
                    sd15=None, lumina=None, ideogram=None, flux=None, ltx25=None,
                    animatediff=None, minimax_h3=None, humo=None, flux3=None,
                    moss=None, qwen21=None, krea2=None, env=None,
                    writer_models=(), upscale_models=()):
    """Bind the adapters' exact tokens to native folders; no writes/network.

    A missing nondefault choice is a refusal, never a default-weight fallback.
    Explicit paths must name the same file the native basename loader will use.
    """
    env = env or {}
    requests = []
    seen = set()

    def add(category, token, *, explicit="", authority=None, without=""):
        # `without`: how to run with this file absent, told to a person whose
        # machine cannot reach the download.
        token = str(token)
        loader_token = os.path.basename(token)
        # Two lanes of one family share files (every 16 GB LTX 2.5 lane loads
        # the same DiT), and a duplicate request would download it twice.
        if (category, loader_token) in seen:
            return
        seen.add((category, loader_token))
        path = None
        # A file kept in a subfolder of the model folder is listed, loaded and
        # resolved by ComfyUI under its RELATIVE name ("qwen/x.safetensors");
        # the bare file name finds nothing there. An adapter that reports such a
        # name is resolved by it first. A flat name takes the basename path
        # below exactly as before.
        if token != loader_token and not os.path.isabs(token):
            path = _native_path(folder_paths, category, token)
        if path is None:
            path = _native_path(folder_paths, category, loader_token)
        if authority is not None and not _same_file(authority, path):
            raise VisualAssetError("adapter/native loader disagree for %s/%s; "
                                   "no download or path repair" % (category, loader_token))
        if explicit and os.path.dirname(explicit) and not _same_file(explicit, path):
            raise VisualAssetError("explicit weight path disagrees with native loader for "
                                   "%s/%s; no download or path repair" % (category, loader_token))
        spec = MANIFEST.get((category, loader_token))
        if path is None:
            if token != loader_token or spec is None:
                raise VisualAssetError("selected weight %s/%s is missing and has no "
                                       "allowlisted download; no substitution" % (category, token))
            try:
                roots = folder_paths.get_folder_paths(category)
            except KeyError:
                # `animatediff_models` exists only once the AnimateDiff-Evolved
                # pack has registered it.
                roots = None
            if not roots:
                raise VisualAssetError("no native model folder registered for " + category)
            # Do not hide a stale symlink or directory by downloading elsewhere.
            for root in roots:
                if os.path.lexists(Path(root) / loader_token):
                    raise VisualAssetError("unusable existing native entry for %s/%s; "
                                           "preserved, no path repair" % (category, loader_token))
        requests.append({"category": category, "token": loader_token,
                         "spec": dict(spec) if spec else None, "path": path,
                         "without": without})

    if "z_image_turbo" in engines:
        if zimage is None:
            raise VisualAssetError("Z-Image adapter resolution is unavailable")
        token, verified = zimage._resolve_unet_name()
        if verified and _native_path(folder_paths, "diffusion_models", token) is None:
            # The older adapter strips nested filenames to basenames. Never
            # turn its existing-but-unloadable selection into a new download.
            raise VisualAssetError("Z-Image adapter reports an installed selection that the "
                                   "native loader cannot resolve; no replacement/path repair")
        add("diffusion_models", token, explicit=str(env.get(zimage.MODEL_ENV) or ""))
        for category, key, default in (
            ("text_encoders", zimage.CLIP_ENV, zimage._DEFAULT_CLIP),
            ("vae", zimage.VAE_ENV, zimage._DEFAULT_VAE),
        ):
            explicit = str(env.get(key) or "")
            add(category, os.path.basename(explicit or default), explicit=explicit)
    if engines & _LTX_8GB_WEIGHT_ENGINES:
        if ltx is None:
            raise VisualAssetError("LTX098 adapter resolution is unavailable")
        add("checkpoints", ltx._ckpt_name(), authority=ltx._ckpt_path())
        add("text_encoders", ltx._t5_name(), authority=ltx._t5_path())
    if "stable_audio_3" in engines:
        # PBUG-20260907-02, third layer. The MANIFEST rows and `_COVERED` for
        # stable_audio_3 landed on 2026-09-06, but NOTHING TURNED THE ENGINE
        # INTO A REQUEST -- this function only ever had branches for the image
        # and video engines. So once the planner could finally see the music
        # engine it logged
        #     READY engines=ltx_8gb,stable_audio_3,z_image_turbo files=5
        # -- the engine named, and still only the five visual files requested.
        # Being in `_COVERED` even suppressed the "coverage unavailable" note
        # that would otherwise have said so out loud.
        #
        # `resolve_ckpt()` / `_text_encoder()` already honour OTR_SA3_CKPT /
        # OTR_SA3_TEXT_ENCODER, so an operator pin is passed through as
        # `explicit` exactly as the Z-Image branch does with its own env keys.
        if sa3 is None:
            raise VisualAssetError("stable_audio_3 adapter resolution is unavailable")
        # ASK THE ADAPTER, DO NOT READ ITS CONSTANT (2026-09-12). `_CKPT` is the
        # operator's override and is EMPTY by default, because the engine picks
        # between the base and post-trained checkpoints at load time. Reading
        # the raw constant here would ask the preflight to find a weight called
        # "" and kill every render that does not set OTR_SA3_CKPT.
        add("checkpoints", sa3.StableAudio3Engine.resolve_ckpt()[0],
            explicit=str((env or {}).get("OTR_SA3_CKPT") or ""))
        add("text_encoders", sa3._text_encoder(),
            explicit=str((env or {}).get("OTR_SA3_TEXT_ENCODER") or ""))
    if "sd15" in engines:
        # ASK THE ADAPTER, for the same reason the stable_audio_3 branch above
        # does: `_resolve_ckpt_name()` is the ONE resolver both `assert_usable`
        # and the render path already share, so the preflight can never fetch a
        # different file from the one that will load.
        #
        # IT IS CALLED WITH NO STYLE ON PURPOSE. With a style it would return a
        # visual pack's own checkpoint -- but `_style_ckpt_name` only ever
        # returns a name that is ALREADY INSTALLED, so a pack can never become a
        # download here, and the file this fetches is the one the pack path
        # falls back to anyway. Same shape as the note in the _SOURCES table:
        # this permits the default and never overrides an operator's choice.
        if sd15 is None:
            raise VisualAssetError("sd15 adapter resolution is unavailable")
        add("checkpoints", sd15._resolve_ckpt_name(),
            explicit=str((env or {}).get(sd15.CKPT_ENV) or ""))
    if "lumina_image" in engines:
        # ASK THE ADAPTER, same as z_image / sd15: resolve_ckpt_name is the
        # one answer assert_usable and the loader share. CLIP + VAE follow
        # the env-or-default basename rule; the Flux ae token is already in
        # MANIFEST from the z_image row.
        if lumina is None:
            raise VisualAssetError("lumina_image adapter resolution is unavailable")
        token, verified = lumina.resolve_ckpt_name()
        if verified and _native_path(folder_paths, "diffusion_models", token) is None:
            raise VisualAssetError("Lumina adapter reports an installed selection that the "
                                   "native loader cannot resolve; no replacement/path repair")
        add("diffusion_models", token, explicit=str(env.get(lumina.MODEL_ENV) or ""))
        for category, key, default in (
            ("text_encoders", lumina.CLIP_ENV, lumina._DEFAULT_CLIP),
            ("vae", lumina.VAE_ENV, lumina._DEFAULT_VAE),
        ):
            explicit = str(env.get(key) or "")
            add(category, os.path.basename(explicit or default), explicit=explicit)
    if "ideogram4_local" in engines:
        # ASK THE ADAPTER, through the same folder lookup this call was given:
        # `resolve_all_artifacts` is the one resolver assert_usable and the
        # render share. An installed file of any precision wins; with none,
        # it names the precision this card runs, and that is what is fetched.
        if ideogram is None:
            raise VisualAssetError("ideogram4_local adapter resolution is unavailable")
        for (token, _verified, category), (env_var, _names, _category) in zip(
                ideogram.resolve_all_artifacts(folder_paths), ideogram._ARTIFACTS):
            add(category, token, explicit=str(env.get(env_var) or ""))
    if "flux_gen1" in engines:
        # ASK THE ADAPTER: `_flux_params` is what assert_usable and the loader
        # read, OTR_FLUX_CKPT included.
        if flux is None:
            raise VisualAssetError("flux_gen1 adapter resolution is unavailable")
        add("checkpoints", flux._flux_params({})["ckpt_name"],
            explicit=str(env.get("OTR_FLUX_CKPT") or ""))
    if set(engines) & {"flux3_klein", "flux3_klein_ref"}:   # one set of files
        # ASK THE ADAPTER: `_resolve_unet_name` is what assert_usable and the
        # loader share. The encoder and the VAE follow the env-or-default
        # basename rule; the Flux 2 VAE token is the Ideogram 4 row's.
        if flux3 is None:
            raise VisualAssetError("flux3_klein adapter resolution is unavailable")
        token, verified = flux3._resolve_unet_name()
        if verified and _native_path(folder_paths, "diffusion_models", token) is None:
            raise VisualAssetError("FLUX 3 Klein adapter reports an installed selection "
                                   "that the native loader cannot resolve; no "
                                   "replacement/path repair")
        add("diffusion_models", token, explicit=str(env.get(flux3.MODEL_ENV) or ""))
        for category, key, default in (
            ("text_encoders", flux3.CLIP_ENV, flux3._DEFAULT_CLIP),
            ("vae", flux3.VAE_ENV, flux3._DEFAULT_VAE),
        ):
            explicit = str(env.get(key) or "")
            add(category, os.path.basename(explicit or default), explicit=explicit)
    if "moss_image" in engines:
        # ASK THE ADAPTER, exactly as for flux3_klein above: `_resolve_unet_name`
        # is what assert_usable and the loader share, and `_resolve_lora_name`
        # likewise ("" = the 25-step recipe, which loads none); the encoder and
        # the small Flux 2 VAE follow the env-or-default basename rule.
        if moss is None:
            raise VisualAssetError("moss_image adapter resolution is unavailable")
        token, verified = moss._resolve_unet_name()
        if verified and _native_path(folder_paths, "diffusion_models", token) is None:
            raise VisualAssetError("MOSS-Image adapter reports an installed selection "
                                   "that the native loader cannot resolve; no "
                                   "replacement/path repair")
        add("diffusion_models", token, explicit=str(env.get(moss.MODEL_ENV) or ""))
        lora, _verified = moss._resolve_lora_name()
        if lora:
            # A full path must be the file the loader finds; a relative one names
            # a subfolder of `loras`, which the resolver has already matched.
            wanted = str(env.get(moss.LORA_ENV) or "").strip()
            add("loras", lora, explicit=wanted if os.path.isabs(wanted) else "",
                without="To run without it, at 25 steps a picture, set %s=off and "
                        "restart ComfyUI." % moss.LORA_ENV)
        for category, key, default in (
            ("text_encoders", moss.CLIP_ENV, moss._DEFAULT_CLIP),
            ("vae", moss.VAE_ENV, moss._DEFAULT_VAE),
        ):
            explicit = str(env.get(key) or "")
            add(category, os.path.basename(explicit or default), explicit=explicit)
    if "qwen_image_21" in engines:
        # ASK THE ADAPTER, exactly as for moss_image above: `_resolve_unet_name`
        # is what assert_usable and the loader share; the encoder and the VAE
        # follow the env-or-default basename rule.
        if qwen21 is None:
            raise VisualAssetError("qwen_image_21 adapter resolution is unavailable")
        token, verified = qwen21._resolve_unet_name()
        if verified and _native_path(folder_paths, "diffusion_models", token) is None:
            raise VisualAssetError("Qwen-Image 2.1 adapter reports an installed selection "
                                   "that the native loader cannot resolve; no "
                                   "replacement/path repair")
        add("diffusion_models", token, explicit=str(env.get(qwen21.MODEL_ENV) or ""))
        for category, key, default in (
            ("text_encoders", qwen21.CLIP_ENV, qwen21._DEFAULT_CLIP),
            ("vae", qwen21.VAE_ENV, qwen21._DEFAULT_VAE),
        ):
            explicit = str(env.get(key) or "")
            add(category, os.path.basename(explicit or default), explicit=explicit)
    if "krea2_turbo" in engines:
        # ASK THE ADAPTER, exactly as for qwen_image_21 above. The encoder is the
        # one flux3_klein names too, and `add` requests a shared file once.
        if krea2 is None:
            raise VisualAssetError("krea2_turbo adapter resolution is unavailable")
        token, verified = krea2._resolve_unet_name()
        if verified and _native_path(folder_paths, "diffusion_models", token) is None:
            raise VisualAssetError("Krea 2 Turbo adapter reports an installed selection "
                                   "that the native loader cannot resolve; no "
                                   "replacement/path repair")
        add("diffusion_models", token, explicit=str(env.get(krea2.MODEL_ENV) or ""))
        for category, key, default in (
            ("text_encoders", krea2.CLIP_ENV, krea2._DEFAULT_CLIP),
            ("vae", krea2.VAE_ENV, krea2._DEFAULT_VAE),
        ):
            explicit = str(env.get(key) or "")
            add(category, os.path.basename(explicit or default), explicit=explicit)
    selected_animatediff = sorted(engines & _ANIMATEDIFF_WEIGHT_ENGINES)
    if selected_animatediff:
        # ASK EACH LANE: `_weight_tokens()` names the files its own
        # assert_usable checks. When an sd15 image slot is also selected it
        # names the same checkpoint, and `add` requests it once.
        if not animatediff:
            raise VisualAssetError("AnimateDiff adapter resolution is unavailable")
        for eid in selected_animatediff:
            lane = animatediff.get(eid)
            if lane is None:
                raise VisualAssetError("AnimateDiff adapter for %s is unavailable" % eid)
            for category, token in lane._weight_tokens():
                add(category, token)
    selected_ltx25 = sorted(engines & _LTX25_WEIGHT_ENGINES)
    if selected_ltx25:
        # ASK EACH LANE, same rule as every branch above: `_dit_name()` and its
        # siblings are what `_weight_paths()` -- the lane's own assert_usable
        # list -- resolves, so the preflight fetches exactly the files the lane
        # will open, operator env overrides included. Only a two-stage lane
        # builds the upscale loader, so only a two-stage lane requests the
        # upscaler; the single-stage 8 GB lanes never open it.
        if not ltx25:
            raise VisualAssetError("LTX 2.5 adapter resolution is unavailable")
        for eid in selected_ltx25:
            lane = ltx25.get(eid)
            if lane is None:
                raise VisualAssetError("LTX 2.5 adapter for %s is unavailable" % eid)
            add("diffusion_models", lane._dit_name(),
                explicit=str(env.get("OTR_LTX25_NATIVE_DIT") or ""))
            add("text_encoders", lane._text_encoder_name(),
                explicit=str(env.get("OTR_LTX25_NATIVE_TE") or ""))
            add("vae", lane._video_vae_name(),
                explicit=str(env.get("OTR_LTX25_VIDEO_VAE") or ""))
            add("vae", lane._audio_vae_name(),
                explicit=str(env.get("OTR_LTX25_AUDIO_VAE") or ""))
            if lane._two_stage:
                add("latent_upscale_models", lane._upscaler_name(),
                    explicit=str(env.get("OTR_LTX25_UPSCALER") or ""))
    selected_h3 = sorted(engines & _MINIMAX_H3_WEIGHT_ENGINES)
    if selected_h3:
        # ASK EACH LANE: `_weight_rows()` is the one table the lane's own
        # assert_usable, byte floors, session identity and graph read, and
        # `_token_for` applies the same OTR_MINIMAX_H3_*_NAME override the
        # loader node is handed. A row's FIRST category is the folder its
        # loader reads (UNETLoader diffusion_models, CLIPLoader text_encoders,
        # VAELoader vae). Both lanes load the encoder and the video VAE, and
        # `add` requests each once.
        if not minimax_h3:
            raise VisualAssetError("MiniMax H3 adapter resolution is unavailable")
        for eid in selected_h3:
            lane = minimax_h3.get(eid)
            if lane is None:
                raise VisualAssetError("MiniMax H3 adapter for %s is unavailable" % eid)
            for label, categories, default, _floor in lane._weight_rows():
                add(categories[0], lane._token_for(label, default),
                    explicit=str(env.get("OTR_MINIMAX_H3_%s_NAME" % label) or ""))
    selected_humo = sorted(engines & _HUMO_WEIGHT_ENGINES)
    if selected_humo:
        # ASK EACH TIER: `_weight_tokens()` reads the same `_loader_names()` the
        # graph is built from, env overrides included, and leaves the LoRA out
        # of a tier that runs LoRA-free. Tiers share the encoder, VAE and
        # Whisper, and `add` requests each once.
        if not humo:
            raise VisualAssetError("HuMo adapter resolution is unavailable")
        for eid in selected_humo:
            lane = humo.get(eid)
            if lane is None:
                raise VisualAssetError("HuMo adapter for %s is unavailable" % eid)
            for category, token in lane._weight_tokens():
                # A DiT pinned by full path must be the file the loader opens.
                explicit = (str(env.get(lane._CKPT_ENV) or "")
                            if category == "diffusion_models" else "")
                add(category, token, explicit=explicit)
    if writer_models:
        lookup = _native_writer_lookup()
        if lookup is None:
            raise VisualAssetError("native writer weights requested but the writer "
                                   "lookup is unavailable; no download")
        native_writer_weights = lookup[0]
        for model_id in sorted(writer_models):
            for category, token in native_writer_weights(model_id):
                add(category, token)
    for token in sorted(upscale_models):
        add("upscale_models", token)
    return requests


def _pin_metadata(spec, *, hf_hub_url, get_hf_file_metadata):
    """Pin public source HEAD, then verify metadata again at that commit.

    The server's 64-hex LFS etag is the expected content SHA-256. A git blob
    etag, missing size, gated source or changing metadata is a hard refusal.
    No credential is requested/read. The transfer itself is pinned to the
    verified commit (``_hf_fetch`` passes it as ``revision``), so a branch that
    moves while a file waits in our queue cannot change what is fetched.

    A spec from ``_PINNED_SOURCES`` carries its own ``revision``, ``size`` and
    ``sha256``: HEAD is never asked, one metadata call is made at that
    revision, and anything but the recorded commit, size and LFS SHA-256 is a
    refusal -- never a fall back to another revision.
    """
    if spec not in MANIFEST.values():
        raise VisualAssetError("visual weight source is not allowlisted")
    revision = spec.get("revision")
    if revision:
        pinned_url = hf_hub_url(spec["repo_id"], spec["filename"], revision=revision,
                                endpoint="https://huggingface.co")
        pinned = get_hf_file_metadata(pinned_url, token=False, timeout=30)
        size = getattr(pinned, "size", None)
        if (str(getattr(pinned, "commit_hash", None) or "").lower() != revision.lower()
                or str(getattr(pinned, "etag", None) or "").lower() != spec["sha256"].lower()
                or type(size) is not int or size != spec["size"]):
            raise VisualAssetError(
                "visual weight source no longer serves the pinned revision %s of %s/%s "
                "(expected %d bytes, sha256 %s); no fallback to another revision"
                % (revision, spec["repo_id"], spec["filename"], spec["size"],
                   spec["sha256"]))
        return {"commit": revision.lower(), "sha256": spec["sha256"].lower(),
                "size": spec["size"]}
    url = hf_hub_url(spec["repo_id"], spec["filename"], endpoint="https://huggingface.co")
    first = get_hf_file_metadata(url, token=False, timeout=30)
    commit = first.commit_hash
    if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-fA-F]{40}", commit):
        raise VisualAssetError("visual weight source did not provide a pinned commit")
    pinned_url = hf_hub_url(spec["repo_id"], spec["filename"], revision=commit,
                           endpoint="https://huggingface.co")
    pinned = get_hf_file_metadata(pinned_url, token=False, timeout=30)
    if (pinned.commit_hash != commit or pinned.etag != first.etag or pinned.size != first.size
            or not isinstance(pinned.etag, str)
            or not re.fullmatch(r"[0-9a-fA-F]{64}", pinned.etag)
            or type(pinned.size) is not int or pinned.size <= 0):
        raise VisualAssetError("visual weight metadata lacks stable exact size/content SHA-256")
    return {"commit": commit, "sha256": pinned.etag, "size": pinned.size}


def _hf_fetch(spec, metadata, progress=None):
    """Fetch one allowlisted file through huggingface_hub; return its local path.

    NO HAND-ROLLED DOWNLOADER. The library brings resume, retry, the shared
    cache and the user's own token handling, and the registry asks packs not to
    ship their own.

    WHAT THE LIBRARY ADDS over a bespoke loop:
      * RESUME and RETRY. A drop 11 GB into a 12 GB file does not restart that
        file at zero, and a real 50-second stall was measured mid-way through a
        36.8 GB fetch.
      * THE OPERATOR'S TOKEN. `_pin_metadata` deliberately passes `token=False`
        for METADATA (pinning must not depend on a credential), which is why
        startup logs a resolved HF_TOKEN and the next line still warns
        "unauthenticated". The TRANSFER may legitimately use it, so a token is
        passed when one exists and omitted when it does not -- an anonymous
        install keeps working unchanged.
      * HTTPS and redirect handling are the library's, not a hand-written
        `HTTPRedirectHandler` subclass that had to be reasoned about here.

    The revision is PINNED to the commit `_pin_metadata` already verified, so
    this cannot follow a branch that moved. Verification is unchanged and still
    ours: `fetch_verified` hashes the returned bytes against the pinned sha256
    before publishing, so a poisoned or stale cache entry is still refused.
    """
    from huggingface_hub import hf_hub_download

    kwargs = {
        "repo_id": spec["repo_id"],
        "filename": spec["filename"],
        "revision": metadata["commit"],
    }
    token = _resolve_transfer_token()
    if token:
        kwargs["token"] = token
    if progress is not None:
        kwargs["tqdm_class"] = _progress_tqdm(progress, metadata["size"])
    try:
        return hf_hub_download(**kwargs)
    except VisualAssetError:
        raise
    except Exception as exc:  # noqa: BLE001 -- never leak a signed CDN URL
        raise VisualAssetError(
            "visual weight transfer failed (%s) for %s/%s: %s"
            % (type(exc).__name__, spec["repo_id"], spec["filename"],
               _scrub_transfer_error(exc))) from None


#: Parameter and header names that carry a credential. Matched case-insensitively
#: against a token's KEY, which is what makes the redaction robust: every bypass
#: found in review had a recognisable key and an unrecognisable shape.
_CREDENTIAL_KEYS = (
    "signature", "sig", "token", "secret", "credential", "password", "passwd",
    "apikey", "api_key", "api-key", "auth", "access_key", "accesskey",
    "sessionid", "session_id", "x-amz", "bearer", "hf_token", "cookie",
)

#: The visible placeholder, and the sentinel that stands in for it until the
#: very end so a later pass can never re-scan (and mangle) a redaction.
_REDACTION_PLACEHOLDER = "<credential redacted>"
_REDACTION_SENTINEL = "\x00CREDENTIAL_REDACTED\x00"

#: THE VALUE GRAMMAR (kibitz panel 2026-10-16: Codex gpt-6.1-sol + Gemini 4
#: Argon; the driver judged, Gemini's bounded grammar won because the rtx_vsr
#: installer's pip output and the HF error both arrive as ONE line, where a
#: wipe-the-line rule would erase the whole diagnostic).
#:
#: KEY: any identifier run containing a credential stem (so X-Authorization-
#: Token, X-Api-Key, Set-Cookie, hf_token all qualify), optionally quoted --
#: a JSON or Python-repr headers dict. The lookahead+backreference makes the
#: identifier match atomic, so a long non-matching run cannot backtrack.
_RX_KEY_STEMS = "|".join(re.escape(k) for k in _CREDENTIAL_KEYS)
_RX_KEY_IDENT = (
    r"(?<![A-Za-z0-9_.-])"
    r"(?=([A-Za-z0-9_.-]*?(?:" + _RX_KEY_STEMS + r")[A-Za-z0-9_.-]*))\1"
    r"(?![A-Za-z0-9_.-])"
)
#: VALUE: a quoted string (spaces kept whole, closing quote optional so a
#: truncated line still fails closed) or a bare run that may embed quoted
#: parts (username="a"), stopping before structural closers.
_RX_QUOTED = r'(?:"(?:\\.|[^"\\\r\n])*"?|\x27(?:\\.|[^\x27\\\r\n])*\x27?)'
_RX_ATOM = (
    r"(?:" + _RX_QUOTED
    + r'|[^\s"\x27,;}\])\r\n]+(?:' + _RX_QUOTED + r'[^\s"\x27,;}\])\r\n]*)*)'
)
#: An auth scheme word is consumed WITH the value after it.
_RX_SCHEME = (
    r"(?:(?:bearer|basic|token|digest|negotiate|hoba|mutual|oauth"
    r"|aws4-hmac-sha256|aws|scram-[a-z0-9-]+)[ \t]+)"
)
#: Comma/semicolon lists and k=v parameters continue the value, unless the
#: next item is itself a quoted dict key.
_RX_CONT_GUARD = r'(?![ \t]*\\?["\x27][A-Za-z0-9_.-]+\\?["\x27][ \t]*:)'
_RX_VALUE = (
    _RX_SCHEME + r"?" + _RX_ATOM
    + r"(?:[ \t]*[,;][ \t]*" + _RX_CONT_GUARD + _RX_ATOM
    + r"|[ \t]+[A-Za-z0-9_.-]+=" + _RX_ATOM + r")*"
)
_REDACT_RE = re.compile(
    r"(?i)(?:"
    # 1. a URL carrying a login (user:password@ or token@), raw or
    #    percent-encoded, with or without a scheme. A PLAIN URL is kept: it is
    #    the diagnostic (which repo, which file, which index), and a signed
    #    URL is still redacted whole through its ?...Signature= parameter by
    #    rule 2 plus the query collapse below (Sonnet QA, 2026-10-16).
    r'(?:(?<![a-z0-9+.-])[a-z][a-z0-9+.-]*(?:://|%3a%2f%2f)|(?<![:/\w])//)'
    r'[^\s"\x27<>)\]}/@]*(?:@|%40)[^\s"\x27<>)\]}]*'
    r"|"
    # 2. a credential key (quoted or not) + separator + its value; a separator
    #    at the end of a line takes the value from the next line
    r'(?:\\?["\x27])?' + _RX_KEY_IDENT + r'(?:\\?["\x27])?'
    r"[ \t]*(?:[:=]|->|=>|%3[ad])[ \t]*(?:\r?\n[ \t]*)?" + _RX_VALUE
    + r"|"
    # 3. a standalone Bearer and its value
    r"\bbearer[ \t]+" + _RX_VALUE
    + r")"
)

#: A URL's query string and fragment are where signed-URL secrets live, under
#: names no stem list can enumerate (?code=, ?sas=, ?jwt=, ?st=, Akamai
#: hdnts=..., OAuth #access_token=). So the query and fragment of every
#: scheme:// URL are redacted, EXCEPT a query made only of the harmless
#: parameters below; scheme, host and path stay as the diagnostic (Sonnet QA,
#: 2026-10-16).
_URL_QUERY_RE = re.compile(
    r'(?i)((?<![a-z0-9+.-])[a-z][a-z0-9+.-]*://[^\s?#"\x27<>)\]}]*)'
    r'([?#][^\s"\x27<>)\]}]*)')
_HARMLESS_QUERY_RE = re.compile(
    r"(?i)^\?(?:(?:download|raw|dl)=(?:true|false|1|0)&?)+$")

#: Punctuation that closes or ends a URL in prose, kept around a redaction.
_URL_CLOSERS = "\"')]}>,.;"


def _redact_url_query(match):
    base, rest = match.group(1), match.group(2)
    # An empty query/fragment ("...foo/?" ending a sentence) is punctuation.
    if _HARMLESS_QUERY_RE.match(rest) or rest.rstrip(",.;") in ("?", "#"):
        return match.group(0)
    # The WHOLE URL goes, host included: a signed URL's host is part of what
    # test_a_transfer_failure_never_exposes_a_signed_url forbids exposing.
    # Sentence punctuation after it is not part of the URL and is kept.
    core = rest.rstrip(",.;")
    return _REDACTION_SENTINEL + rest[len(core):]


def _redact_credentials(message):
    r"""Every credential-bearing run replaced, whatever shape it arrived in.

    ONE GRAMMAR, NOT LAYERS (kibitz panel, 2026-10-16). The earlier design was
    a header regex, a Bearer regex and a per-whitespace-token key filter, each
    blind to the others' shapes; two rounds of fixes still left a value on the
    next line, a prefixed header name, a quoted dict key, an arrow separator
    and ``password: <value>`` in the clear. Now a credential KEY (any
    identifier containing a stem from ``_CREDENTIAL_KEYS``, quoted or not),
    a SEPARATOR (``: = -> =>``, percent-encoded too, or end of line then the
    next line) and its VALUE (quoted strings, an auth scheme plus its token,
    comma/semicolon lists, k=v parameters) are matched as one unit and
    replaced; so is a URL carrying a login (``user:pass@host``), any URL or
    path that carries a query string or fragment (unless it is only
    ``download=true`` and the like) -- WHOLE, host included -- and a bare
    ``Bearer <value>``. A plain URL with no query survives as the diagnostic
    it is.

    WHAT SURVIVES, deliberately: text around a redacted value on the same line
    (a pip error or a Windows path after ``key = value`` is kept), and words
    that merely CONTAIN a stem with no separator after them (``tokenizer.json``,
    ``unauthorized;``) -- the old per-token rule redacted those and destroyed
    paths. A percent-encoded token is decoded (twice at most) and re-checked
    against the same grammar. The placeholder is written through a sentinel,
    so nothing re-scans a redaction.

    FAILS CLOSED: any internal error returns the placeholder alone.
    """
    try:
        import urllib.parse
        text = message if isinstance(message, str) else str(message)
        scrubbed = _REDACT_RE.sub(_REDACTION_SENTINEL, text)
        scrubbed = _URL_QUERY_RE.sub(_redact_url_query, scrubbed)
        out = []
        for raw_token in re.split(r"(\s+)", scrubbed):
            if not raw_token.strip():
                out.append(raw_token)
                continue
            # Closing punctuation around a URL (quotes, brackets, a trailing
            # comma or full stop) is kept around whatever replaces it.
            token = raw_token.rstrip(_URL_CLOSERS)
            tail = raw_token[len(token):]
            probe = token
            for _ in range(2):
                if "%" not in probe:
                    break
                unquoted = urllib.parse.unquote(probe)
                if unquoted == probe:
                    break
                probe = unquoted
            # ANY address with a query string loses the query -- with or
            # without a scheme, path-only ("url: /f?code=..." from requests),
            # IPv6 host, or percent-encoded ("%3F") -- because signed-URL
            # secrets live there under names no list can enumerate (Sonnet
            # QA, 2026-10-16). The whole address goes, host included (the
            # signed-URL contract in test_visual_assets_stdlib); a PLAIN
            # address with no query survives as the diagnostic. Query-shaped
            # means a "/" before the "?" or a "=" after it, so a sentence
            # ending in "?" is left alone.
            q = probe.find("?")
            # An EMPTY query is a question mark ending a sentence
            # ("...models/checkpoints?"), not an address.
            looks_like_query = (q >= 0 and probe[q + 1:] != ""
                                and ("/" in probe[:q] or "=" in probe[q + 1:]))
            if looks_like_query and not _HARMLESS_QUERY_RE.match(probe[q:]):
                out.append(_REDACTION_SENTINEL + tail)
                continue
            if _REDACTION_SENTINEL in token:
                # A redacted query parameter takes its whole address with it.
                if ("?" + _REDACTION_SENTINEL in token
                        or "&" + _REDACTION_SENTINEL in token):
                    out.append(_REDACTION_SENTINEL + tail)
                else:
                    out.append(raw_token)
                continue
            if probe != token and _REDACT_RE.search(probe):
                out.append(_REDACTION_SENTINEL + tail)
            else:
                out.append(raw_token)
        return "".join(out).replace(_REDACTION_SENTINEL, _REDACTION_PLACEHOLDER)
    except Exception:  # noqa: BLE001 -- a redactor must never raise or leak
        return _REDACTION_PLACEHOLDER


def _scrub_transfer_error(exc):
    r"""The exception's own message, credentials removed, plus path lengths.

    WHY THIS EXISTS. ``_hf_fetch`` used to report only ``type(exc).__name__``, so
    a Windows MAX_PATH failure arrived as a bare "visual weight transfer failed
    (FileNotFoundError)" with no path and no cause. That cost a cross-machine
    investigation to identify as a 261-character path, and it would cost it again
    -- because Windows does not say "too long" for this. The underlying
    ``os.rename`` raises WinError 3, "cannot find the path specified", while the
    5.22 GB blob it was moving sits happily on disk at 220 characters.

    WHY IT SCRUBS RATHER THAN OMITS. The caller's ``from None`` exists so a signed
    CDN URL can never reach a log, and that property is preserved -- see
    ``_redact_credentials``, which was rewritten after a review broke the first
    attempt five ways. A path is not a credential, and a path is what a reader
    needs.

    WHY IT APPENDS LENGTHS. The one fact that diagnoses this failure class is
    invisible in the text -- a 261-character path and a 238-character one look
    identical in a log line. So each path-shaped token is annotated with its own
    length, and anything past the Windows budget is named as such.

    IT MAY NOT RAISE, and the fallback is written so that it cannot either: an
    earlier version called ``exc.__class__.__name__`` unguarded, which an
    exception overriding attribute access can defeat. This runs inside an
    exception handler, where a formatter that throws replaces a useful error with
    a confusing one.
    """
    try:
        import re
        try:
            raw = str(exc)
        except Exception:                    # noqa: BLE001 -- __str__ may raise
            raw = ""
        message = _redact_credentials(raw or type(exc).__name__)

        notes = []
        # Paths may contain spaces, so a quoted run is taken whole first and the
        # bare form only picks up what is left.
        candidates = re.findall(r"'((?:[A-Za-z]:\\|/)[^']{8,})'", message)
        candidates += re.findall(r"(?:[A-Za-z]:\\|/)[^\s'\"]{8,}", message)
        seen = set()
        for candidate in candidates:
            trimmed = candidate.rstrip(".,;:)").replace("\\\\", "\\")
            if trimmed in seen:
                continue
            seen.add(trimmed)
            note = "%d chars" % len(trimmed)
            if len(trimmed) > _WINDOWS_PATH_BUDGET:
                note += " -- OVER the %d-char Windows path budget" % (
                    _WINDOWS_PATH_BUDGET,)
            notes.append("%s (%s)" % (trimmed, note))
        if notes:
            message += " [paths: %s]" % "; ".join(notes)
        return message
    except Exception:                        # noqa: BLE001 -- formatter only
        try:
            return type(exc).__name__
        except Exception:                    # noqa: BLE001 -- nothing is safe
            return "unprintable exception"
def _resolve_transfer_token():
    """The operator's HF token if one is set, else None. Never raises."""
    try:
        from ._otr_hf_auth import resolve_hf_token_runtime
    except ImportError:  # pragma: no cover -- flat (sys.path) import
        try:
            from _otr_hf_auth import resolve_hf_token_runtime  # type: ignore
        except ImportError:
            return None
    try:
        return resolve_hf_token_runtime()
    except Exception:  # noqa: BLE001 -- an anonymous install must still work
        return None


def _progress_tqdm(progress, total_bytes):
    """A real tqdm subclass that forwards byte counts to ``progress``.

    Subclassed rather than imitated, for the reason PBUG-20260906-08 cost a
    whole run: huggingface_hub treats `tqdm_class` as the tqdm PROTOCOL -- it
    reads and WRITES `.total` and calls `.refresh()` -- so a hand-rolled
    look-alike raises AttributeError mid-transfer. Inheriting gives the entire
    surface for free and cannot drift when the library touches a new attribute.
    """
    import io

    from tqdm.std import tqdm as _tqdm_base

    class _ProgressTqdm(_tqdm_base):  # type: ignore[misc, valid-type]
        def __init__(self, *args, **kwargs):
            kwargs.pop("name", None)
            kwargs.setdefault("file", io.StringIO())  # keep the console clean
            super().__init__(*args, **kwargs)

        def display(self, *args, **kwargs):
            # MUST NOT RAISE: a progress bar may never fail a 12 GB transfer,
            # and tqdm's refresh() leaks its class-level lock on any exception.
            try:
                progress(int(self.n or 0), int(self.total or total_bytes))
            except BaseException:  # noqa: BLE001
                pass
            return True

    return _ProgressTqdm


def _load_adapters(engines):
    """The adapter objects :func:`native_requests` asks, loaded for exactly
    ``engines`` -- no adapter module is imported for a lane nobody selected."""
    adapters = dict.fromkeys(
        ("zimage", "ltx", "sa3", "sd15", "lumina", "ideogram", "flux", "ltx25",
         "animatediff", "minimax_h3", "humo", "flux3", "moss", "qwen21",
         "krea2"))
    if "z_image_turbo" in engines:
        from ._otr_image_engines import z_image_turbo
        adapters["zimage"] = z_image_turbo
    if engines & _LTX_8GB_WEIGHT_ENGINES:
        from ._otr_video_engines.eng_ltx_8gb import Ltx8gbEngine
        adapters["ltx"] = Ltx8gbEngine()
    if "stable_audio_3" in engines:
        from ._otr_audio_engines import eng_stable_audio_3
        adapters["sa3"] = eng_stable_audio_3
    if "sd15" in engines:
        from ._otr_image_engines import sd15
        adapters["sd15"] = sd15
    if "lumina_image" in engines:
        from ._otr_image_engines import lumina_image
        adapters["lumina"] = lumina_image
    if "ideogram4_local" in engines:
        from ._otr_image_engines import ideogram4_local
        adapters["ideogram"] = ideogram4_local
    if set(engines) & {"flux3_klein", "flux3_klein_ref"}:
        from ._otr_image_engines import flux3_klein
        adapters["flux3"] = flux3_klein
    if "moss_image" in engines:
        from ._otr_image_engines import moss_image
        adapters["moss"] = moss_image
    if "qwen_image_21" in engines:
        from ._otr_image_engines import qwen_image_21
        adapters["qwen21"] = qwen_image_21
    if "krea2_turbo" in engines:
        from ._otr_image_engines import krea2_turbo
        adapters["krea2"] = krea2_turbo
    if "flux_gen1" in engines:
        from ._otr_image_engines.flux_gen1 import FluxGen1ImageEngine
        adapters["flux"] = FluxGen1ImageEngine()
    for key, family in (("animatediff", _ANIMATEDIFF_WEIGHT_ENGINES),
                        ("ltx25", _LTX25_WEIGHT_ENGINES),
                        ("minimax_h3", _MINIMAX_H3_WEIGHT_ENGINES),
                        ("humo", _HUMO_WEIGHT_ENGINES)):
        if engines & family:
            from . import _otr_video_engines  # noqa: F401 -- registers built-ins
            from ._otr_video_engines import registry as _vreg
            lanes = {}
            for eid in engines & family:
                engine = _vreg.get_engine(eid)
                lanes[eid] = engine() if isinstance(engine, type) else engine
            adapters[key] = lanes
    return adapters


class _NothingInstalled:
    """A ``folder_paths`` stand-in for planning: no weight is installed, and
    every category has one native root that does not exist."""

    _ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "__otr_nothing_installed__")

    @staticmethod
    def get_full_path(category, token):
        return None

    @classmethod
    def get_folder_paths(cls, category):
        return [cls._ROOT]


def planned_downloads(engines, env=None):
    """``{(category, basename)}`` the queue-time preflight would fetch for
    ``engines`` on a box that holds none of them.

    The same adapters and the same :func:`native_requests` the validator runs,
    so the answer cannot drift from the download it describes; no disk is
    read and nothing is fetched. An engine outside ``_COVERED`` contributes
    nothing, and a selection the preflight would refuse raises
    :class:`VisualAssetError` exactly as it would at queue time.
    """
    engines = {str(e) for e in engines if e} & _COVERED
    if not engines:
        return set()
    adapters = _load_adapters(engines)
    if adapters["ltx"] is not None:
        adapters["ltx"] = _NothingInstalledLtx(adapters["ltx"])
    requests = native_requests(engines, folder_paths=_NothingInstalled,
                               env=dict(env or {}), **adapters)
    return {(r["category"], r["token"]) for r in requests}


class _NothingInstalledLtx:
    """The LTX 0.9.8 adapter's names, with its on-disk lookups answering
    "not installed" to match :class:`_NothingInstalled` -- its path methods
    read the real models root, which a planning call must not touch."""

    def __init__(self, inner):
        self._inner = inner

    def _ckpt_name(self):
        return self._inner._ckpt_name()

    def _t5_name(self):
        return self._inner._t5_name()

    @staticmethod
    def _ckpt_path():
        return None

    @staticmethod
    def _t5_path():
        return None


def _refuse_missing_node_packs(engines):
    """Refuse at QUEUE time a video engine whose ComfyUI node classes are not
    registered -- before any weight download, writer pass or render.

    PBUG-20260925-02: a fresh Manager install queued otr_8gb_animatediff on a
    box without ComfyUI-AnimateDiff-Evolved. The gate fetched 3.9 GB of
    weights, the writer wrote three acts, the base video encoded 4,664
    frames, and the run failed 18 minutes in on ADE_AnimateDiffLoaderGen1 --
    the engine's own ``assert_usable`` knew, but only the render driver ever
    asked it. The same table it reads (``_node_candidates``) is read here, at
    the one point a refusal is still free.

    NODE CLASSES ONLY, on purpose. Each engine's ``assert_usable`` also checks
    its weight files, and this gate is about to fetch exactly those, so calling
    it here would refuse every fresh box for weights it was about to download.
    Engines without a node table (the procedural visualizers) pass through; an
    unregistered id is the registry's refusal, not this one's. The message
    leads with what to do; the class names come after.
    """
    # GUARDED, like every other import in this gate: the runtime-bridge tests
    # fake the package tree and stub only the modules this function needs, so
    # a bare import here is the isolation break the docstring below warns
    # about. No engine registry means nothing to check -- the render driver's
    # own `assert_usable` still stands behind this.
    try:
        try:
            from ._otr_video_engines import registry as _vreg
            from ._otr_video_engines import wrapper_bridge as _wb
        except ImportError:  # pragma: no cover -- flat test imports
            from _otr_video_engines import registry as _vreg  # type: ignore
            from _otr_video_engines import wrapper_bridge as _wb  # type: ignore
    except ImportError as exc:
        log.warning("[OTR.assets] node-class check skipped (no engine registry): %s", exc)
        return
    # `node_class_mappings` never raises: with no ComfyUI registry it returns
    # {} (wrapper_bridge.py:79-83). An empty map is "nothing to check", not
    # "every class is missing" -- refusing the whole graph with an install
    # message for CheckpointLoaderSimple would be the wrong failure (agy QA).
    # Inside the server the map always holds the core nodes.
    mapping = _wb.node_class_mappings()
    if not mapping:
        log.warning("[OTR.assets] node-class check skipped: no ComfyUI node registry")
        return
    problems = []
    for name in sorted(engines):
        kind = "video"
        try:
            eng = _vreg.get_engine(name)
        except Exception:  # noqa: BLE001
            # An IMAGE engine may declare a core-version probe (flux3_klein needs
            # a CLIPLoader type added in ComfyUI v0.41.0, moss_image one added in
            # v0.42.0, qwen_image_21 a node added in v0.37.0, krea2_turbo a core of
            # v0.30.0 or newer). Ask it here, at the one point a refusal is still free, and
            # check its node table below.
            try:
                try:
                    from ._otr_image_engines import registry as _ireg
                except ImportError:  # pragma: no cover -- flat test imports
                    from _otr_image_engines import registry as _ireg  # type: ignore
                eng = _ireg.get_engine(name)
                kind = "image"
            except Exception:  # noqa: BLE001
                continue
            probe = getattr(eng, "core_problem", None)
            if callable(probe):
                try:
                    message = probe(mapping)
                except Exception:  # noqa: BLE001 -- probes never fail a workflow
                    message = None
                if message:
                    problems.append("%s -- the image engine '%s'" % (message, name))
                    continue
        table = getattr(eng, "_node_candidates", None)
        if not callable(table):
            continue
        try:
            candidates = dict(table())
        except Exception:  # noqa: BLE001 -- a table that cannot be read is not a miss
            continue
        absent = []
        for _logical, names in candidates.items():
            try:
                _wb.resolve_node_class(tuple(names), mapping)
            except Exception:  # noqa: BLE001 -- collect EVERY miss before raising
                absent.append("/".join(names))
        if absent:
            # THE FIX FIRST, AND THE RIGHT ONE. Measured 2026-09-25 from the
            # live server's /object_info `python_module`: every class any
            # shipped engine asks for is ComfyUI CORE (`nodes`, `comfy_extras`)
            # except AnimateDiff-Evolved's ADE_* pair. So a missing class is
            # a pack to install only when a known pack provides it
            # (`wrapper_bridge._PACK_FOR_PREFIX`); otherwise it is a ComfyUI
            # too old to have the node, and "install a pack" would send the
            # user hunting for something that does not exist.
            hint = getattr(eng, "NODE_PACK_HINT", None)
            if not hint:
                packs = {}
                for entry in absent:
                    for candidate in entry.split("/"):
                        for prefix, pack, _url in getattr(_wb, "_PACK_FOR_PREFIX", ()):
                            if candidate.startswith(prefix):
                                packs[pack] = True
                if packs:
                    hint = ("Install %s from ComfyUI Manager, then restart ComfyUI"
                            % " and ".join(sorted(packs)))
                else:
                    hint = ("Update ComfyUI: these are built-in ComfyUI nodes that "
                            "this version does not have")
            problems.append("%s -- the %s engine '%s' needs node classes "
                            "that are not registered on this server: %s"
                            % (hint, kind, name, ", ".join(absent)))
    if problems:
        raise VisualAssetError(
            "%s. Nothing was downloaded or rendered; fix this and press Run "
            "again." % "; ".join(problems))


def _boot_fix(bc, known, state):
    """The exact change that makes this boot acceptable, and what is unmet.

    Judged against the CHEAPEST accepted contract -- the one this boot misses
    by the fewest knobs -- so a card is never sent to a boot it does not need
    (Cursor review, 2026-09-26). Each knob names its own correction: Sage on,
    ``--cpu`` on, or pinned memory left on for a contract that needs it off.
    A Sage state the probe could not read is reported as exactly that, never
    blamed on a Sage that may already be off; the probe's reason follows in
    ``unmet``.
    """
    best = min(known, key=lambda c: len(bc.check_running_server(c, state=state)))
    unmet = bc.check_running_server(best, state=state)
    spec = bc.contract_spec(best)
    clauses = []
    if spec["sage_attention"] is False and state.get("sage_attention"):
        clauses.append("without SageAttention")
    if spec["cpu"] is False and state.get("cpu"):
        clauses.append("without --cpu")
    if spec["disable_pinned_memory"] and not state.get("disable_pinned_memory"):
        clauses.append("with --disable-pinned-memory")
    sage_unread = (spec["sage_attention"] is False
                   and state.get("sage_attention") is None)
    if clauses:
        fix = "Restart ComfyUI " + " and ".join(clauses)
        if sage_unread:
            # Name the unreadable Sage too, not only the flag that is wrong
            # (Sonnet review, 205e96ad).
            fix += ", and confirm it runs without SageAttention (the check could not read it)"
        return fix, unmet
    if sage_unread:
        return ("Could not confirm ComfyUI is running without SageAttention",
                unmet)
    return "Restart ComfyUI to match the %r boot" % best, unmet


def _refuse_unmet_boot_contracts(engines, state=None):
    """Refuse at QUEUE time a video engine this server was not BOOTED for --
    before any weight download, writer pass or render.

    THE SECOND HALF OF THE SAME LESSON (PBUG-20260925-02, and the 2026-09-25
    rule: a check the render asks that is knowable at t=0 is asked at t=0).
    An engine that declares boot contracts WITHOUT ``default`` -- MiniMax H3
    today, which needs SageAttention off -- cannot run on a boot that breaks
    its contract, and its own ``assert_usable`` says so only at the first
    video beat. Once its weights auto-download (2026-09-26) that
    would be ~39 GB fetched, a script written and every voice rendered before
    the refusal.

    ONE SOURCE OF TRUTH: the same ``boot_contracts`` checks the adapter's
    render-time ``_assert_boot_contract`` runs. A production policy carries no
    ``launch``, so -- as at render time -- the boot is matched against the
    engine's OWN compatible contracts: met if any one of them is satisfied,
    otherwise refused naming the engine's FIRST declared contract, whose argv
    is the fix. An engine that runs on ``default`` passes untouched, and an
    unreadable boot state (no ComfyUI -- tests, CLI) skips this gate: the
    render-time check still stands behind it.
    """
    try:
        try:
            from ._otr_video_engines import registry as _vreg
            from ._otr_shared import boot_contracts as _bc
        except ImportError:  # pragma: no cover -- flat test imports
            from _otr_video_engines import registry as _vreg  # type: ignore
            from _otr_shared import boot_contracts as _bc  # type: ignore
    except ImportError as exc:
        log.warning("[OTR.assets] boot-contract check skipped (no engine registry): %s", exc)
        return
    state = _bc.running_server_boot_state() if state is None else dict(state)
    if not state.get("available"):
        log.warning("[OTR.assets] boot-contract check skipped: %s",
                    state.get("error") or "boot state unavailable")
        return
    problems = []
    for name in sorted(engines):
        try:
            eng = _vreg.get_engine(name)
            eng = eng() if isinstance(eng, type) else eng
            allowed = tuple(_bc.compatible_contracts_for_engine(eng))
        except Exception:  # noqa: BLE001 -- an unregistered id is the registry's refusal
            continue
        if not allowed or _bc.DEFAULT in allowed:
            continue
        # Unknown contract names are skipped, as the render-time
        # identification skips them (boot_contracts.contract_from_running_server
        # filters its candidates the same way); only an engine that declares NO
        # known contract is refused, by name. Then: met when ANY known contract
        # is satisfied by this boot.
        known = tuple(c for c in allowed if _bc.known_contract(c))
        if not known:
            problems.append("the video engine '%s' declares no boot contract "
                            "this pack can check (%s)" % (name, ", ".join(allowed)))
            continue
        if any(not _bc.check_running_server(c, state=state) for c in known):
            continue
        fix, unmet = _boot_fix(_bc, known, state)
        problems.append(
            "%s -- the video engine '%s' cannot run on the boot this server "
            "has: %s" % (fix, name, "; ".join(unmet) or "no accepted boot matches"))
    if problems:
        raise VisualAssetError(
            "%s. Nothing was downloaded or rendered; fix this and press Run "
            "again." % "; ".join(problems))


def ensure_prompt_visual_assets(prompt, unique_id):
    """Called by the already-wired validator before the writer may execute."""
    from ._otr_shared.public_engines import resolve_engine_id
    from ._otr_shared import route_freeze, env as otr_env
    # Resolved through the GUARDED helper, not a hard import: the runtime-bridge
    # tests fake a package tree in sys.modules and stub only the submodules this
    # function needs, so a bare import here is an isolation break that a full-suite
    # run hides (an earlier test leaves `_otr_shared` in sys.modules) and a
    # single-file run exposes. An empty map is fail-safe -- nothing is skipped and
    # every image engine is required -- but it must never be SILENT, because that
    # is the fix quietly not applying.
    role_video_slots = _default_role_video_slots()
    if not role_video_slots:
        log.warning("[OTR.assets] role->video-slot map unavailable; requiring every "
                    "selected image engine (no no-still skipping this run)")
    plan = plan_prompt(prompt, unique_id, resolve_video=resolve_engine_id,
                       freeze_video=route_freeze.freeze_role_engines,
                       role_video_slots=role_video_slots)
    for note in plan["skipped"]:
        log.warning("[OTR.assets] %s", note)
    # The node-pack and boot checks come FIRST: a graph that cannot run must
    # not cost a download (PBUG-20260925-02).
    _refuse_missing_node_packs(plan["engines"])
    _refuse_unmet_boot_contracts(plan["engines"])
    if plan["omlx_writer"]:
        # Asked before the other slot's writer is fetched: a machine that cannot run
        # one of the two must not download the other first.
        from ._otr_omlx_backend import host_problem
        problem = host_problem()
        if problem:
            raise RuntimeError(problem)
    if plan["smalltide_device"] is not None:
        # The Qwen4 writer is not a ComfyUI model file, so it has its own pinned
        # installer. It says whether this machine can run it before it fetches.
        from comfy import model_management
        from ._otr_shared.device_options import resolve_device
        from ._otr_smalltide_install import ensure_installed
        ensure_installed(resolve_device(plan["smalltide_device"], fallback="cuda"),
                         cancel=model_management.throw_exception_if_processing_interrupted)
    if plan["omlx_writer"]:
        from comfy import model_management
        from ._otr_omlx_backend import ensure_installed as ensure_omlx_installed
        ensure_omlx_installed(
            cancel=model_management.throw_exception_if_processing_interrupted)
    engines = plan["engines"] & _COVERED
    writer_models = set(plan.get("writer_models") or ())
    if not engines and not writer_models:
        return {"status": "not-covered", "notes": plan["skipped"], "receipts": []}
    import folder_paths
    from comfy import model_management
    adapters = _load_adapters(engines)
    cancel = model_management.throw_exception_if_processing_interrupted
    cancel()

    def resolve():
        return native_requests(engines, folder_paths=folder_paths,
                               env=otr_env.snapshot(), writer_models=writer_models,
                               **adapters)

    requests = resolve()
    receipts, gui_progress = _acquire(requests, folder_paths=folder_paths,
                                      cancel=cancel, reresolve=resolve)
    cancel()
    if gui_progress is not None:
        gui_progress.update_absolute(1000)
    log.info("[OTR.assets] READY engines=%s writers=%s files=%d (availability "
             "only; render/GPU/publish success not qualified)",
             ",".join(sorted(engines)) or "-", ",".join(sorted(writer_models)) or "-",
             len(requests))
    return {"status": "ready", "engines": sorted(engines), "receipts": receipts,
            "notes": plan["skipped"]}


def ensure_writer_weights(model_id):
    """A Comfy-native writer's weight on disk before ``request_slot`` loads it.

    The SAME pinned, hash-verified fetch the queue-time preflight runs (one
    download path, not two), for a caller that reached the writer without that
    preflight: an isolated writer graph without the validator, or a second
    writer pick the plan could not see. A file already in place costs a folder
    lookup and nothing else. Returns the path ComfyUI's loader will open."""
    return _ensure_one("Comfy-native writer", model_id, writer_models={model_id})


def ensure_upscale_weights(filename):
    """An upscaler checkpoint on disk before the upscale engine loads it.

    The upscaler is chosen on OTR_SilentComposite, which sits outside the
    validator's gate walk, so the queue-time preflight never sees the pick --
    and the composite skips the model entirely when no clip needs it. So the
    engine asks here, at load, and a failed fetch fails only the upscale step
    rather than refusing the episode. Same pinned, hash-verified download as
    the preflight. Returns the path the engine will open."""
    return _ensure_one("upscale model", filename, upscale_models={filename})


def _ensure_one(what, name, **selection):
    """Fetch the one weight ``selection`` names, if missing; return its path."""
    import folder_paths
    from comfy import model_management
    from ._otr_shared import env as otr_env

    def resolve():
        return native_requests(set(), folder_paths=folder_paths,
                               env=otr_env.snapshot(), **selection)

    requests = resolve()
    if len(requests) != 1:
        raise VisualAssetError("%r names %d %s weights; expected one"
                               % (name, len(requests), what))
    _acquire(requests, folder_paths=folder_paths,
             cancel=model_management.throw_exception_if_processing_interrupted,
             reresolve=resolve)
    return resolve()[0]["path"]


def _acquire(requests, *, folder_paths, cancel, reresolve):
    """Fetch every request whose file is missing, each verified against its pin,
    then re-resolve and insist nothing moved. Shared by the queue-time preflight
    and :func:`ensure_writer_weights`. Returns ``(receipts, gui_progress)``."""
    missing = [r for r in requests if r["path"] is None]
    receipts = []
    gui_progress = None
    for item in requests:
        if item["path"] is not None:
            log.info("[OTR.assets] EXISTING %s/%s bytes=%d native=%s "
                     "(preserved; content hash/GPU compatibility not qualified)",
                     item["category"], item["token"], item["path"].stat().st_size, item["path"])
    if missing:
        from huggingface_hub import hf_hub_url, get_hf_file_metadata
        from ._otr_visual_asset_download import fetch_verified
        # Finish source validation and report total bytes before transferring.
        for item in missing:
            cancel()
            try:
                item["metadata"] = _pin_metadata(item["spec"], hf_hub_url=hf_hub_url,
                                                get_hf_file_metadata=get_hf_file_metadata)
            except VisualAssetError:
                raise
            except Exception as exc:
                status = getattr(getattr(exc, "response", None), "status_code", None)
                raise VisualAssetError(("visual weight metadata failed (%s, HTTP %s) for %s/%s; "
                                        "no token acquisition or fallback. %s" %
                                        (type(exc).__name__, status, item["spec"]["repo_id"],
                                         item["spec"]["filename"],
                                         item.get("without") or "")).strip()) from None
            meta = item["metadata"]
            log.info("[OTR.assets] PLAN %s/%s revision=%s bytes=%d sha256=%s",
                     item["spec"]["repo_id"], item["spec"]["filename"],
                     meta["commit"], meta["size"], meta["sha256"])
        # "no resume/retry" was true of the hand-rolled loop and is FALSE
        # now: the transfer goes through huggingface_hub, which resumes and
        # retries. A log line that still claimed otherwise would be read as
        # a live warning by the next operator staring at a 36.8 GB fetch.
        log.info("[OTR.assets] missing files=%d total_download_bytes=%d; "
                 "no packs, no substitution; resume/retry via huggingface_hub",
                 len(missing), sum(item["metadata"]["size"] for item in missing))
        # Use Comfy's native execution-context hook, not a server/API call or
        # worker thread. The total-only constructor also supports older Comfy.
        from comfy.utils import ProgressBar
        from ._otr_models_root import model_type_dir as _model_type_dir
        total_download_bytes = sum(item["metadata"]["size"] for item in missing)
        completed_bytes = 0
        gui_progress = ProgressBar(1000)
        gui_progress.update_absolute(0)
        for item in missing:
            cancel()
            # Native order wins; never silently switch to a writable alternate.
            # The owner answers with the folder ComfyUI reads first for this
            # type (under an env pin when one of them sits there).
            destination = _model_type_dir(item["category"],
                                          folder_paths=folder_paths) / item["token"]
            started = time.monotonic()
            last_report = [0.0]

            def progress(done, total):
                # A final chunk is not yet hash-verified/published. Reserve the
                # last 1% until every receipt and native-loader recheck passes.
                # Do not swallow interruption raised by Comfy's progress hook.
                gui_progress.update_absolute(min(
                    990, 990 * (completed_bytes + done) // total_download_bytes))
                now = time.monotonic()
                if done in (0, total) or now - last_report[0] >= 5:
                    log.info("[OTR.assets] DOWNLOAD %s bytes=%d/%d elapsed_s=%.1f",
                             item["token"], done, total, now - started)
                    last_report[0] = now

            receipt = fetch_verified(item["spec"], destination, item["metadata"],
                                     fetch=_hf_fetch, cancel=cancel, progress=progress)
            receipts.append(receipt)
            native = _native_path(folder_paths, item["category"], item["token"])
            if not _same_file(native, destination):
                raise VisualAssetError("download completed but native loader does not resolve "
                                       "the destination; no path repair")
            completed_bytes += item["metadata"]["size"]
            log.info("[OTR.assets] %s %s bytes_verified=%d elapsed_s=%.1f native=%s",
                     receipt["status"].upper(), item["token"], receipt["bytes_verified"],
                     time.monotonic() - started, native)
        # Re-resolve adapter picks as well as native token identity after writes.
        after = reresolve()
        if ([(r["category"], r["token"]) for r in after]
                != [(r["category"], r["token"]) for r in requests]
                or any(r["path"] is None for r in after)):
            raise VisualAssetError("visual asset selection changed or remains missing after "
                                   "download; stopping before writer")
    return receipts, gui_progress
