---
repo_id: RadixArk/Qwen4-35B-A3B-NVFP4
license: apache_2_0
license_audit_status: mit_equivalent
verdict_date: 2026-12-30
audit_method: hf_model_api_card_and_license_file_read
reviewer: claude_code_2026-12-30
---

# RadixArk/Qwen4-35B-A3B-NVFP4 license audit

## Verdict

Apache 2.0 -- MIT-equivalent permissive for the OTR catalog's purposes.
The Hugging Face model API for `RadixArk/Qwen4-35B-A3B-NVFP4` reports card
license `apache-2.0` and `gated: false`, read without a token on 2026-12-30 at
revision `b5e5f103d0413640b83981af5b9cb932fd0e6d53`, the revision OTR pins. The
repo carries the Apache 2.0 text as its `LICENSE` file, which OTR downloads with
the weights. It holds a 4-bit (NVFP4) conversion of `Qwen/Qwen4-35B-A3B`, named
as its base model. Catalog `license_audit_status` is `mit_equivalent`.

## Source

Hugging Face model API: https://huggingface.co/api/models/RadixArk/Qwen4-35B-A3B-NVFP4
  -- `cardData.license = apache-2.0`, `gated = false`,
  `cardData.base_model = Qwen/Qwen4-35B-A3B`.

## OTR disposition

- The catalog row `smalltide:qwen4-35b-a3b-nvfp4` names this repo as its
  `hf_repo_id`. Every file OTR downloads from it is pinned by revision, size and
  sha256 in `_otr_smalltide_install.MODEL_FILES`. The repo's Python files are not
  downloaded.
- `prompt_profile = modern`. Eligible for the creative slot and the technical
  slot.

## Notes

The row downloads two more things, each with its own license:

- its draft model, `RadixArk/Qwen4-35B-A3B-Dflash2`. The model API reports card
  license `apache-2.0` and `gated: false`, read without a token on 2026-12-30 at
  the pinned revision `162f0a55c9d0649a91eaf7d4514df15f6c5c95c8`, and the repo
  carries the Apache 2.0 text as its `LICENSE`. It is not a writer by itself and
  has no dropdown row, so it has no audit target of its own: it guesses ahead and
  the main model checks every guess. Its files are pinned in
  `_otr_smalltide_install.DRAFT_FILES`;
- SmallTide v0.4.4 (https://github.com/raspy135/SmallTide), the program that runs
  both, under the MIT license. Its `LICENSE` and `CREDITS.md` are installed beside
  the program.
