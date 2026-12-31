---
repo_id: omko-ai/Qwen4-35B-A3B-AppleSilicon-24GB-MLX
license: community
license_audit_status: research_lane
verdict_date: 2026-12-30
audit_method: hf_model_api_card_and_license_file_read
reviewer: claude_code_2026-12-30
---

# omko-ai/Qwen4-35B-A3B-AppleSilicon-24GB-MLX license audit

## Verdict

Not a standard open license. The repository carries the **Omko Open Model License
1.0** (Focsle AI Ltd., last updated 2026-11-10) as its `LICENSE`, and a `NOTICE`
naming the model it was made from. Read at revision
`96ea17d79bbd7cca8e900636f05c8d85d891610d`, the revision OTR pins. The repo is not
gated. Catalog `license_audit_status` is `research_lane`.

What it says, in short; the file itself decides:

- free to use, commercial use included, while your yearly revenue is below 10
  million US dollars;
- the license starts when you download or use the model and ends five years later,
  or earlier when a limit is passed;
- unmodified copies may be passed on up to 100 times in total; changed copies may
  not be passed on at all without a separate license;
- the maker claims no ownership of what the model writes.

Whoever downloads the model accepts these terms, so the pack names the license in
the writer's help text and in WRITERS.md.

## Source

https://huggingface.co/omko-ai/Qwen4-35B-A3B-AppleSilicon-24GB-MLX
  -- `LICENSE` and `NOTICE`, read in full.

## OTR disposition

- The catalog row `omlx:qwen4-35b-a3b-mlx-24gb` names this repo as its
  `hf_repo_id`. Every file OTR downloads from it is pinned by revision, size and
  sha256 in `_otr_omlx_backend.SERVED_FILES` and `LICENSE_FILES`. The license and the
  notice are downloaded with the weights. The repo's Python files are not
  downloaded.
- OTR never passes the model on: each user's own machine downloads it from its maker.
- `prompt_profile = modern`. Eligible for the creative slot and the technical slot.
- It ships only in the `otr_mac24_*` workflows. No other workflow selects it.

## Notes

The row uses two more things, each with its own license:

- five tokenizer files from `RadixArk/Qwen4-35B-A3B-NVFP4`, under Apache 2.0; see
  [that repo's audit](model-license-radixark--qwen4-35b-a3b-nvfp4.md);
- oMLX (https://github.com/jundot/omlx), the program that runs the model, under
  Apache 2.0. The user installs it; the pack does not download it.
