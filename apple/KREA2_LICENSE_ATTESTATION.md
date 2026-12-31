# Krea 2 Turbo -- licence attestation

Records the terms this build honors for the `krea2_turbo` still engine. Modelled on
[QWEN_IMAGE_21_LICENSE_ATTESTATION.md](https://github.com/jbrick2070/ComfyUI-OldTimeRadio/blob/main/apple/QWEN_IMAGE_21_LICENSE_ATTESTATION.md).
**This is NOT a grant**: Krea published public weights under a standing public
licence and no individual grant exists or was sought. What is recorded is the PUBLIC
agreement and the narrow reading this build adopts. Not legal advice.

This is the LOCAL engine. `cloud_krea_2_turbo` paints through a paid partner API and
is governed by that service's terms, not by this page.

## 1. What is fetched, and from where

Krea's own repository `krea/Krea-2-Turbo` is gated (Hub API `gated: auto`, read
2026-12-31). The pack fetches from Comfy-Org's public repackage
**`Comfy-Org/Krea-2`** (Hub API `gated: false`, licence tag `other`), at the exact
pinned revision `588feaf955b08b9ac4723eeb751752ab045dba71`, with no token. The text
encoder is the copy `flux3_klein` already pins, from `ml-resources/flux-3-image-klein-comfy`
at revision `3ba0f7064cbb1666a71e2820d3cc5c2273bb6cd0`; it has the same SHA-256 as the
file of the same name in the Krea repackage.

| file | bytes | SHA-256 |
| :-- | --: | :-- |
| `diffusion_models/krea2_turbo_int8_convrot.safetensors` | 13,492,686,496 | `8e4eeda70dd5037ab1ba2bef6b417f9f901e26093117cf397f741fc1fdaaf3f1` |
| `text_encoders/qwen3vl_4b_int8_convrot.safetensors` | 4,858,559,240 | `32de113cbf8282b02cbff0794b637b9d6676da09314a1db5a30bcea9bf4ee01c` |
| `vae/qwen_image_vae.safetensors` | 253,806,246 | `a70580f0213e67967ee9c95f05bb400e8fb08307e017a924bf3441223e023d1f` |

All three hashes were recomputed from the bytes downloaded from the Krea repackage on
2026-12-31. The pack's fetch refuses any other bytes (`_pin_metadata`). No GGUF is
used anywhere.

## 2. The terms (Krea 2 Community License Agreement v.1, June 22, 2026), as read

Read in full from `LICENSE.pdf` in `Comfy-Org/Krea-2` on 2026-12-31 (137,711 bytes,
SHA-256 `b82a2805162bde714a4eb27b9063c4fc3345d08a30be055134a6160e5430ba74`).

* **Acceptance:** downloading, using or distributing the model means you agree to the
  terms. The pack fetches the files silently at queue time, so the person who picks
  the engine is the one bound.
* **Grant (s2.1):** a limited, non-transferable, revocable, royalty-free licence to
  use, reproduce, distribute and modify the model and to generate outputs.
* **Commercial use (s2.3)** of the model or its outputs is allowed only while you and
  your affiliates have total annual revenue under US$1,000,000 (trailing twelve
  months, all sources). At or above it, a separate enterprise licence from Krea is
  needed first, and commercial use must stop until then.
* **Distribution (s3):** a copy of the agreement, the name "Krea" first in a derived
  model's name, and an attribution notice. The pack does not redistribute weights; the
  user's machine fetches them.
* **Content filtering (s4.2):** whoever deploys the model must put reasonable measures
  in place against prohibited or unlawful content. The agreement's own examples include
  open-source classifiers, moderation services, and **manual human review**.
* **AI disclosure (s4.3):** say that outputs were made with AI where a law, regulation
  or platform policy requires it.
* **Acceptable Use Policy (s4.4):** incorporated by reference. It is a separate
  document on Krea's site and was NOT read here.
* **Outputs (s5.3):** you own the outputs, and you alone are responsible for them.
* **Indemnity (s8):** you defend and indemnify Krea for claims from your use,
  including claims from a failure to put content filters in place.
* **Termination (s9):** automatic on any breach, on 30 days' notice for any reason,
  or on suing Krea **or anyone else** over the model, its outputs or the agreement.
  The model must then be deleted.
* **Law (s10.1):** Delaware, USA.

## 3. The reading this build adopts

* `commercial_clean = False` -- the same shelf as `flux3_klein`, whose licence also
  carries a revenue limit. Opt-in only (`default_roles = ()`); never a default, and no
  shipped workflow selects it.
* The pack adds no content filter of its own to this or any other engine. The s4.2
  duty is therefore the user's: a person who watches each episode before publishing it
  is doing the manual human review the agreement names as one of the acceptable
  measures. Someone who runs it unattended for other people needs their own filter.
* Whether you are under the revenue limit is the user's call. The pack does not check.
* The pack's rights receipt is advisory (standing ruling: always publish to otr/obs).

## 4. Re-check triggers

Re-read the licence and re-verify the hashes if Krea updates the agreement or its
Acceptable Use Policy, or if Comfy-Org's repackage moves off the pinned revision.
