# Renting a GPU

For the lanes your own card cannot hold. Written for RunPod, but nothing here is
RunPod-specific beyond the paths.

This needs the **git clone**, not a Manager install — the provisioning script is
not in the registry bundle.

---

## Size the pod

| What you want to run | Start with |
|---|---|
| The default AnimateDiff episode path | 8 GB NVIDIA |
| HuMo 14B | 16 GB+ NVIDIA, 32 GB+ host RAM |
| LTX 2.5 at the shipped 1664x960 | 32–48 GB NVIDIA, 100 GiB+ cgroup RAM — take a 48 GB L40S first |

A 24 GB card reached the decode stage on LTX 2.5 and ran out of GPU memory there,
so it is not the cheap answer it looks like.

For the heavy lanes, also give yourself:

- **100 GiB effective cgroup RAM** and **150 GiB free** on whichever filesystem
  holds the models;
- a 200 GB container disk, or a network volume under `/workspace` with the model
  tree on it;
- ports 8188 (ComfyUI) and SSH.

Those figures cover the whole stack — weights, writer cache, isolated voice
runtime, page cache and output room. No single engine wants 100 GiB by itself.

## Provision

One bootstrap does everything: finds the template's real ComfyUI tree, pins
ComfyUI core and the partner packs, repairs the CUDA mismatch these images
usually have, clones or fast-forwards OTR from `main`, downloads the
automatic lanes, warms the writer, verifies the manual tiers, and prints one
receipt.

For automatic selection by VRAM, clear the overrides, then run the script:

```bash
unset OTR_PROVISION_WORKFLOW OTR_WITH_INDEXTTS2
bash scripts/otr_pod_provision.sh
```

Run it from the OTR checkout. It picks `otr_16gb_video` on a 16 GB or larger
card and `otr_8gb_animatediff` on anything from 8 GB up to that. Or name the
workflow yourself instead of letting it detect the card:

```bash
export OTR_PROVISION_WORKFLOW=otr_16gb_low
bash scripts/otr_pod_provision.sh
```

Any workflow id works -- the `otr_*` names in `workflows/`. There are no machine
classes; a 10-15 GB card runs an 8 GB workflow, or tries a 16 GB one at its own
risk.

Read the receipt it prints before launching anything. It is the difference
between "the weights are there" and "the weights were attempted."

## Weights that need a licence click

A few picks are gated. Accept the licence on the model's Hugging Face page while
signed in, then `hf auth login` on the pod. The grid in
[MACHINES.md](MACHINES.md#will-this-engine-run-on-my-machine) marks each one
GATED; everything else downloads without an account.

## Launch and prove it

After provisioning, boot ComfyUI on the pod with
`main.py --listen 0.0.0.0 --port 8188`, then drive one leg with
`scripts/otr_canonical_api_run.py --comfyui-url http://127.0.0.1:8188`
and the workflow you provisioned (`--workflow-id <workflow id>`). A pod runs
Linux, and the writer the `otr_16gb_*` workflows ship runs on Windows only, so
for those add `--creative-model comfy_native:gemma4-12b-int8-convrot
--technical-model comfy_native:gemma4-12b-int8-convrot`. The full
boot-and-qualify recipe is in [apple/RUNPOD_INSTALL.md](https://github.com/jbrick2070/ComfyUI-OldTimeRadio/blob/main/apple/RUNPOD_INSTALL.md) section 5. You can
instead load `workflows/otr_canonical.json` in the UI, set the dropdowns for
the lane you rented the box for, and queue one episode.

**The proof is a file in `otr/obs/`.** Not a green log, not a finished queue — a
published episode.

Once the weights are on disk, five quiet minutes means something is wrong and you
should read the log. **That rule does not apply to the first run**, which is
still downloading tens of gigabytes and then writing a whole script before it
draws anything. Do not kill a healthy first fetch because `otr/obs/` is empty.

## Pull your work off before you stop the pod

Copy `otr/obs/` down first. Then stop it. A stopped pod's disk is not a place to
keep anything you want.

---

## Worth knowing

**The registry install works.** On a pod you still want the git clone, but for
the reason above — the scripts — not because Manager is broken.

**Do not put licensed local-only weights on rented hardware.** If a model came to
you under terms that assume your own machine, a rented box is not your own
machine.

---

[apple/RUNPOD_INSTALL.md](https://github.com/jbrick2070/ComfyUI-OldTimeRadio/blob/main/apple/RUNPOD_INSTALL.md) in the GitHub tree carries the rest: the failure atlas,
hand-driven multi-leg sweep and soak loops, driving a pod from a second machine,
ending an overnight campaign safely (RunPod self-stop), and the evidence ledger.
It does not ship in a Manager install.
