# Draft reply to r/comfyui "The Slop Coding Plague" (u/C__reddit, 2026-12-02)

Post: https://www.reddit.com/r/comfyui/s/U7TAPGLAkJ
Status: DRAFT. Jeffrey posts it himself; edit freely. Nothing here has been posted.

---

I maintain Old-Time Radio, one of the bigger packs on the registry. It writes, casts, voices, scores and cuts a radio drama in one Run. I built a lot of it with AI coding tools, so this post hit home. A few things from the other side that match what you are saying:

**The registry is already catching this.** Several of my versions have been held for human review under the registry's policy v0.10. You can see the reason yourself by adding `?include_status_reason=true` to `api.comfy.org/nodes/<id>/versions`. The flags I have had were real:

- a feedparser call that could re-open a string as a local file path or URL
- a dialog that rendered text from a workflow file as HTML
- a code path where a dependency could run pip mid-render

All three are fixed now.

**Passing the scanner is the floor, not the bar.** "No eval, no shell=True, torch.load with weights_only" is easy to hit and still says nothing about whether a pack is a good neighbor.

**Your "hijacks local environments" line is fair on mine.** My prestartup script sets HF_HOME for the whole ComfyUI process, and my transformers floor forces 5.x on everyone. Both are coming out. Dependency weight is next: optional stacks become opt-in instead of installing for every user.

What I would add: the AI tool is not the problem by itself. Shipping without review is. I now keep a written security checklist per release, with a script that re-checks every finding, and I wait for review instead of stacking new uploads on top of a flagged one.

If you or anyone else wants to tear into it, the repo is https://github.com/jbrick2070/ComfyUI-OldTimeRadio. I would rather hear it here than from the reviewer.

---

Notes for Jeffrey:
- Every claim above is backed by PROBLEM_STATEMENT.md in this folder. The prestartup and transformers
  changes are PLANNED, not done; the reply says "coming out" on purpose. Do not change it to "removed"
  until they ship.
- The repo link at the end is optional. Some subreddits read a link as self-promotion; cut it if so.
- Deliberately left out: version numbers, the 11-day wait, and the reviewer's email.
