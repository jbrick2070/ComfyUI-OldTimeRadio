# Draft reply to r/comfyui "The Slop Coding Plague" (u/C__reddit, 2026-12-02)

Post: https://www.reddit.com/r/comfyui/s/U7TAPGLAkJ
Status: DRAFT. Jeffrey posts it himself; edit freely. Nothing here has been posted.

---

I maintain Old-Time Radio, one of the bigger packs on the registry. It writes, casts, voices, scores and cuts a radio drama in one Run, and I built it with AI coding agents. So I am one of the people this post is about, and I want to push back on where the blame lands.

**Vibe coding is not the problem. Comfy is encouraging it.** They host agents on their own platform, and AI-built nodes are where a lot of new packs are coming from. That is a good thing: more people can build. The real problem is that nobody, human or agent, gets told clearly what the rules are.

**The registry's feedback is nebulous.** Several of my versions have been held for human review under the registry's policy v0.10. The most you get back is a short category tag like "path-traversal" or "reflag-pending-review", behind a query parameter most people will never find (`?include_status_reason=true` on `api.comfy.org/nodes/<id>/versions`). There is no rule text, no file, no line, and no idea how long review will take. I found my real problems by auditing my own code, not from the registry:

- a feedparser call that could re-open a string as a local file path or URL
- a dialog that rendered text from a workflow file as HTML
- a code path where a dependency could run pip mid-render

All three are fixed now. Every one of them would have been a five-minute fix if the registry had named it.

**The agents need the rules too.** If agents are writing the nodes, the rules have to be written down where an agent can read and follow them: a public policy document with concrete examples of what passes and what fails, and a checker you can run before you publish. Then the agent catches it before the reviewer ever has to. Right now neither the developer nor the agent can see the target, so everyone ships blind and waits.

**Some of your list is fair on my pack, and I am fixing it.** My prestartup script sets HF_HOME for the whole ComfyUI process, and my transformers floor forces 5.x on everyone. Both are coming out, and optional dependencies become opt-in instead of installing for every user. I only know to fix those because posts like yours spelled out what good-neighbor behavior looks like, which is exactly the kind of clear guidance the registry should be giving.

So: clear rules, readable by people and agents, plus exact feedback when something fails. That fixes this faster than telling people to stop using AI.

If you or anyone else wants to tear into my pack, the repo is https://github.com/jbrick2070/ComfyUI-OldTimeRadio.

---

Notes for Jeffrey:
- Every claim above is backed by PROBLEM_STATEMENT.md in this folder. The prestartup and transformers
  changes are PLANNED, not done; the reply says "coming out" on purpose. Do not change it to "removed"
  until they ship.
- Corrected per Jeffrey: Comfy HOSTS agents, it does not ship them.
- SHORT VERSION (final, 141 chars, Jeffrey's pick): Even Comfy provides coding agents. We need the exact rule, file and line so our code passes the registry, like Roku's clear channel feedback.
- The repo link at the end is optional. Some subreddits read a link as self-promotion; cut it if so.
- Deliberately left out: version numbers, the 11-day wait, the reviewer's email, and the CEO call.
- 2026-12-04 rev 2: reframed per Jeffrey. Do not knock vibe coders; knock the missing feedback and the
  missing agent-readable rules.
- 2026-12-04: Jeffrey is leaning toward NOT posting. He already raised this with Comfy's CEO directly,
  and registry approval is not mission-critical. Kept as reference; the "feedback" and "agents need the
  rules" paragraphs also work as feedback to Comfy-Org directly.
