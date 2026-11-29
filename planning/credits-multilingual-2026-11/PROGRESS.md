# Credits and language faults -- progress

STATUS: IN PROGRESS
HEARTBEAT: 2026-11-29 03:10 PT (interactive session "final audit")

Operator, 2026-11-29: "I authorize you to make up a fix plan, use CLI AGY, and codex
is needed. Schedule a task so that everything is fixed and you retest until it's all fixed."

## The six faults (seen in the 2.3.70 Hindi / Japanese / Mandarin episodes, 4060 + Mac)

| # | fault | done | live proof |
|---|-------|------|------------|
| 1 | Credits: Hindi vowel signs misplaced (PIL has no raqm) | yes (pushed) | no |
| 2 | Credits: Japanese/Mandarin transcript lines cut off (wrap on spaces only) | yes (pushed) | no |
| 3 | Credits: cast column voice description overlaps the transcript | yes (pushed) | no |
| 4 | zh Tempest 3.1 source: damaged character (U+77E8 + "E") | yes (pushed) | no |
| 5 | Mac Hindi: announcer line reads only ", ," | yes (pushed) | no |
| 6 | 4060 Hindi: episode titled with the show name | yes (pushed) | no |

Done means: fixed at root, test added, pushed, diff QA'd, and seen correct in a
re-rendered frame on the 4060 or Mac. A fault that cannot be fixed is written here
with the reason.

## Log
- 02:15 started; plan and review next.
- 02:14 causes grounded; PLAN.md written; Codex and agy reviewing.
- 02:15 fault 4 fixed and tested (210 translation tests pass); pushed.
- 02:24 Codex and agy design reviews folded; faults 1,2,3,5,6 coded, 18 new tests pass, sample credits frames correct; full suite running.
- 02:41 full suite 19,842: one failure, test_producer_clips retry test (passed 6 of 6 reruns, untouched code, flaky). Pushed; Sonnet and Codex QA next.
- 02:44 pushed ab733cf65; 4060 pulled it, Mac got the changed files; re-renders running; Sonnet and Codex QA running.
- 02:54 Sonnet and Codex QA findings fixed (24 tests pass); full suite running before push.
- 03:10 full suite 19,678 passed, 0 failed; review fixes pushed. First re-render round (ab733cf65) in progress.
