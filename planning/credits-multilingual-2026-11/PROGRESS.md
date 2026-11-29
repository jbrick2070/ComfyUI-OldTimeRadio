# Credits and language faults -- progress

STATUS: DONE
HEARTBEAT: 2026-11-29 04:13 PT (interactive session "final audit")

Operator, 2026-11-29: "I authorize you to make up a fix plan, use CLI AGY, and codex
is needed. Schedule a task so that everything is fixed and you retest until it's all fixed."

## The six faults (seen in the 2.3.70 Hindi / Japanese / Mandarin episodes, 4060 + Mac)

| # | fault | done | live proof |
|---|-------|------|------------|
| 1 | Credits: Hindi vowel signs misplaced (PIL has no raqm) | yes (pushed) | yes (4060 + Mac) |
| 2 | Credits: Japanese/Mandarin transcript lines cut off (wrap on spaces only) | yes (pushed) | yes (4060 + Mac) |
| 3 | Credits: cast column voice description overlaps the transcript | yes (pushed) | yes (4060 + Mac) |
| 4 | zh Tempest 3.1 source: damaged character (U+77E8 + "E") | yes (pushed) | unit tests; fault text did not recur in a render |
| 5 | Mac Hindi: announcer line reads only ", ," | yes (pushed) | unit tests; fault text did not recur in a render |
| 6 | 4060 Hindi: episode titled with the show name | yes (pushed) | unit tests; fault text did not recur in a render |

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
- 03:11 pushed 49d733eeb. 4060 Hindi + Japanese on ab733cf65: credits shaped / wrapped / column correct (live proof for faults 1,2,3). NEW fault 7 seen: Gemma 4 E2B wrote a Hindi cast name in Bengali letters (U+09B9...), in the script itself; open.
- 03:21 4060 Mandarin on ab733cf65 correct. Mac Hindi leg drew My Story and swapped (19 GB); cancelled. Round 2 on 49d733eeb, source_bank=original, running on both.
- 03:43 4060 round 2 on 49d733eeb: Hindi/Japanese/Mandarin title, captions, credits correct. Observed (open, fault 8): Japanese closing announcer line repeats the opening line word for word. Waiting on the Mac.
- 04:13 Mac round 2 on 49d733eeb: Hindi 1006 s, Japanese 996 s, Mandarin 1076 s, all published; credits, title cards and captions correct in sampled frames. Done. Scheduled task disabled.

## Open, found while testing (writer output, not part of the six)
- Hindi cast name written in Bengali letters (4060, Gemma 4 E2B, first round).
- Japanese closing announcer line repeated the opening line (4060, second round).
- A Hindi announcer line starts with the English word "nights" (Mac, second round).
- Not covered live: My Story on the Mac; the changes are not released to the registry.
