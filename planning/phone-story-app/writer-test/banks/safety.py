#!/usr/bin/env python3
"""The words behind Storyster's safety rules, banks/shared/safety.json. They are kept scrambled (each letter 13 places on).

  python3 banks/safety.py show > rules.json     prints them in plain letters, to read or change outside the project
  python3 banks/safety.py pack rules.json       scrambles them again and puts them in the app

A term is one or more words. A star at the end of a word stands for any ending. A rule holds text back when every group it needs is found,
with no more than `near` words between the first and the last. "a|b" means either group. #fullname is a first and last name.
Ages under 18 always count as `minor` and `child`. Change `version` every time, so older shows on a phone are checked again.
"""
import codecs, json, pathlib, sys

HOME = pathlib.Path(__file__).parent / "shared" / "safety.json"
turn = lambda rules: rules | {"groups": {name: [codecs.encode(term, "rot13") for term in terms] for name, terms in rules["groups"].items()}}
if sys.argv[1:2] == ["show"]:
    print(json.dumps(turn(json.loads(HOME.read_text())), ensure_ascii=False, indent=1))
elif sys.argv[1:2] == ["pack"] and len(sys.argv) == 3:
    HOME.write_text(json.dumps(turn(json.loads(pathlib.Path(sys.argv[2]).read_text())), ensure_ascii=False, indent=1) + "\n")
else:
    sys.exit(__doc__)
