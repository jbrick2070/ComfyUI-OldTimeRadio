# Fix plan: credits and language faults (2026-11-29)

Evidence: six 2.3.70 one-act episodes (Hindi, Japanese, Mandarin on the RTX 4060 and
the Mac mini, low workflows). Server logs and frames are in the session scratchpad.

## 1. Hindi credits are unshaped
`nodes/otr_credits_roll.py` draws every string with PIL `ImageDraw.text`. PIL reports
raqm, fribidi and harfbuzz all unavailable on the 5080, the Mac and the 4060, so
Devanagari is drawn character by character: vowel sign i lands after its consonant and
conjuncts do not form. Captions and the title card are correct because ffmpeg's libass
(HarfBuzz inside) burns them. Neither uharfbuzz nor freetype-py is installed.

Options:
A. Shape through the libass the pack already requires: collect the credit strings that
   contain complex script, render them once per canvas with ffmpeg `ass=` and the shipped
   face (`nodes/fonts/OTRNotoDevanagariLatin-Regular.ttf`, `:fontsdir=`) to a coverage
   mask, composite in the row colour. No new dependency. Width measurement stays PIL.
B. Add `uharfbuzz` + `freetype-py` (wheels for win/mac/linux). Exact metrics, simple
   drawer, but a new registry dependency that existing installs lack until the next
   release, so it needs a fallback.
C. Make raqm load (needs a fribidi shared library; no pip wheel; shipping a binary in
   the pack is a registry risk). Rejected unless a reviewer finds a clean way.

## 2. Japanese and Mandarin lines are cut off
`otr_credits_roll._wrap` splits on `str.split()` only. Fix: wrap by measured pixel
width with the caption rules that already exist in `_otr_captions` (kinsoku,
`_CJK_NO_LINE_START` / `_CJK_NO_LINE_END`, Latin runs kept whole), and break an
over-wide Latin or Devanagari word on grapheme clusters (`_hero_clusters`). One wrapper
for all credit columns. English output must stay byte-identical for lines that fit.

## 3. Cast column overlaps the transcript
`_draw_col2` draws `c["name"]` and `"%s . %s" % (eng, ref) + "sig"` on one line with no
width limit. Fix: wrap to the column width (`_COL2_W`), bounded to a few lines with a
visible "..." and never overflowing the column height into the writer grid.

## 4. Chinese Tempest 3.1 damaged character
`config/source_banks/shakespeare/translations/zh/tempest_3_1.txt` line 15 reads
"U+77E8 E space" where "稱" belongs. The same damage is in the public zh.wikisource page
the file was copied from (fetched today). Fix our copy to 稱, record the correction in
the manifest row, and check it against the Wikisource scan if reachable. `raw_sha256`
is the hash of the fetched page and stays. Add a test that no vendored translation holds
a CJK character immediately followed by a lone Latin capital and a space then CJK.

## 5. Hindi closing announcer line became ", , " (Mac)
`_otr_ledger_clean._splice_replacements` accepted three empty replacements that removed
every word: `candidate.strip()` is truthy because commas remain. The shipped closing
line was 0.7 s of audio. Fix: a candidate with no word character is refused (informed
retry, then the original row is kept and flagged, which is the existing behaviour);
`_covers_spoken_row` and `_whole_spoken_row` treat punctuation-only remainders as
covering the row, so it goes to whole-row authorization.

## 6. Hindi episode titled with the station name (4060)
`config/episode_languages.json` tells the writer to spell the station name
"सिग्नल लॉस्ट"; the news writer then used it as its TITLE. `_otr_writer_tail` accepts
`ctx.final_title_override` unconditionally. Fix: a title that is only the station name
(any language row, or SIGNAL LOST) is rejected: the override falls through to the
title pass, and a regenerated or outline title equal to the station name falls to the
next source. A user-typed title is respected.

## Tests and proof
Unit test per fault, full suite against a same-HEAD baseline, push, independent diff QA,
then Hindi/Japanese/Mandarin low-workflow episodes on the 4060 and Mac with frames
inspected. No registry publish (needs the operator).
