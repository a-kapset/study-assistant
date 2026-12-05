# A learner's scan against the same text: result of 2026-12-05

**Decision: the OCR stage of learners' uploads stays as it is.** A clean scan serves search like the text version
of the same document: the same answers are found and the first passages stay. The judged answers changed for one
question in 20, as answers of the same text change on their own, but 20 questions are too few to rule out a drop
of 0.10. No defect of the app was found; nothing in it changes.

This note says what was measured, how sure the numbers are and what stays open. The rule and the formulas are in
[RELATIONS.md](../RELATIONS.md#r7--a-text-pdf-and-its-scan) and
[METRICS.md](../METRICS.md#a-text-pdf-and-its-scan).

## The rule, written before the first run

- **Transformation.** The same document uploaded as a scan (pages that are only pictures, read by OCR) instead of
  a text PDF.
- **Control.** The text version uploaded a second time by another learner. Every number of the scan is compared
  with the control, question by question, so the variation of the app's model and of the judge is not taken for
  an effect of OCR.
- **Three shares, each judged by the change from the control to the scan with its 95 % interval:** the answer
  page among the first 5 passages; at least 4 of the first 5 passages shared with the text version; the same
  results for the answer (answered or declined, and the judge's two checks). **Holds** when the lower end of the
  interval is above -0.10, **violated** when the whole interval is below zero, **not confirmed** otherwise.
- **Next to it, no target:** the character error rate (CER) of OCR per page and over the document.

## Sample

| Document | Pages | Questions | What it shows | Where it runs |
|---|---|---|---|---|
| Invented notes of a learner ([definition](../datasets/lumen_moths/scan_notes_v1.toml)) | 5 | 20, written for the notes | plain text, facts no course has | anywhere; repeated from `cassettes/` at no cost |
| Pages 39-48 of the first course's syllabus ([definition](../datasets/istqb_ctfl/scan_pages_v1.toml)) | 10 | 24 of the course's Q&A set | real layout: headers, footers, bullets, tables | this machine only; answers not judged |

Both scans are drawn by a program at 200 dots per inch: straight, clean, black on white.

## Results

| Document | CER, document (worst page) | Answer found, control → scan | First 5 kept, control → scan | Answer results kept, control → scan |
|---|---|---|---|---|
| notes | 0.0015 (0.0048) | 15 → 15 of 20: **holds** | 20 → 20 of 20: **holds** | 20 → 19 of 20, change -0.05 (-0.25 to 0.00): **not confirmed** |
| syllabus pages | 0.0594 (0.1575) | 5 → 6 of 24, +0.04 (0.00 to +0.21): **holds** | 24 → 23 of 24, -0.04 (-0.21 to 0.00): **not confirmed** | not run |

**What OCR got wrong.** On the notes, 9 characters of 6037: two lost spaces ("hall is" read "hallis"), the word
"I" read as `|`, straight apostrophes read as curly ones. On the syllabus, the rate is mostly layout, not misread
letters: the text layer gives the page footer first, OCR reads it at the bottom where it is printed, and the same
90 characters count as removed and added, about 175 errors on every page. The characters OCR really misread there
are typographic: bullets `•` read as the letter `e`, `≤` as `<`, `…` as `...`, `–` as `—`, accents dropped
(`Forgács` → `Forgacs`), table rules read as `|`, and a few letters (`likelihood` → `likelinood`). Page 9, the worst,
holds a table.

**Why the one answer changed.** The answer page of N06 was read without any error. The scan's answer worded the
rule a little differently ("never feeds" for "never lets anyone feed") and called the notes "the handbook"; the
judge counted it as not supported, while the control's answer also said "the handbook" and passed. That is the
variation of the model and the judge, which the control exists to show; it does not point at OCR.

**Why the syllabus finds so few answers.** The upload repeats pages the course itself holds, so the course's own
passages take most of the first five places in every version; the share is low for the text version too. What the
relation reads is the difference, and the scan found one answer more. One question (QA-63) kept 3 of its first 5
passages with the scan; with one change in 24 questions the interval reaches -0.21, so the first passages are not
confirmed kept.

## What the numbers do not say

- The scans are the best case. A photographed, skewed, stained or compressed page reads worse; how much worse was
  not measured.
- CER counts text in another order as errors, so it overstates misreading on pages with headers, footers or
  columns. The report lists the first differences of every page, word by word, which is how the layout share was
  told apart here; there is no separate number for it.
- 20 and 24 questions are few: a drop of 0.10 in the judged answers, or in the first passages on the syllabus, is
  neither shown nor ruled out.
- One document of each kind, English only, OCR with its default English model.

## Open

- Bullets read as `e` and dropped accents are kept in the stored text of a scanned upload. No search moved because
  of them here; they become a question only if a course or a learner's upload depends on accented names or symbols.
- More questions on the notes would narrow the interval of the judged answers; each new question costs about
  USD 0.003.

## Records

Local run records (not in the repository): `runs/scan/scan_notes_v1/` and `runs/scan/scan_pages_v1/` (the syllabus
record quotes course text). App code of commit `53e75f1` (the image reports `98919b4…-dirty`: it was built from
that code before the commit), answer model `openai/gpt-5.4-mini`, judge
`anthropic/claude-haiku-5-5` with rubric `answer_v2`. Paid: USD 0.059.
