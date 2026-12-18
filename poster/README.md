# Poster: Two Frames, One Scene?

Material for a 36 x 24 in landscape conference poster (CS 670, UMass Amherst). Edit the text in `panels/`, rebuild, and the draft PDF shows whether everything still fits on one page.

## Files

| path | what |
|---|---|
| `panels/00_header.md` ... `08_footer.md` (plus `02b_setup.md`) | poster text, one file per block, in reading order. Hidden `<!-- sources -->` comments name the results file behind every number |
| `figures/p*.png` / `.pdf` | figures at print size (PNG 300 dpi, PDF vector), made by `scripts/reporting/make_poster_figures.py` |
| `figures/p7_humans.png` | people vs. models on the 75 pairs both people answered (panel 5, above the "Labels cap it" bullet) |
| `poster_draft.pdf` | assembled draft, 36 x 24 in landscape, one page (print proof or a starting point) |
| `poster_preview.png` | the draft at 96 dpi |
| `speaker_notes.md` | Q&A crib sheet: data, features, training, `_fb`, evaluation, results, failures, tough questions |

Rebuild (movienet interpreter, from the project root):

```
PY=$HOME/miniconda3/envs/movienet/bin/python   # the project interpreter, see the main README
$PY -I scripts/reporting/make_poster_figures.py --root . --out poster/figures
$PY -I scripts/reporting/build_poster.py --poster poster
```

`build_poster.py` prints the word count and the height of every block in inches, and fails if the page overflows.

## Layout (landscape, 36 in wide x 24 in tall, decided 2026-12-04)

Margins 0.75 in left and right, three columns of about 10.97 in with a 0.8 in gutter (thin grey rules between columns). Block heights of the current draft (inches, 2026-12-07 rewrite):

```
+------------------------------------------------------------------------------------------+
| HEADER (UMass maroon #881C1C, full width): title, subtitle, authors + affiliation on one line       3.03 |
+-----------------------------+-----------------------------+------------------------------+
| 1 Problem and why it        | 4 Principal results         | 6 Failure cases and          |
|   matters + p1_task    5.17 |   + p3_results, 3 bullets   |   limitations                |
| 2 Method and hypothesis     |                        9.04 |   p5_failure_curves          |
|   + p2_pipeline, 6 bul. 8.31| 5 Background, not people    |   p6_failure_examples        |
| 3 Experimental setup        |   p4_blackout, 2 bullets    |   3 failure bullets          |
|   4 bullets            2.52 |                        7.58 |   p7_humans, 3 limits  17.50 |
+-----------------------------+-----------------------------+------------------------------+
| FOOTER (two columns): Contribution | References + thanks                            2.43 |
+------------------------------------------------------------------------------------------+
```

Rewrite 2026-12-07 (user's wording for problem, method, setup, failure cases, limitations and contribution): the panels are now `01_question`, `02_method`, `02b_setup`, `03_results`, `04_signal`, `05_failures` (failure cases and limitations in one block, `07_limits.md` removed) and `06_contribution` (placed in the footer). Section headings went from 46 to 42 pt to make room (body text stayed at 26 pt after a brief dip to 24 pt). The deck says 318 movies (the draft text said 314; 190 + 64 + 64 = 318). Anything added needs an equal cut: the page is exactly 24.00 in tall, so `build_poster.py` fails on any added line.

## Typography

Sans-serif only (Arial / Helvetica; Liberation Sans in the figures, same metrics).

| element | size |
|---|---|
| title | 100 pt bold (guideline: 72 minimum) |
| subtitle / authors and affiliation (one line) | 36 / 32 pt |
| section headings | 42 pt bold (guideline 42 to 56) |
| body bullets | 26 pt (guideline 24 to 36) |
| figure ticks / axis labels / in-figure text | 24 / 26 / 21 to 28 pt at 100% scale |
| footer (contribution, references) | 22 pt (captions 18 to 24) |

Figures are drawn at the exact size they occupy, so their font sizes are true. Do not shrink a figure below 85% (in-figure text would drop under 18 pt).

## Color and accessibility

| use | color | contrast on its background |
|---|---|---|
| body text | #1A1A1A on white | 17.4 : 1 |
| header text | white on navy #0B2545 | 15.4 : 1 |
| subtitle | #B9D6F2 on navy | 10.2 : 1 |
| text on the light figure boxes (#DCEBF7, #F5DDEB, #EEEEEE, #FCE3D3) | #1A1A1A | 13.6 to 15.0 : 1 |

Scorer kinds use Okabe-Ito colors (colorblind safe) and never color alone: untrained baselines grey with dots, zero-shot VLM pink with `//` hatching, learned MLP solid blue, ensemble orange with `xx` hatching. In the blackout chart, people = solid blue, moved mask = orange with `//`. Line charts add a marker shape and a line style per scorer (square dotted, triangle dashed, circle dash-dot, diamond solid). Every bar carries its value as text.

## Word count

494 words of panel text including references and the header (guideline 300 to 800). The speaker notes are separate.

## Figures

All result figures use the DINOv3 runs (task 14).

| file | size (in) | panel | shows | data (under `results/`) |
|---|---|---|---|---|
| p1_task | 10.9 x 2.1 | 1 | a same-scene pair and an adjacent-scene pair (val movies) | `frames/` |
| p2_pipeline | 10.9 x 3.8 | 2 | encoder, pair feature, MLP; baselines and VLM | `frames/` |
| p3_results | 10.9 x 6.0 | 3 | every scorer on three keyframes per shot: test balanced accuracy with 95% CI, AUC column | `task14/v3/eval/eval_kf3_test.csv` |
| p4_blackout | 10.9 x 5.0 | 4 | example masks; AUC lost after retraining, people vs. moved mask (DINOv3, CLIP full frame, DINOv3+CLIP, Qwen) | `task14/v3/blackout_v3.csv`, `task11/blackout_b_clipfull.csv`, `blackout_q.csv` |
| p5_failure_curves | 10.9 x 3.9 | 5 | recall on same-scene pairs by shot distance and color similarity, one keyframe | `task14/v3/eval/eval_after_test_vs_vlm4b.csv` |
| p6_failure_examples | 10.9 x 4.1 | 5 | three test pairs that VLM 4B, MLP DINOv3, MLP DINOv3+CLIP and MLP Qwen all get wrong | `frames/` |
| p7_humans | 10.9 x 2.6 | 5 | people vs. models (Qwen, DINOv3+CLIP, VLM 4B) on the 75 pairs both people answered, Wilson CIs | `human_check/`, `task14/preds_dinov3_clip_fb_*.csv` |

The CLIP rows are the full-frame runs (task 11); the report's main table shows the center-cropped CLIP (0.700) and says so.

## Before printing

- [ ] Add the UMass logo to the header (right side), and a QR code to the report or repository if one will be public.
- [ ] Confirm the course name and author order; fill in acknowledgment names (instructor, TAs) if wanted.
- [x] Rebuilt 2026-12-04: landscape, DINOv3 numbers, three-keyframe hero chart, one-keyframe results as bullets. Every visible number checked against its table cell.
- [ ] Movie frames on the poster come from MovieNet keyframes; academic poster use, credit MovieNet [2].
- [ ] Print proof: open `poster_draft.pdf` at 100% and check one figure with a ruler (p1 should be 10.9 in wide).

## Live demo idea (optional)

"You vs. the model": a laptop shows a random test pair, the visitor guesses same or different, then the label and the scores of the VLM and the MLP appear. The blind human-check sheet (`results/human_check/sheet_a.html`, 100 pairs) is a ready starting point; it needs a reveal step with the key and model scores.
