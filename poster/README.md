# Poster: Two Frames, One Scene?

Material for a 24 x 36 in portrait conference poster (CS 670, UMass Amherst). Edit the text in `panels/`, rebuild, and the draft PDF shows whether everything still fits on one page.

## Files

| path | what |
|---|---|
| `panels/00_header.md` ... `08_footer.md` | poster text, one file per block, in reading order. Hidden `<!-- sources -->` comments name the results file behind every number |
| `figures/p*.png` / `.pdf` | figures at print size (PNG 300 dpi, PDF vector), made by `scripts/make_poster_figures.py` |
| `figures/p7_humans.png` | backup chart (people vs. models on 75 pairs), not on the poster: show it on a laptop or tablet during Q&A |
| `poster_draft.pdf` | assembled draft, 24 x 36 in, one page (print proof or a starting point) |
| `poster_preview.png` | the draft at 96 dpi |
| `speaker_notes.md` | Q&A crib sheet: data, features, training, `_fb`, evaluation, results, failures, tough questions |

Rebuild (movienet interpreter, from the project root):

```
/home/jerry/miniconda3/envs/movienet/bin/python -I scripts/make_poster_figures.py --root . --out poster/figures
/home/jerry/miniconda3/envs/movienet/bin/python -I scripts/build_poster.py --poster poster
```

`build_poster.py` prints the word count and the height of every block in inches, and fails if the page overflows.

## Layout (portrait, 24 in wide x 36 in tall)

Margins 0.75 in left and right, two columns of 10.9 in with a 0.7 in gutter. Measured heights of the current draft (inches):

```
+--------------------------------------------------------------+
| HEADER (navy, full width): title, subtitle, authors     4.4  |
| TAKE-HOME banner (full width)                            1.6  |
+------------------------------+-------------------------------+
| 1 The question  + p1_task    | 2 Method + p2_pipeline        |
|   Setup (4 bullets)     7.3  |   hypothesis, 2 bullets  6.7  |
+------------------------------+-------------------------------+
| 3 RESULTS band: p3_results (13.4 in) | 4 bullets         6.0  |
+------------------------------+-------------------------------+
| 4 Background, not people     | 5 Where it fails              |
|   p4_blackout, 2 bullets 7.8 |   p5_failure_curves           |
| 6 Contribution, 3 bullets 3.5|   p6_failure_examples         |
|                              |   3 bullets             11.9  |
+------------------------------+-------------------------------+
| FOOTER: Limitations | References + thanks             3.0  |
+--------------------------------------------------------------+
```

Spare height is about 0.25 in (left column). Anything added (a QR code, logos) needs an equal cut. A landscape 36 x 24 version also works with three 10.9 in columns (3 x 10.9 + 2 x 0.7 + 2 x 0.75 = 35.6 in) using the same figures, except `p3_results`, which would need a 10.9 in width.

## Typography

Sans-serif only (Arial / Helvetica; Liberation Sans in the figures, same metrics).

| element | size |
|---|---|
| title | 120 pt bold (guideline: 72 minimum, 158 ideal; 158 pt would be 26.5 in wide, wider than the page) |
| subtitle / authors / affiliation | 40 / 40 / 32 pt |
| take-home banner | 32 pt |
| section headings | 46 pt bold (guideline 42 to 56) |
| body bullets | 26 pt (guideline 24 to 36) |
| figure ticks / axis labels / in-figure text | 24 / 26 / 21 to 28 pt at 100% scale |
| footer: limitations / references | 24 / 20 pt (captions 18 to 24) |

Figures are drawn at the exact size they occupy, so their font sizes are true. Do not shrink a figure below 85% (in-figure text would drop under 18 pt).

## Color and accessibility

| use | color | contrast on its background |
|---|---|---|
| body text | #1A1A1A on white | 17.4 : 1 |
| header text | white on navy #0B2545 | 15.4 : 1 |
| subtitle | #B9D6F2 on navy | 10.2 : 1 |
| text on the light figure boxes (#DCEBF7, #F5DDEB, #EEEEEE, #FCE3D3) | #1A1A1A | 13.6 to 15.0 : 1 |

Scorer kinds use Okabe-Ito colors (colorblind safe) and never color alone: untrained baselines grey with dots, zero-shot VLM pink with `//` hatching, learned MLP solid blue, ensemble orange with `xx` hatching. In the blackout chart, people = solid blue, moved mask = orange with `//`. Line charts add a marker shape and a line style per scorer (square dotted, triangle dashed, circle solid, diamond dash-dot). Every bar carries its value as text.

## Word count

507 words of panel text including references and the header (guideline 300 to 800). The speaker notes are separate.

## Figures

| file | size (in) | panel | shows | data |
|---|---|---|---|---|
| p1_task | 10.9 x 2.1 | 1 | a same-scene pair and an adjacent-scene pair (val movies) | `frames/` |
| p2_pipeline | 10.9 x 3.8 | 2 | encoder, pair feature, MLP; baselines and VLM | `frames/` |
| p3_results | 13.4 x 5.2 | 3 | test balanced accuracy with 95% CI, AUC column | `eval_after_test.csv`, `eval_vlm4b_test.csv`, `task11/eval_clipfull_fb_test.csv` |
| p4_blackout | 10.9 x 5.0 | 4 | example masks; AUC lost after retraining, people vs. moved mask | `blackout_b.csv`, `blackout_q.csv`, `task11/blackout_b_clipfull.csv` |
| p5_failure_curves | 10.9 x 3.9 | 5 | recall on same-scene pairs by shot distance and color similarity | `eval_vlm4b_test.csv`, `eval_after_test.csv` |
| p6_failure_examples | 10.9 x 4.1 | 5 | three test pairs that VLM 4B, MLP Qwen and MLP DINO+CLIP all get wrong | `frames/` |
| p7_humans | 10.9 x 4.4 | backup | people vs. models on the 75 pairs both people answered, Wilson CIs | `human_check/` |

The CLIP row is the full-frame run (task 11). The report's main table still shows the center-cropped CLIP (0.700); update the report or say so if asked.

## Before printing

- [ ] Add the UMass logo to the header (right side), and a QR code to the report or repository if one will be public.
- [ ] Confirm the course name and author order; fill in acknowledgment names (instructor, TAs) if wanted.
- [x] D3 added (panel 4, third bullet; the Evidence bullet in panel 6 was cut to one line to make room). Spare height is now about 0.25 in in the left column.
- [ ] Movie frames on the poster come from MovieNet keyframes; academic poster use, credit MovieNet [2].
- [ ] Print proof: open `poster_draft.pdf` at 100% and check one figure with a ruler (p1 should be 10.9 in wide).

## Live demo idea (optional)

"You vs. the model": a laptop shows a random test pair, the visitor guesses same or different, then the label and the scores of the VLM and the MLP appear. The blind human-check sheet (`results/human_check/sheet_a.html`, 100 pairs) is a ready starting point; it needs a reveal step with the key and model scores.
