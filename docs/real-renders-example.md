# The video harness, run on real renders

This is the worked example behind the numbers in the README. Everything below was measured on rendered files, not on descriptions of renders.

## Footage

Three clips from NASA's public image and video library (public domain, 1920x1080):

- aurora: `GSFC_20180314_Aurora_m12865_Steve`
- ocean: `GSFC_20161212_Tidal_m12450_Magnetic`
- launch: `KSC-20230507-MH-RLS01-TROPICS_Rocket_Launch-Rocket_Lab-WON_3330130`

Each render is assembled with ffmpeg: seven shots, cuts on a 0.5s grid, burned captions, a tint grade, a logo bottom right, and a generated audio track. No footage from a client, so this shows the pipeline, not a client result.

## What gets measured

`measure.py` reads the finished file and scores ten rules from a written brandguide. It never sees the spec that produced the render:

| rule | how it is measured |
| --- | --- |
| hook in the first second | OCR of the first second, first text seen |
| no hype voice | OCR of the hook against a hype word list |
| pacing | scene-cut detection, average shot length, alignment to a 0.5s grid |
| short captions | OCR, maximum words in one frame |
| captions inside safe margins | OCR text box against the logo box |
| palette | dominant hue and fraction of neon pixels |
| typography | share of uppercase letters in OCR text |
| music without a drop | 30-120Hz energy of the real audio track |
| logo visible | fraction of white pixels in the logo box |
| closes with a CTA | OCR of the last two seconds |

Audit of the measurement against known specs: 4/4, 3/3, 7/8 and 5/5 rules agree. The disagreements are OCR reading a frame badly, not the rule being wrong.

## Labels

- 146 unique renders measured (200 planned, the build was cut short).
- 108 of them labelled 1-5 by an LLM judge that sees two frames plus the measured summary. Distribution: 22 ones, 47 twos, 37 threes, 2 fours. Median split: 39 good, 69 bad.

## Three contrasts, same patch

Gemma 3 270M, ridge on the final-layer hidden state written into the Yes and No rows. What changes between rows is how explicit the criterion is:

| input to the model | base AUC | patched AUC | reading |
| --- | --- | --- | --- |
| explicit measurable criteria (75 rows) | 0.945 +/- 0.035 | 0.946 +/- 0.054 | no gain: when the rule is already a number, the patch adds nothing |
| numeric summary of the render | 0.840 +/- 0.067 | 0.840 +/- 0.080 | no gain, same reason |
| natural-language description of the render | 0.413 +/- 0.076 | 0.896 +/- 0.046 | large gain |

Read the last row carefully. The descriptions are a deterministic paraphrase of the same measurements, and the judge is a text model reading a measured summary plus two frames, not a vision model. So part of the 0.41 to 0.90 is "natural language is harder for the base model than numbers", not vision-learned taste. The mechanism is visible; the interpretation has to stay this narrow.

## The harness loop

24 variants of the same brief, all measured and all judged:

- base judge picks v01: judged aesthetic 1, measured compliance 0.30
- patched judge picks v04: judged aesthetic 3, measured compliance 0.70
- mean judged aesthetic of the top 3: 2.00 to 2.67

The patch optimizes judged taste, not measured compliance. The highest-compliance variant in the pool is v17 (1.00) and the patch did not pick it.

## The final render

`examples/ohp-final-720p.mp4` is v04's spec rendered at 720x1280, 24fps, 12.25s. In-points were re-chosen to skip a burned-in NASA slate, so it measures 5/10 rules against the 7/10 of the 360p variant the judge actually saw. Declared, not hidden.

## Limits

- NASA footage, not a client's.
- The brandguide ("Nube", a finance app for freelancers) is invented, ten measurable rules.
- 146 renders measured, 108 labelled, not 200.
- One judge, one base model. No comparison against other judges.
- The judge sees two frames: it loses motion and audio. Audio is measured separately and enters the summary as text.
- The gain appears on diffuse criteria described in words. On explicit criteria the patch does nothing, and that is in the table above.
