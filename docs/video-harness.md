# The video harness: the case that motivates OHP

OHP only pays off when the taste is hard to write down. Video editing against a brandguide is that case, so it is the example this repo uses.

## The shape

1. A brandguide is written as a list of rules ("hook in the first second", "captions under six words", "no hype voice", "logo bottom right, never covered").
2. The harness renders N candidate edits of the same brief: different shot lengths, caption wording, palette, audio, ending.
3. Each candidate is scored by the model. With the patch, the model scores what the guide's owner would have picked.
4. The harness renders the winner at full quality.

## The brandguide used here

"Nube", a made-up finance app for freelancers, ten measurable rules: hook in the first second, no hype voice, 1.2-2.5s per shot cut on the beat, captions of six words or fewer inside the safe margins, deep blue palette with no neon, one typeface in sentence case, acoustic music with no drop, logo bottom right and never covered, close with the logo and one CTA.

## What the labels are

Edits that follow the guide versus edits that break it. The patch learns the guide once, then scores cuts it has never seen. The measurement for each render is in `docs/real-renders-example.md`.

## What the run showed

24 variants, judged and measured:

| | pick | judged aesthetic | measured compliance |
| --- | --- | --- | --- |
| base judge | v01 | 1 | 0.30 |
| patched judge | v04 | 3 | 0.70 |

Mean judged aesthetic of the top 3 goes from 2.00 to 2.67. The honest caveat: the patch follows judged taste, not the checklist, so it does not necessarily pick the most compliant variant (v17, 1.00, was not picked).

## Where OHP does not help

If every rule in the guide can be measured from the file, skip the model: score the renders with the measurement. On that input the patch moved AUC from 0.945 to 0.946, which is nothing. OHP is for the part of taste that nobody can write down as a number.
