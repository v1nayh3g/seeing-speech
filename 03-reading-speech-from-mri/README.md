# Reading speech from MRI

**Can a model tell *aba* from *apa* by watching the inside of your mouth?**

<p align="center"><img src="figures/vocal_tract_alphabet.gif" width="620" alt="Six animated MRI clips of one speaker saying a-b-a, a-p-a, a-d-a, a-t-a, a-g-a and a-k-a, with coloured outlines of the lips, tongue and throat. The b/p pair closes the lips, d/t raises the tongue tip, g/k raises the back of the tongue."></p>

## The question

Every consonant is a movement: **b** and **p** close the lips, **d** and **t** press the tongue tip
to the ridge behind the teeth, **g** and **k** lift the back of the tongue. The animation above shows
it happening inside one person's head.

We give a model 7 MRI frames of someone saying one of **18 vowel-consonant-vowel sounds**
(*aba, ada, aga, apa, ata, aka* and the same with *e* and *u*) and ask it to name the sound,
**for speakers it has never seen**. Three versions of the model see different things:

| Input | What the model sees |
|---|---|
| **MRI video** | raw pixels |
| **Expert contours** | only the outlines of the vocal tract (3 contours + 7 landmarks per frame), no pixels |
| **Video + contours** | both |

## Why it's interesting

- **It tests whether shape is what matters.** If the contours alone beat the raw video, the useful
  information is the vocal tract's *shape*, which is exactly what projects 1 and 2 learn to extract.
- **It has a possible blind spot.** *b/p*, *d/t* and *g/k* differ mainly in **voicing** (whether the vocal
  folds vibrate), while the mouth shape is almost the same. We expected the model to get the *place* right
  and confuse the *voicing*. (It didn't, as the results show.)

## Earlier experiments

An earlier, messier version of this study (same data, different models) found roughly:

| Input | Accuracy |
|---|---|
| MRI video only | 58–70% |
| Contours only | ~75% |
| Video + contours | 90–95% |
| Video + contours **estimated by a model** | ~37% |

The last row is the key: contour quality is the bottleneck. Expert contours help enormously,
and noisy automatic ones hurt. That links straight back to [project 1](../01-few-shot-vocal-tract-segmentation):
better segmentation from fewer labels makes this kind of downstream use possible.

## Run it

```bash
python data.py                    # reads mp4 + .mat once → cache/vcv.npz (1,332 clips, 74 speakers)
python train.py --input video
python train.py --input shape
python train.py --input fusion
python make_figures.py            # → figures/
```

Each `train.py` run does 5-fold cross-validation **grouped by speaker** (no test speaker
appears in training), repeated with 3 seeds. 15% of each training fold's speakers are held out for early stopping.

## Results

**The shape of the vocal tract is almost all you need.** From the expert outlines alone, the model names the
right sound for **86%** of clips from speakers it has never seen (chance: 6%). Adding the raw video on top
barely helps (87%), and the video on its own reaches only 31%.

<p align="center">
<img src="figures/accuracy.png" width="42%" alt="Dot plot of accuracy on unseen speakers: MRI video about 31%, expert contours 86%, video plus contours 87%, with 15 dots per input and a dashed chance line at 1 in 18.">
<img src="figures/confusion_and_factors.png" width="56%" alt="Left: 18 by 18 confusion matrix for video plus contours, bright along the diagonal, with the largest errors between EBE and EPE. Right: bar chart of accuracy on vowel, place and voicing for each input. Video alone gets the vowel (94%) but not place (62%) or voicing (52%, chance); contours get vowel 97%, place 99% and voicing 88%.">
</p>

| Input | Accuracy | Vowel (a/e/u) | Place (lips/tip/back) | Voicing (b-p, d-t, g-k) |
|---|---|---|---|---|
| MRI video | 31% ± 4 | 94% | 62% | 52% |
| Expert contours | 86% ± 2 | 97% | 99% | 88% |
| Video + contours | **87% ± 3** | 97% | 99% | 89% |
| *Chance* | *6%* | *33%* | *33%* | *50%* |

*Accuracy on unseen speakers, mean ± SD over 15 runs (5 speaker-disjoint folds × 3 seeds).*

**What we learn:**

- **Shape carries the information.** The outlines turn a hard vision problem (31%) into an easy one (86%).
  That's the case for projects 1 and 2: good outlines are worth getting, cheaply.
- **Place of articulation is solved** from the outlines (99%): lips vs. tongue tip vs. tongue back is plain to see.
- **Voicing is mostly readable too (88%), which we didn't expect.** The outlines include the throat and
  larynx, and those seem to carry enough of the difference. The remaining errors are almost all voicing
  pairs: *ebe/epe* (the hardest pair, 62–67% correct), *ugu/uku* and *aga/aka*.
- **The video-only model is a weak baseline.** It recognises the vowel but not the consonant, and it scores
  below the earlier experiments' 58–70%. It's a deliberately small model; a stronger video model should close
  some of that gap.

## Details

- **Data:** USC 75-Speaker, VCV sequences. 18 classes × 74 speakers, 7 frames of 84×84 each.
- **Shape features:** each contour resampled to 20 points equally spaced along its length, plus 7 landmarks;
  134 numbers per frame, standardised.
- **Model:** a small per-frame CNN (video) and/or MLP (shape) → bidirectional GRU over the 7 frames → 18 classes.
  80k (contours) to 200k (fusion) parameters; should train in minutes on a laptop GPU.
- **Training:** AdamW, label smoothing 0.1, brightness/contrast jitter, early stopping on held-out speakers.

## Next step

Swap the expert contours for contours **predicted** by the project 1 model, and measure how much
accuracy survives. That number tells you how good segmentation needs to be before it's useful downstream.
