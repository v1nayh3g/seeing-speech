# Which frames should you label?

**Choosing the few MRI frames worth an expert's time** · follow-up to [project 1](../01-few-shot-vocal-tract-segmentation)

<p align="center"><img src="figures/frame_map.png" width="100%" alt="Five scatter plots of every unlabelled MRI frame, arranged so similar frames sit close together. In each panel, one selection strategy's five chosen frames are drawn as large numbered markers."></p>

## The question

Project 1 showed that a model needs only a handful of labelled frames to adapt to a new speaker.
But with 1–5 frames, **which** frames you hand to the expert matters: some random draws worked
far better than others. An expert outlining the vocal tract spends minutes per frame, so it's
worth asking:

> If you can only afford to label **k** frames, is there a smarter way to pick them than at random?

## Five ways to choose

All five see the same unlabelled pool (every frame of the new speakers' videos 1–11) and the
pretrained model from project 1. None of them look at the true masks.

| Strategy | Idea | Risk |
|---|---|---|
| **Random** | the baseline everyone uses | luck of the draw |
| **Evenly spaced** | spread labels through the recordings, as a careful human would | neighbouring frames look alike |
| **Most uncertain** | label what the model is least sure about | picks blurry or odd frames |
| **Most diverse (core-set)** | cover the whole feature space, farthest-point first | at tiny budgets it picks outliers |
| **Most typical ([TypiClust](https://arxiv.org/abs/2202.02794))** | cluster into k groups, label the frame in the densest spot of each | may miss rare tongue shapes |

The code for all five is ~60 lines: [strategies.py](strategies.py).

## Why we expected a gain

An earlier version of this experiment (budgets 5–25, older pipeline) found every strategy
within ~0.5% Dice of random, and uncertainty sampling barely improved as the budget grew.
The literature on *cold-start* active learning predicts this: at very small budgets,
"typical" frames beat "uncertain" or "diverse" ones, and the gaps shrink quickly.
This redesign therefore focuses on the **1–10 frame** range, where the choice should matter most,
and adapts the **weakest** base model (1 speaker pair, 2 videos), which has the most to gain.

## Run it

```bash
# needs project 1's base model checkpoints/F1M1_2.pt
python run.py --base F1M1_2                     # weakest base model: 5 strategies × budgets {1,2,3,5,10} × 10 rounds
python run.py --base F1234M1234_8               # strongest base model: does choosing still matter?
python make_figures.py --base F1M1_2            # → figures/
python make_figures.py --base F1234M1234_8      # → figures/*_F1234M1234_8.png
```

## Results

**No clever strategy reliably beats picking frames at random, and labelling the frames the model is
least sure about is the worst thing you can do.**

<p align="center"><img src="figures/budget_curves.png" width="90%" alt="Left: test Dice against number of labelled frames (0 to 10) for five strategies, all rising from 0.89 to about 0.94-0.95 and overlapping the grey band of random selection. Right: each strategy's Dice minus random, all within about plus or minus 0.01 of zero; 'most uncertain' ends lowest at 10 frames."></p>

Test Dice, mean over 10 rounds (random's ± is the spread between random draws):

**Weakest base model** (1 speaker pair, 2 videos; 0.889 before fine-tuning)

| Strategy | 1 frame | 2 | 3 | 5 | 10 |
|---|---|---|---|---|---|
| Random | 0.927 ± 0.010 | 0.937 ± 0.006 | 0.939 ± 0.005 | 0.944 ± 0.006 | 0.952 ± 0.005 |
| Evenly spaced | **0.934** | 0.937 | **0.945** | **0.946** | **0.952** |
| Most uncertain | 0.932 | 0.933 | 0.936 | 0.940 | 0.941 |
| Most diverse (core-set) | 0.922 | 0.933 | 0.936 | 0.939 | 0.951 |
| Most typical (TypiClust) | 0.920 | **0.939** | 0.938 | 0.938 | 0.945 |

**Strongest base model** (4 speaker pairs, 8 videos; 0.921 before fine-tuning)

| Strategy | 1 frame | 2 | 3 | 5 | 10 |
|---|---|---|---|---|---|
| Random | 0.939 ± 0.007 | 0.946 ± 0.006 | 0.947 ± 0.006 | 0.952 ± 0.006 | 0.960 ± 0.004 |
| Evenly spaced | 0.943 | 0.951 | 0.951 | 0.953 | 0.959 |
| Most uncertain | 0.941 | 0.941 | 0.943 | 0.945 | 0.942 |
| Most diverse (core-set) | **0.945** | **0.952** | **0.955** | **0.955** | **0.963** |
| Most typical (TypiClust) | 0.941 | 0.949 | 0.948 | 0.955 | 0.960 |

*Test Dice on speakers F5/M5, videos 13–15. Every strategy is fine-tuned with the same 10 training seeds.*

**What we learn:**

- **Every strategy lands within about 1 Dice point of random**, which is no bigger than the luck of a single
  random draw (± 0.5–1 point). That matches the earlier version of this experiment at 5–25 frames.
- **"Most uncertain" is the one clear loser.** At 10 frames it is worse than random in all 10 rounds, for both
  base models (1.0–1.8 points lower). The frame map above shows why: its picks bunch together and all come
  from one speaker (M5), so the expert keeps labelling near-copies of the same hard frames.
- **"Evenly spaced" is the simple safe choice:** never meaningfully worse than random, slightly better at 1–3 frames.
- **The fancy methods are inconsistent.** Core-set wins with the strong base model and loses with the weak one;
  TypiClust, built for exactly this regime, doesn't help here.
- **For annotators:** spread your labels evenly through the recordings and don't chase the frames the model
  finds hardest.

<p align="center"><img src="figures/picked_frames.png" width="70%" alt="Grid of MRI thumbnails: one row per strategy showing the five frames it chose. The 'most uncertain' row shows five similar frames from the same speaker."></p>

**Caveat.** Evenly spaced, most uncertain and core-set always pick the same frames, so their result is one
draw of "which frames" (their spread over rounds is only training noise, about 0.0002). A fairer comparison
would rerun them on many random halves of the pool. Figures for the strong base model have the suffix
`_F1234M1234_8` in [figures/](figures).

## Details

- **Features:** global-average-pooled U-Net bottleneck of the pretrained model, L2-normalised.
- **Uncertainty:** mean per-pixel binary entropy over the three masks.
- **Fine-tuning:** same recipe as project 1 (AdamW, lr 1e-4, batch 8, 20 steps per epoch, early stopping on video 12).
- **Rounds:** deterministic strategies (evenly spaced, uncertain, core-set) give the same picks
  every round; their spread comes only from training randomness.
