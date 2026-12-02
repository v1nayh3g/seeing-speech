# How many labelled frames does a new speaker need?

**Few-shot segmentation of the vocal tract in real-time MRI** · *ICASSP 2025* · [arXiv:2502.14418](https://arxiv.org/abs/2502.14418)

<p align="center"><img src="figures/hero.gif" width="560" alt="Animated MRI of a person speaking. Left: expert outlines of the vocal tract. Right: the model's outlines after seeing only 15 labelled frames of this speaker."></p>

## The question

Real-time MRI films the inside of your head while you talk: tongue, lips, palate and throat,
about 23 frames per second. To study speech, researchers first have to outline the
**air-tissue boundaries** (where the airway ends and the tissue begins) in every frame.
Doing that by hand is slow, and models trained on one group of people stumble on a new one,
because every vocal tract is shaped a little differently.

So we asked two practical questions:

1. **Pretraining:** does a model trained on *more speakers* and *more videos* transfer better to someone new?
2. **Adaptation:** how many frames of the new speaker do you need to label before the model is as good as one trained entirely on that speaker?

## The answer (from the paper)

- **About 15 labelled frames are enough.** After fine-tuning on 15 frames, the model matched,
  and slightly beat, a model trained only on the new speakers (+0.33% pixel accuracy, +0.91% Dice).
- **It works across scanners too.** Adapted to a different MRI corpus with a different resolution
  and frame rate, it reached 98.1% of that corpus's own best Dice.
- **With 1-5 frames, luck matters.** Results swing a lot depending on *which* frames you pick.
  That observation led to project 2, [Which frames should you label?](../02-which-frames-to-label).

## What the model does

Each 64×64 MRI frame goes into a small **U-Net** that outputs three masks, one for each
boundary the expert drew:

| Mask | Region |
|---|---|
| C1 | upper contour: lips, palate, velum, back of the throat |
| C2 | tongue and lower contour (moves the most, so it's the hardest) |
| C3 | back wall of the throat down to the larynx |

## Experiment design

| | Speakers | Videos |
|---|---|---|
| Base models (12) | F1 M1 → up to F1–F4 M1–M4 | 2, 4 or 8 per speaker (+1–2 for validation) |
| Adaptation pool | F5, M5 | video 11 (k ∈ {0, 1, 5, 10, 15} random frames, 10 draws each) |
| Validation | F5, M5 | video 12 |
| **Test** | F5, M5 | videos 13–15 (never seen) |
| Upper bound ("matched") | F5, M5 | videos 1–8 (+9–10 validation) |

## Pretrained models

All 14 trained U-Nets (the 12 base models, the matched model, and the best fine-tuned one at Dice 0.970)
are on Hugging Face: **[v1nayh3g/seeing-speech-unet](https://huggingface.co/v1nayh3g/seeing-speech-unet)**,
with a three-line loading example. Fine-tune a base model on a few frames of your own speaker with `finetune.py`.

## Run it

```bash
python pretrain.py       # 12 base models + matched model  → checkpoints/, results/base_models.csv
python finetune.py       # 5 frame budgets × 10 random draws → results/finetune.csv
python make_figures.py   # → figures/
```

Setup and data layout: see the [top-level README](../README.md). Everything runs on a single
laptop GPU; the images are only 64×64.

## Results

**This re-implementation reproduces the paper.** All 12 base models, after fine-tuning on 15 labelled frames,
beat the model trained on the new speakers' own 8 videos. On average they're +0.95 points better in Dice
and +0.37 in pixel accuracy (paper: +0.91 and +0.33). With just **5 frames**, 9 of the 12 already match it.

<p align="center">
<img src="figures/frames_vs_dice.png" width="48%" alt="Line chart: test Dice against number of labelled frames for base models pretrained on 1 to 4 speaker pairs. All lines cross the dashed 'trained on the new speakers' line at about 5 frames.">
<img src="figures/data_budget_heatmap.png" width="48%" alt="Heatmap of test Dice for all 12 base models (rows) and 0 to 15 labelled frames (columns). Dice rises from 0.89-0.93 at 0 frames to 0.96-0.97 at 15 frames.">
</p>

| Pretraining | 0 frames | 1 | 5 | 10 | 15 |
|---|---|---|---|---|---|
| 1 speaker pair, 2 videos (smallest) | 0.889 | 0.939 ± 0.004 | 0.957 ± 0.006 | 0.962 ± 0.002 | 0.964 ± 0.001 |
| 1 speaker pair, 8 videos | 0.905 | 0.940 ± 0.003 | 0.959 ± 0.006 | 0.964 ± 0.001 | 0.966 ± 0.001 |
| 2 speaker pairs, 8 videos | 0.892 | 0.930 ± 0.005 | 0.954 ± 0.006 | 0.961 ± 0.002 | 0.964 ± 0.001 |
| 3 speaker pairs, 8 videos | 0.917 | 0.942 ± 0.002 | 0.961 ± 0.008 | 0.967 ± 0.001 | 0.968 ± 0.001 |
| 4 speaker pairs, 8 videos | 0.921 | 0.948 ± 0.002 | 0.962 ± 0.005 | 0.967 ± 0.001 | **0.969 ± 0.001** |
| *Trained on the new speakers' own videos* | *0.957* | | | | |

*Test Dice (F5 and M5, videos 13–15) averaged over the three masks; mean ± SD over 10 random draws of the labelled frames.
All 12 base models are in the heatmap and [results/](results).*

**What we learn:**

- **Labelled frames of the new speaker matter more than pretraining data.** Going from 1 to 4 speaker pairs adds
  2–4 Dice points before fine-tuning, but after 15 frames every base model ends within 0.5 points of the others.
- **The first frame is worth the most.** One labelled frame adds 3–5 points; frames 10 → 15 add about 0.2.
- **Which frame you get matters most at 5 frames** (SD up to 0.008). Project 2 asks whether you can choose them better.

<p align="center"><img src="figures/per_mask.png" width="60%" alt="Test Dice per mask against labelled frames for the best base model. The back wall (C3) improves fastest to 0.99, the upper contour reaches 0.97, and the tongue (C2) improves least, ending at 0.95."></p>

**The tongue is the hard part.** The back of the throat (C3) jumps to 0.99 after a few frames, but the tongue
contour (C2), which moves the most, only improves from 0.935 to 0.946. Adapting the static anatomy is easy;
the moving articulator stays the bottleneck.

## Differences from the paper

This is a clean re-implementation, so expect numbers close to the paper but not identical:

- **U-Net only.** The paper also trained SegNet and found the same trends.
- **One decoder with three outputs**, instead of three separate decoders.
- **BCE + Dice loss** with light brightness/contrast augmentation.
- **Fixed amount of training per epoch** (≥2,048 samples when pretraining, 20 steps when fine-tuning), so tiny
  training sets such as "1 frame" still get a real number of gradient updates.
- **Cross-corpus results** (USC 75-Speaker, speakers F6/M6) are quoted from the paper, not re-run here.

## Citation

```bibtex
@inproceedings{tholan2025pretraining,
  title     = {Role of the Pretraining and the Adaptation Data Sizes for Low-Resource Real-Time MRI Video Segmentation},
  author    = {Tholan, Masoud Thajudeen and Hegde, Vinayaka and Sharma, Chetan and Ghosh, Prasanta Kumar},
  booktitle = {IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)},
  year      = {2025},
  note      = {arXiv:2502.14418}
}
```
