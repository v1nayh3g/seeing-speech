# Seeing Speech

**Three small projects on real-time MRI of people talking:** outline the vocal tract with very few labels,
choose which frames are worth labelling, then read the spoken sound from its shape.

[![Models on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Models-seeing--speech--unet-yellow)](https://huggingface.co/v1nayh3g/seeing-speech-unet)
[![Paper](https://img.shields.io/badge/ICASSP%202025-arXiv%3A2502.14418-b31b1b)](https://arxiv.org/abs/2502.14418)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24747812.svg)](https://doi.org/10.5281/zenodo.24747812)

<p align="center"><img src="01-few-shot-vocal-tract-segmentation/figures/hero.gif" width="520" alt="Animated MRI of a person speaking with the model's outlines of the lips, tongue and throat."></p>

Real-time MRI films the inside of the head while someone speaks: tongue, lips, palate, velum and throat,
about 23 frames per second. It's a direct view of how speech is made. But before you can measure anything,
someone has to outline the airway in every frame, and that's the expensive part.

## The projects

| | Project | Question | Highlight |
|---|---|---|---|
| **1** | [How many labelled frames does a new speaker need?](01-few-shot-vocal-tract-segmentation) | Pretrain on some speakers, fine-tune on a few frames of a new one: how few is enough? | **ICASSP 2025** paper, reproduced: 5 labelled frames match a model trained on the new speaker's own videos; 15 beat it (Dice 0.969 vs 0.957). |
| **2** | [Which frames should you label?](02-which-frames-to-label) | With a budget of 1–10 frames, does choosing them smartly beat picking at random? | No: every strategy is within about 1 Dice point of random, and labelling the frames the model is least sure about is worst. Spread labels evenly. |
| **3** | [Reading speech from MRI](03-reading-speech-from-mri) | Can a model tell *aba* from *apa* from MRI alone, for speakers it has never seen? | Outlines alone name the sound 86% of the time (chance 6%) vs. 31% from raw video. Shape carries nearly everything, even voicing. |

**How they connect:** project 3 shows the vocal tract's outline is what matters → project 1 shows you can get
accurate outlines for a new speaker from a handful of labelled frames → project 2 shows you don't need a clever
method to choose those frames.

## Quick start

```bash
pip install -r requirements.txt
# put the datasets under data/ as described in data/README.md

python run_all.py --smoke     # ~5 min: runs every script once with tiny settings to catch errors
python run_all.py             # the full run, overnight on a laptop GPU; logs to logs/run_all.log
```

Every step is resumable: if it stops, run the same command again and finished work is skipped.
Each project can also be run by hand; see its README.

## Layout

```
rtmri/                        shared code: data loading, U-Net, training loop, plotting style
01-few-shot-vocal-tract-segmentation/
02-which-frames-to-label/     uses project 1's pretrained checkpoints
03-reading-speech-from-mri/
data/                         not tracked; see data/README.md
```

Each project folder has the same shape: a README with the question and the answer, a few short scripts,
`results/` (CSV) and `figures/`.

## Citation

If you use project 1, please cite:

```bibtex
@inproceedings{tholan2025pretraining,
  title     = {Role of the Pretraining and the Adaptation Data Sizes for Low-Resource Real-Time MRI Video Segmentation},
  author    = {Tholan, Masoud Thajudeen and Hegde, Vinayaka and Sharma, Chetan and Ghosh, Prasanta Kumar},
  booktitle = {IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)},
  year      = {2025},
  note      = {arXiv:2502.14418}
}
```

## Licence

Code: [MIT](LICENSE). The MRI data is not included and keeps its own terms; see [data/README.md](data/README.md).
