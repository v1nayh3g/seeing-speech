# Data

The datasets are not in this repository (size and licence). Download them yourself and place
them like this; every script finds them through `rtmri.DATA_DIR`.

```
data/
├── usc_timit/                     # projects 1 and 2
│   ├── PNG_Frames/<speaker>/<video_id>/<n>.png               e.g. F5/342/0.png
│   └── PNG_Masks/<speaker>/<video_id>/mask{1,2,3}/<n>.png
└── usc_75_speaker/
    └── VCV Sequences/             # project 3
        ├── Videos/<VCV>/<VCV>-subNN.mp4                      e.g. ABA/ABA-sub01.mp4
        └── Annotations/<VCV>/<VCV>-subNN.mat                 struct "annotation": contour1-3 + 7 landmarks, 7 frames
```

| Dataset | Used by | Source |
|---|---|---|
| **USC-TIMIT** rtMRI, speakers F1–F5, M1–M5, with air-tissue boundary masks | projects 1, 2 | Videos: [USC SAIL – USC-TIMIT](https://sail.usc.edu/span/usc-timit/). Masks: annotations used in the ICASSP 2025 paper (ask the authors). |
| **USC 75-Speaker** speech MRI, VCV sequences with contour annotations | project 3 | Lim et al., *A multispeaker dataset of raw and reconstructed speech production real-time MRI video and 3D volumetric images*, Scientific Data, 2021. |

**Video order** in USC-TIMIT (positions 1–15 used in the code): 342, 391, 392, 393, 394, 395, 397, 398, 399, 406, 1, 2, 3, 4, 5.
