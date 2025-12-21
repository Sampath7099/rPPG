# Camera-only heart rate (rPPG)

Every heartbeat changes the colour of your skin very slightly — about 0.5%, too little to
see, but enough for a camera to pick up. This project estimates heart rate from ordinary
face video, with the ICU in mind: cameras are already in the room, and nothing has to be
attached to the patient.

It is a **measurement study, not a new architecture**. The question was simple:

> Deep rPPG models like PhysNet only look at ~9 frames at a time, but one heartbeat
> spans ~25. Three published fixes exist. Which of them actually matter?

## Result

On UBFC-rPPG (50 people, each tested by a model that never saw them during training):

| | |
|---|---|
| Error | **1.72 bpm** on average (stock PhysNet: 8.91, classic CHROM: 2.22) |
| Reliability | 96% of readings within 5 bpm; 49 of 50 people average under 5 bpm |
| Speed | 159 ms per 5-second reading on a CPU, roughly 33 camera feeds per CPU |
| Weakness | grainy video: under heavy sensor noise, the 2013 CHROM formula wins |

What made the difference:

![Where the error went](figures/01_ablation.png)

- **Temporal normalisation does most of the work.** Removing the slow lighting drift from
  each pixel before the network sees it (about 6 ms of numpy) cut the error from 5.38 to
  2.44, with the network unchanged.
- **Dilation adds a smaller, real gain** (2.44 → 1.73) at no extra parameters.
- **The multi-lag frame-difference bank adds nothing** on top, at 2.8× the training time.

## Full comparison

All rows use the same 5 folds, the same 5.3 s windows and the same 3 skin patches.
Guessing the average heart rate scores 13.62.

| Method | MAE (bpm) | Notes |
|---|---|---|
| **Ours: TN + dilation** | **1.72 ± 0.36** | 15 runs (3 seeds × 5 folds) |
| TN + lag bank | 1.83 | no better, 2.8× slower to train |
| CHROM (2013, no training) | 2.22 | ours is better, p = 0.001 |
| POS (2016, no training) | 2.43 | ours is better, p = 0.025 |
| TN only | 2.44 | 3 seeds |
| Dilation only | 2.71 | |
| PhysNet, 3 patches | 5.38 | |
| PhysNet, 1 patch | 8.91 | the starting point |

Also tried: an 8× smaller model with separable convolutions reaches 2.22 (level with
CHROM), and a spectral loss term did not help the full-size model.

## Can the numbers be trusted?

- **Every person is tested only by a model that never trained on them** (subject-wise
  5-fold cross-validation).
- **Repeated with 3 random seeds.** Which people land in which fold matters 15× more
  than the seed, so the error bars are reported across folds.
- **Shortcut tests.** If the model were reading something other than the pulse, it would
  survive scrambled video. It doesn't: shuffling frames pushes the error from 1.4 to 32,
  a frozen frame to 50. Reversing time, which keeps the heart rate, changes nothing.
- **Per-person view:** median error 1.57; worst person 6.5. Bland-Altman bias is
  −0.02 bpm, with 95% limits of ±8.6 bpm.
  ([per-person chart](figures/09_per_subject.png),
  [Bland-Altman](figures/08_bland_altman.png))

## Where it falls short

![Robustness against CHROM](figures/07_robustness.png)

Darkness and dropped frames cost nothing. **Sensor noise does**: from a noise level of
about 5 grey levels, CHROM beats the model, and at 10 its error is 1.7× CHROM's. Training
with noise augmentation is the obvious fix and has not been tried. For dim ICU rooms,
where cameras are noisy, this matters.

Other honest limits:

- **Not state of the art.** Published UBFC results go below 1 bpm, but under a different
  setup (one reading per whole minute-long video, training on another dataset). The same
  CHROM algorithm scores 4.06 in that setup and 2.22 in ours, so numbers can't be moved
  between the two. Every comparison here is re-run on identical folds instead.
- **No fair TS-CAN accuracy number.** My port of TS-CAN matches the published parameter
  count (533K) but underfit when trained here (3.60 bpm against its published 1.30), so I
  don't claim to beat it. What does hold: it is **7× slower on CPU** with 1.9× the
  parameters.
- **Lab data only:** 50 seated volunteers, no real ICU footage.

## Prior work

Nothing here is a new mechanism. Temporal normalisation comes from Wang et al. (arXiv
2411.15283, 2024), dilation from RemotePulseNet (2021), frame differencing from
DeepPhys and TS-CAN. What this project adds is a **head-to-head of those fixes under
identical conditions**, plus the deployment numbers papers usually skip: CPU latency,
training speed (best model after ~3 epochs, against ~12 for stock PhysNet) and cameras
per CPU ([cost chart](figures/02_pareto.png)).

Along the way, several of my own ideas didn't survive testing, including "TN makes
dilation unnecessary" (true for one seed, false over three) and a phase-weighted loss
that was dropped when its pre-registered check came out at 1.38 against a 1.5 threshold.

## Running it

```bash
pip install -r requirements.txt

for f in src/*.py; do python "$f"; done   # self-checks, no data or GPU needed
python scripts/figures.py                 # redraw all figures from results/
python scripts/validate.py                # per-person stats -> results/accuracy.json
```

`validate.py` also re-times the models on your CPU and overwrites
`results/efficiency.json`; run `git checkout results/efficiency.json` to restore it.

To rebuild everything from video:

1. Request **UBFC-rPPG** from its authors
   ([dataset page](https://sites.google.com/view/ybenezeth/ubfcrppg)). No video or face
   images are included here.
2. Put MediaPipe's [`face_landmarker.task`](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task)
   in the repo root.
3. `python scripts/build_dataset.py <download folder>` builds `data/rPPG_v2/`
   (1,177 five-second windows).
4. Upload that folder as a Kaggle dataset and run the notebooks (T4 GPU). Copy the JSON
   files they write into `results/`.

## Layout

```
src/        preprocessing, models, training, metrics (every file has a self-check)
scripts/    data build, analysis, validation, figures
notebooks/  GPU training runs on Kaggle; each one is self-contained
results/    every measured number as JSON
figures/    charts, generated from results/
```

| Notebook | What it ran |
|---|---|
| `validate_kaggle` | main result: 3 seeds × 5 folds, ablation, shortcut and noise tests |
| `arch_kaggle` | model-size and loss variants; TN-only over 3 seeds |
| `tscan_kaggle` | TS-CAN on the same folds |
| `pilot_kaggle` | 1 vs 3 skin patches; the PhysNet baselines |
| `preprocess_colab` | original preprocessing on Colab |

The notebooks embed copies of the `src/` files they use so they run on Kaggle without the
repo; `python scripts/sync_notebooks.py --write` keeps those copies in sync.

In the code and result files, `clean` means temporal normalisation, `wide` means
dilation, `paid` means the lag bank, `sep` means separable convolutions, and an *arm* is
one model configuration.
