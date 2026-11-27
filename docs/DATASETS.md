# Datasets

The framework trains on *paired* samples `(degraded, clean, mask)`. Clean images and masks come from a
segmentation dataset; degradations (low light, sensor noise, low contrast) are synthesised on the fly
with controlled parameters (`amkies/data/degradations.py`), so the original labels stay valid.
Validation degradations are deterministic (seeded by sample index), training ones are re-drawn every epoch.

| Dataset | Role in the proposal | Access | Loader |
|---|---|---|---|
| **Cityscapes** | Primary joint benchmark (19 train classes, urban scenes) | Registration at https://www.cityscapes-dataset.com/ (free for research) | `dataset: cityscapes` |
| **CamVid** | Freely downloadable urban-scene stand-in (11 classes, 701 images) | `scripts/download_camvid.py` | `dataset: camvid` |
| **Synthetic scenes** | Smoke tests, unit tests, CPU-only ablations | generated procedurally (`amkies/data/synthetic.py`) | `dataset: synthetic` |
| **Generic folder** | Any `images/ + masks/` dataset | your own data | `dataset: folder` |
| LOL-v2, SIDD, BSDS500 | Enhancement pre-training / real-noise / edge evaluation (supplementary, see below) | public, manual download | via `folder` layout |

## Cityscapes (primary)

1. Create an account and download `leftImg8bit_trainvaltest.zip` (11 GB) and `gtFine_trainvaltest.zip` (241 MB).
2. Extract both under `data/cityscapes/` so that you have
   ```
   data/cityscapes/leftImg8bit/{train,val,test}/<city>/*_leftImg8bit.png
   data/cityscapes/gtFine/{train,val,test}/<city>/*_gtFine_labelIds.png
   ```
3. Build a down-scaled cache (recommended, 2048x1024 is far too large for the budget of this project):
   ```
   python scripts/prepare_cityscapes.py --root data/cityscapes --height 256 --width 512
   ```
   The script verifies the layout, prints the train-id class distribution and writes
   `data/cityscapes/cache_256x512/...` in the same layout. `configs/cityscapes.yaml` points at that cache.
4. Train: `python scripts/train.py --config configs/cityscapes.yaml`.

The 34 Cityscapes label ids are mapped to the standard 19 training ids (void -> 255, ignored by every
loss and metric) in `amkies/data/cityscapes.py`. Train / val splits are the official ones; the test
split has no public labels and is never used.

## CamVid (free, small)

```
python scripts/download_camvid.py --root data/camvid      # ~700 MB zip from the SegNet-Tutorial mirror
python scripts/train.py --config configs/camvid.yaml
```
Layout: `train/, trainannot/, val/, valannot/, test/, testannot/` with 11 classes (label 11 = void -> 255).
Images are 480x360. Cite Brostow et al. (2008, 2009) when reporting CamVid results.

## Synthetic scenes (no download)

`dataset: synthetic` generates textured scenes (sky, ground, buildings, objects, poles, road) with exact
masks. It is used for unit tests, the smoke run and CPU-only ablations. Persist a copy with
`python scripts/make_synthetic.py --root data/synthetic` (the loader picks up the on-disk copy automatically).

## Supplementary enhancement datasets

* **LOL / LOL-v2** (paired low/normal light): place pairs as `data/lol/{train,val}/images/*.png` (low-light) and
  provide the normal-light reference under `.../clean/`. Because these sets have no masks, use them with
  `model.use_segmentation: false` and a `folder`-style loader; a dedicated paired loader is a small extension
  of `PairedSegmentationDataset` (`degradation.profile: none`, clean image read from the reference folder).
* **SIDD** (real noisy / clean pairs): same approach; evaluate noise robustness with `degradation.profile: none`.
* **BSDS500**: human boundary annotations can be used with `amkies.metrics.boundary_f1` on predicted boundary maps.

These were listed in the proposal as supplementary experiments; the loaders above cover the primary path
(Cityscapes / CamVid with synthetic degradations), which is what the reported experiments use.

## Degradation profiles

`data.degradation.profile`: `lowlight`, `noise`, `lowcontrast`, `mixed` (each applied with the probabilities in
`mixed_probs`) or `none`. Ranges are configurable, e.g. severe low light:
`-o data.degradation.lowlight.gamma=[2.5,3.5] data.degradation.lowlight.scale=[0.15,0.35]`.
Named presets for demos live in `amkies.data.PRESETS`.
