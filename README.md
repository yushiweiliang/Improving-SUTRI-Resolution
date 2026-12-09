# Improving-SUTRI-Resolution

Code for **resolution enhancement of SUTRI 46.5 nm (Ne VII) full-disk images** using a
cross-band PSF prior (**CBMap**) followed by a physics-constrained deconvolution network (**PACT**).

SUTRI (Solar Upper Transition Region Imager) on board SATech-01 images the upper transition
region in the 46.5 nm passband, but its angular resolution is lower than that of SDO/AIA in the
17.1 nm and 30.4 nm channels. This repository implements a two-stage framework:

1. **CBMap — Cross-Band PSF map estimation.** A network takes co-temporal AIA 17.1 nm and
   30.4 nm images as input and estimates the PSF that maps the high-resolution AIA-like
   observation onto the SUTRI 46.5 nm observation. The PSF kernel is enforced to be
   non-negative and unit-normalised during training.
2. **PACT — Physics-constrained deconvolution.** The estimated PSF is embedded into a residual
   deconvolution network as a convolutional layer; combined with TV regularisation, the network
   restores the 46.5 nm image without hallucinating structures outside the physical model.

A separate `Simulation/` branch validates the whole pipeline on synthetic data, where the
ground truth is known.

```
AIA 171 / 304  ──►  CBMap  ──►  PSF  ──►  PACT  ──►  enhanced 46.5 nm image
                                  ▲                        ▲
                            SUTRI 465 ────────────────────┘
```

## Repository structure

```
final_code/
├── CBMap/                      # Stage 1: PSF estimation from cross-band prior
│   ├── CBMap_train.py          # training script (3-channel FITS dataset, imsize=500)
│   ├── main.py                 # evaluation / visualisation utilities
│   ├── checkpoint.pth          # trained model weights
│   └── model/                  # training snapshots (ResNet + PSF kernel figures)
├── PACT/                       # Stage 2: physics-constrained deconvolution
│   ├── Net.py                  # network definition (ResNetRegressor2) + dataset class
│   ├── PACT_train.py           # training script (L1 + L2 + TV losses)
│   ├── main.py                 # inference on real SUTRI data, 465 nm colour map
│   └── deconv.pth              # trained model weights
├── Simulation/                 # end-to-end validation on synthetic data
│   ├── make_data.py            # build simulated pairs with CBMap + known kernel
│   ├── simulation_CBMap.py     # retrain CBMap on simulated data
│   ├── simulation_PACT.py      # retrain PACT on simulated data
│   ├── plot_de.py              # patch-level comparison figures
│   ├── plot_simulation.py      # radial power spectrum / PSF comparison figures
│   └── model_CBMap/, model_PACT/, save/, psf_fig/, train_patch_figs/
├── Draw_data/                  # intermediate arrays for figure production
├── Draw.py                     # figure generation (multi-panel comparisons)
├── 465-304-171.png             # 46.5 / 30.4 / 17.1 nm channel comparison
├── net1.png, net2.png          # framework and network architecture diagrams
```

## Data

All experiments use 3-channel FITS cubes stored as `data[0]`, `data[1]`, `data[2]`:

| index | content | usage |
|---|---|---|
| `data[0]` | AIA 17.1 nm | input, multiplied by 100 |
| `data[1]` | AIA 30.4 nm | input |
| `data[2]` | SUTRI 46.5 nm | label (CBMap) / target (PACT) |

Each cube is a full-disk image (~48 MB per file).

**Dataset release:** 896 training + 96 validation cubes (47 GB) are hosted as release assets:

> https://github.com/yushiweiliang/Improving-SUTRI-Resolution/releases/tag/dataset-3channel

Asset names are prefixed to preserve the original layout — download and arrange them as:

```
3channel/train_q_*.fits        # 896 training cubes  (train_* assets, prefix stripped)
3channel/valid_q_*.fits        # 96  validation cubes (valid_* assets, prefix stripped)
```

The glob patterns used by the training scripts (`3channel/train_q*2022*.fits`,
`3channel/valid_q_SUTRI_2022*.fits`) then match directly. Patches are randomly cropped to
500 × 500 pixels inside a solar-disk mask.

## Environment

Tested with Python 3.8+ and PyTorch (CUDA recommended — 47 GB of FITS data is read on the fly).

```bash
pip install torch torchvision numpy scipy scikit-image scikit-learn astropy \
            opencv-python matplotlib tqdm h5py
```

> **Note on `jkf.sim2`.** Several scripts import `jkf.sim2 as sim` for FITS reading.
> This is an author-local helper module and is **not** included in the repository.
> If it is unavailable, replace `sim.fitsread(path)` with a plain
> `astropy.io.fits` reader; the returned `(data, header)` pair is all that is used.

## Usage

### 1. Estimate the PSF (CBMap)

```bash
cd final_code/CBMap
python CBMap_train.py
```

Default settings: Adam, lr = 1e-3, 100 epochs, batch size 16, patch size 500, MSE loss on the
central region, PSF kernel clamped to be non-negative and normalised after every step.
PSF snapshots are written to `model/`.

### 2. Train the deconvolution network (PACT)

```bash
cd final_code/PACT
python PACT_train.py
```

Default settings: `ResNetRegressor2`, Adam, lr = 1e-4, StepLR (step 20, γ = 0.8), 50 epochs,
batch size 18, combined L1 + L2 loss with TV regularisation. Weights are saved to
`deconv.pth`; a pretrained model is already provided.

### 3. Apply to real SUTRI data

```bash
cd final_code/PACT
python main.py          # loads deconv.pth, restores the 46.5 nm image, 465 nm colour map
```

### 4. Simulation validation

```bash
cd final_code/Simulation
python make_data.py          # simulate observations from ground truth using the CBMap kernel
python simulation_CBMap.py   # retrain CBMap on the simulated pairs
python simulation_PACT.py    # retrain PACT on the simulated pairs
python plot_de.py            # patch-level before/after comparisons
python plot_simulation.py    # PSF cross-sections and radial power spectra
```

Simulation results (known ground truth) quantify how much of the restored structure is
recovered and how much spatial frequency is beyond the diffraction limit.

### 5. Figures

```bash
cd final_code
python Draw.py          # multi-panel comparison figures from Draw_data/*.npy
```

## Pretrained weights

| File | Stage |
|---|---|
| `CBMap/checkpoint.pth` | CBMap trained on real data |
| `PACT/deconv.pth` | PACT trained on real data |
| `Simulation/checkpoint.pth` | CBMap trained on simulated data |
| `Simulation/model_PACT/Conv_l2_n5.pth` | PACT trained on simulated data |

## Results

| Figure | Content |
|---|---|
| `465-304-171.png` | 46.5 / 30.4 / 17.1 nm channel comparison |
| `net1.png`, `net2.png` | Pipeline and network architecture |
| `Simulation/psf.png`, `psf_fig/psf_7panel.png` | Estimated PSF kernels |
| `Simulation/power.png` | Radial power spectra, original vs. restored |
| `Simulation/train_patch_figs/train_two_by_three.png` | Patch-level simulation comparison |

## Citation

If you use this code, please cite the accompanying paper (A&A, in preparation):

```bibtex
@article{sutri_resolution,
  title   = {Enhancing the resolution of SUTRI 46.5 nm full-disk images with a
             cross-band PSF prior and physics-constrained deconvolution},
  author  = {<authors>},
  journal = {Astronomy \& Astrophysics},
  year    = {2026},
  note    = {in preparation}
}
```

## Contact

Issues and questions: please open an issue in this repository.
