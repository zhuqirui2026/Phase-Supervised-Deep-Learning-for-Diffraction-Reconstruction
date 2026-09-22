# Phase-Supervised Deep Learning for Diffraction Reconstruction

A physics-enhanced deep learning framework for **single-shot Fourier phase retrieval**.
The framework combines an attention-equipped U-Net reconstruction branch with an
auxiliary phase-guidance branch, trained with a **three-stage progressive strategy**,
and is applied to both simulated and experimentally acquired diffraction patterns.

## Overview

Recovering an object from a single diffraction (Fourier intensity) measurement is a
classic ill-posed phase retrieval problem. Instead of purely iterative algorithms,
this project learns the inverse mapping with a neural network that is **supervised by
physics**: the forward Fourier propagation model is embedded into the training loop,
and an auxiliary branch explicitly predicts the phase distribution to guide the
reconstruction.

## Repository Structure

```
├── model/                              # Network definitions (attention U-Net, FFT layers)
│   ├── unet.py                         # U-Net with optional phase-guidance branch (phase_guided switch)
│   └── model.py                        # Forward/inverse Fourier propagation (myFFT, realFFT, realiFFT)
├── models/
│   └── best_image_loss_model.pth       # Pre-trained weights (best image-domain loss)
├── realdata/                           # Experimentally acquired diffraction data
├── generate_datasets.py                # Dataset generation (simulated diffraction patterns from MNIST etc.)
├── loss.py                             # Loss functions: PSNR, SSIM, normalized phase loss
├── pretrain.py                         # Stage 1–2: pre-training of the reconstruction network
├── Simulation Physics Enhancement.py   # Stage 3: physics-enhanced training/eval on simulated data
├── Experimental Physics Enhancement.py # Physics-enhanced reconstruction on experimental data (realdata/)
├── rand_emnist_ft.ipynb                # Fine-tuning on EMNIST characters
└── savenoiseimage.ipynb                # Utility: generate/save noisy test images
