# Hint-based Image Colorization with U-Net Variants

> **Note:** This is an undergraduate deep learning project from **2021** (April – July 2021), originally developed in Google Colab. It was uploaded to GitHub later as part of migrating older work, so the code is kept as it was and reflects the libraries and practices of that time.

![Hint-based colorization example](https://user-images.githubusercontent.com/75998991/143178910-e05c7560-5c80-4699-95b0-e25ea6a307c0.png)

## Overview

Most old photographs are black and white and often low in quality. Colorization estimates the original colors of a grayscale image so it can be seen in color.

This project does **hint-based colorization**: given a grayscale image and a small number of color "hint" pixels, the model predicts the full color image. Images are converted from RGB to the **LAB** color space:

- **Input:** the `L` channel (lightness / grayscale) plus a sparse color-hint image
- **Output:** the `AB` channels (color), which are combined with `L` to reconstruct the color image

I compared several CNN models based on U-Net and built a **Nested Attention U-Net**, which combines Nested U-Net (U-Net++) with attention gates. It gave the best results of the models tested.

## Dataset

- Training and validation images were randomly sampled from the **Places365** and **ImageNet** training sets.
- All images were resized from 256×256 to **128×128** for training and testing.
- Color-hint images were made by randomly keeping **1%, 3% or 5%** of the original pixels' colors.

> The dataset itself is not included in this repository.

## Models

| Model | Description |
|---|---|
| Basic U-Net | Encoder–decoder with skip connections ([Ronneberger et al., 2015](https://arxiv.org/abs/1505.04597)) |
| Attention U-Net | U-Net with attention gates on the skip connections ([Oktay et al., 2018](https://arxiv.org/abs/1804.03999)) |
| Nested U-Net (U-Net++) | Dense, nested skip pathways that narrow the semantic gap between encoder and decoder ([Zhou et al., 2018](https://arxiv.org/abs/1807.10165)) |
| **Nested Attention U-Net** | Nested U-Net with attention blocks added to the upsampling path (this project) |

## Hyperparameter Tuning

Hyperparameters were tuned with [Optuna](https://optuna.org/) over 20 trials, each trained for 5 epochs and scored by PSNR.

| Search space | Values |
|---|---|
| Learning rate | 1e-4 – 1e-3 |
| Optimizer | SGD, Adam, RMSprop |
| Loss | MSE, L1 |

**Best configuration:** L1 loss, RMSprop, learning rate ≈ 5.08e-4. The final model was trained for 80 epochs with these settings.

![Optuna results](https://user-images.githubusercontent.com/75998991/143179340-36a6ab61-30e0-4c5c-9085-67136bac9131.png)

## Results

Performance was measured with **PSNR** and **SSIM** on the validation set.

| Model | Best epoch | PSNR (dB) | SSIM |
|---|---|---|---|
| Basic U-Net | 40 | 31.0 | 0.90 |
| Attention U-Net | 74 | 32.7 | 0.92 |
| Nested U-Net | 63 | 34.0 | – |
| **Nested Attention U-Net** | **79** | **34.6** | **0.94** |

The ranking was **Nested Attention U-Net > Nested U-Net > Attention U-Net > Basic U-Net**.

![Results](https://user-images.githubusercontent.com/75998991/143179415-cc7aeb60-2c51-4e10-b973-6e905b24c50b.png)

## Repository Structure

```
.
├── Colorization.ipynb             # Main Colab notebook (data loading, models, training, evaluation)
├── colorization.py                # Python export of the notebook
└── Image colorization report.pdf  # Project report (in Korean)
```

## Running the Code

The code was written for **Google Colab** with a GPU and uses PyTorch, OpenCV and [`IQA_pytorch`](https://github.com/dingkeyan93/IQA-pytorch) for SSIM. It expects the dataset zip files in Google Drive (`/content/drive/MyDrive/`). To run it elsewhere, change the dataset and checkpoint paths and remove the Colab-specific lines (`google.colab`, `!` shell commands).

To pick a model, uncomment the matching line in the training section:

| Model | Class in code |
|---|---|
| Basic U-Net | `Unet` |
| Attention U-Net | `AttU_Net` |
| Nested U-Net | `Nested_Unet` |
| Nested Attention U-Net | `Practice` |

## Future Work

- Train on a larger dataset and tune more hyperparameters
- Try models that extract finer high-level features
