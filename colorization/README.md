# Small-Scale Image Colorization with a Tiny CNN

This project is an educational notebook that demonstrates a simplified version of image colorization inspired by **Zhang et al. (2016), _Colorful Image Colorization_**.

The goal is to train a small convolutional neural network that learns to reconstruct color images from grayscale inputs.

```text
grayscale image → tiny CNN → colorized RGB image
```

This is not a state-of-the-art colorization system. It is intentionally small and simple, so that the basic idea is easy to understand.

---

## Files

- `small_scale_colorization_cnn.ipynb`  
  Main Jupyter notebook containing the complete experiment.

- `README_small_scale_colorization.md`  
  This README file.

---

## What the Notebook Does

The notebook:

1. Loads the CIFAR-10 dataset.
2. Converts RGB images into grayscale images.
3. Uses grayscale images as input.
4. Uses the original RGB images as training targets.
5. Trains a small encoder-decoder CNN.
6. Plots the training loss.
7. Shows original, grayscale, and colorized images.

The basic training setup is:

```text
Input:  [B, 1, 32, 32]  grayscale image
Output: [B, 3, 32, 32]  predicted RGB image
Target: [B, 3, 32, 32]  original RGB image
Loss:   Mean Squared Error
```

---

## Requirements

You need Python with the following libraries:

```bash
pip install torch torchvision matplotlib numpy notebook
```

If you are using Google Colab, most dependencies are already available.

---

## How to Run

Start Jupyter Notebook:

```bash
jupyter notebook
```

Then open:

```text
small_scale_colorization_cnn.ipynb
```

Run the cells from top to bottom.

The notebook will automatically download CIFAR-10 the first time it runs.

---

## Model Architecture

The model is a small encoder-decoder CNN.

### Encoder

The encoder receives a grayscale image and compresses it into feature maps:

```text
1 channel → 32 channels → 64 channels → 128 channels
```

Spatial size is reduced from:

```text
32×32 → 16×16 → 8×8
```

### Decoder

The decoder upsamples the feature maps back to an RGB image:

```text
128 channels → 64 channels → 32 channels → 3 channels
```

Spatial size is restored from:

```text
8×8 → 16×16 → 32×32
```

---

## Why the Results May Look Dull

This notebook uses **MSE regression** to predict RGB values directly.

That is simple, but colorization is ambiguous. For example, the same grayscale car could plausibly be red, blue, black, white, or yellow.

When using MSE, the model often learns to predict an average of many possible colors. This can produce grayish or desaturated results.

Zhang et al. (2016) improved this by treating colorization as a **classification problem** over color bins instead of direct RGB regression.

---

## Difference from Zhang et al. (2016)

This notebook is simplified.

| Aspect | This Notebook | Zhang et al. 2016 |
|---|---|---|
| Dataset | Small CIFAR-10 subset | Large-scale image dataset |
| Image size | 32×32 | Larger images |
| Output | RGB regression | Color-bin classification |
| Loss | MSE | Cross-entropy-style classification loss |
| Color space | RGB | Lab |
| Model | Tiny CNN | Larger CNN |
| Goal | Education | High-quality colorization |

---

## Possible Improvements

You can improve the notebook by:

1. Training for more epochs.
2. Using the full CIFAR-10 training set.
3. Using a larger CNN.
4. Adding skip connections, similar to U-Net.
5. Using Lab color space instead of RGB.
6. Predicting only the `a` and `b` color channels.
7. Replacing MSE regression with color-bin classification.
8. Adding data augmentation.

A more Zhang-like formulation would be:

```text
Input:  L channel
Output: probability distribution over quantized a/b color bins
Loss:   cross entropy
```

---

## Educational Takeaway

The main idea is that a neural network can learn a mapping from image structure to plausible colors.

However, because colorization has many valid answers, simple regression tends to produce conservative colors. More advanced methods predict a distribution over possible colors, which helps produce more vivid results.
