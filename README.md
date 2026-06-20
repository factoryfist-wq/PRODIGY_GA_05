# 🎨 Neural Style Transfer

> Task-05 of [Internship Name] — Apply the artistic style of one image (e.g., a famous painting) to the content of another image using neural style transfer.

## 📌 Overview

This project implements **Neural Style Transfer (NST)** using a pretrained **VGG19** convolutional neural network. It takes:
- a **content image** (the photo whose structure/objects we want to preserve), and
- a **style image** (e.g., a painting whose colors/textures we want to apply)

...and generates a new image that preserves the content's structure while adopting the style image's artistic appearance.

## 🧠 How It Works

1. A pretrained VGG19 network (trained on ImageNet) is used purely as a **feature extractor** — its weights are frozen.
2. **Content** is captured from a deep convolutional layer (`block5_conv2`), which preserves spatial structure.
3. **Style** is captured using **Gram matrices** computed across multiple layers (`block1_conv1` through `block5_conv1`), which capture texture and color correlations while discarding spatial layout.
4. Starting from the content image, we use **gradient descent (Adam optimizer)** to iteratively update the *pixels of the output image* — not the network weights — so that:
   - its content-layer features match the content image, and
   - its style-layer Gram matrices match the style image.
5. A small **total variation loss** is added to reduce visual noise/artifacts.

## 🛠️ Tech Stack
- Python 3
- TensorFlow / Keras
- VGG19 (pretrained on ImageNet)
- NumPy, Matplotlib, PIL
- Google Colab (GPU runtime)

## 🚀 How to Run

1. Open `Neural_Style_Transfer.ipynb` in Google Colab.
2. Set runtime to **GPU**: `Runtime → Change runtime type → T4 GPU`.
3. Run all cells in order — you'll be prompted to upload:
   - a content image
   - a style image
4. The notebook will display progress every epoch and save the final result as `stylized_output.jpg`.

## 📊 Results

| Content Image | Style Image | Output |
|:---:|:---:|:---:|
| ![content](images/content.jpg) | ![style](images/style.jpg) | ![output](images/output.jpg) |

## ⚙️ Key Hyperparameters

| Parameter | Value | Purpose |
|---|---|---|
| `style_weight` | 1e-2 | Controls how much style is applied |
| `content_weight` | 1e4 | Controls how much original content is preserved |
| `total_variation_weight` | 30 | Reduces noise/artifacts |
| `epochs` | 10 | Number of training epochs |
| `steps_per_epoch` | 100 | Optimization steps per epoch |

## 📁 Project Structure
