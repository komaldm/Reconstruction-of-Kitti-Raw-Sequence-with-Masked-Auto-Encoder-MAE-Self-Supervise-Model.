<div align="center">

#  Masked Autoencoder on KITTI Raw
## Part I — Domain-Adaptive MAE Pretraining for Driving Scenes

### Self-Supervised Learning • ViT-B Masked Autoencoder • Scene Reconstruction from 25% of the Image

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep_Learning-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Model](https://img.shields.io/badge/Model-ViT--B_MAE-FFB000?style=for-the-badge)
![Dataset](https://img.shields.io/badge/Dataset-KITTI_Raw-1F6FEB?style=for-the-badge)
![Learning](https://img.shields.io/badge/Learning-Self--Supervised-8A2BE2?style=for-the-badge)

**A ViT-B Masked Autoencoder, started from ImageNet weights and further trained on unlabelled
KITTI driving images, that learns to reconstruct a full road scene from a quarter of its patches.**

[Overview](#-project-overview) •
[Method](#%EF%B8%8F-method) •
[Data](#-data) •
[Results](#-results-and-evaluation) •
[Usage](#-usage) •
[Video](#-demonstration-video) •
 [Part II Repository ➜](https://github.com/komaldm/Does-MAE-Pretraining-Help-Transformer-Visual-Odometry)

<br>

<img src="figures/kitti_mae/05_reconstruction_grid.png" width="95%" alt="MAE reconstructions of KITTI frames">

*Left: original KITTI frame · Middle: input with 75% of the patches hidden · Right: MAE reconstruction*

</div>

---

## 📌 Project Overview

Learned visual odometry needs ground-truth camera poses for training, and such labels are expensive
to collect, while unlabelled driving images are cheap and recorded in large amounts by every test
vehicle. This repository presents **Part I** of a two-part study: it uses those unlabelled images
to adapt a **Masked Autoencoder (MAE)** to driving scenes.

A ViT-B MAE is initialised from Meta's public **ImageNet MAE** checkpoint and its training is
continued on **unlabelled KITTI raw images**. With 75% of every image hidden and 25% of the visible image patches, the model has to infer
road layout, lane markings, perspective and building edges from what remains. The result is a
**KITTI-adapted ViT-B encoder**, which is the starting point for Part II.

### 🎯 Project Objectives

- Adapt a public ImageNet MAE to driving images without any labels.
- Train at the KITTI image shape (192 × 640) instead of 224 × 224 squares.
- Keep validation honest with a blocked split that prevents near-duplicate frames from leaking.
- Measure reconstruction quality against the ImageNet MAE and a non-learned baseline.
- Inspect what the encoder learned through reconstructions, error maps and attention maps.
- Provide an encoder that can initialise a transformer for monocular visual odometry.

> **Project Scope:** This repository covers Part I, the self-supervised MAE pretraining. Part II
> uses the adapted encoder to initialise **TSformer-VO** and tests whether MAE pretraining improves
> a transformer-based visual odometry model ([see below](#-part-ii--mae-for-transformer-based-visual-odometry)).

---

## ✨ Key Features

| Feature | Description |
|:---|:---|
|  Masked Image Modelling | 75% of the 16 × 16 patches hidden; the model reconstructs them |
|  Domain Adaptation | ImageNet MAE weights further trained on KITTI driving scenes |
|  Native KITTI Shape | 192 × 640 input, 12 × 40 patch grid, fixed 2-D sine–cosine positions |
|  Leakage-Free Validation | Blocked split with a 32-frame gap; no KITTI odometry sequence used |
|  Efficient ViT-B Training | Encoder sees only 25% of the patches, so it fits one 16 GB GPU |
|  Rich Diagnostics | Error maps, edge comparison, attention maps, error statistics |
|  Video Output | Frame-by-frame reconstruction video on an unseen sequence |

---

## 🏗️ Method

### Pipeline

```mermaid
flowchart LR
    A[" ImageNet MAE ViT-B<br/>Meta, self-supervised"] --> B["Continued MAE training<br/>on KITTI raw images"]
    B --> C[" KITTI-adapted encoder<br/>best validation PSNR"]
    C --> D[" Part II:<br/>TSformer-VO initialisation"]

    style A fill:#dbeafe,stroke:#2563eb,color:#111827
    style B fill:#dcfce7,stroke:#16a34a,color:#111827
    style C fill:#fef9c3,stroke:#ca8a04,color:#111827
    style D fill:#fce7f3,stroke:#db2777,color:#111827
```

### Masked Autoencoder

```mermaid
flowchart LR
    subgraph Enc["Input & encoder"]
        direction LR
        A["KITTI frame<br/>192 × 640"] --> B["Patchify<br/>12 × 40 = 480 patches"] --> C["Random masking<br/>75% hidden"] --> D["ViT-B encoder<br/>120 visible patches<br/>12 blocks, width 768"]
    end

    subgraph Dec["Decoder & loss"]
        direction LR
        E["Add mask tokens<br/>and sine-cosine positions"] --> F["Decoder<br/>8 blocks, width 512"] --> G["Reconstructed image"] --> H["MSE on hidden patches"]
    end

    Enc --> Dec

    style A fill:#dbeafe,stroke:#2563eb,color:#111827
    style B fill:#dbeafe,stroke:#2563eb,color:#111827
    style C fill:#dcfce7,stroke:#16a34a,color:#111827
    style D fill:#fef9c3,stroke:#ca8a04,color:#111827
    style E fill:#fef9c3,stroke:#ca8a04,color:#111827
    style F fill:#fce7f3,stroke:#db2777,color:#111827
    style G fill:#e0e7ff,stroke:#4f46e5,color:#111827
    style H fill:#e0e7ff,stroke:#4f46e5,color:#111827
```


### Training Objective

The loss is the mean squared error over the set of hidden patches **M**:

<p align="center">
  <img src="https://latex.codecogs.com/svg.image?\bg{white}\mathcal{L}_{\mathrm{MAE}}=\frac{1}{|\mathcal{M}|}\sum_{i\in\mathcal{M}}\left\|\hat{x}_i-x_i\right\|_2^2" alt="MAE loss">
</p>

where *x<sub>i</sub>* is a hidden patch (ImageNet-normalised pixels) and *x̂<sub>i</sub>* is its reconstruction.
### 💡 Why MAE?

| Reason | Explanation |
|:---|:---|
|  No labels | Needs only single images, so it trains on unlabelled driving data |
|  Affordable | The encoder processes only 25% of the patches, so ViT-B fits one 16 GB GPU |
|  Keeps geometry | Reconstructing pixels in place rewards features that keep the scene layout |
|  Direct transfer | A plain ViT with the same blocks as the spatial part of TSformer-VO |

---

## 🛠️ Hardware and Software

| Component | Specification |
|:---|:---|
| GPU | 1 × NVIDIA Quadro RTX 5000 (16 GB) |
| Framework | PyTorch, timm |
| Language | Python 3 |
| Libraries | NumPy, Pillow, OpenCV, Matplotlib, pandas |
| Training time | 2 h 28 min (77 epochs) |

---

## 🗂 Data

Five **KITTI raw** drives, left and right colour cameras (`image_02`, `image_03`), **no labels**.

| Drive | Train frames / camera | Validation frames / camera |
|:---|:---:|:---:|
| 2011_09_26_drive_0011 | 182 | 24 |
| 2011_09_26_drive_0051 | 362 | 44 |
| 2011_09_26_drive_0095 | 209 | 27 |
| 2011_09_26_drive_0101 | 810 | 94 |
| 2011_09_29_drive_0071 | 921 | 106 |
| **Total (both cameras)** | **4,968** | **590** |

### Blocked Split

```text
 one KITTI raw drive
 ┌──────────────────────────────────────────┬──────────┬────────────┐
 │            training frames (≈ 90%)       │ 32-frame │ validation │
 │                                          │   gap    │  (last 10%)│
 └──────────────────────────────────────────┴──────────┴────────────┘
                                              dropped
```

- Neighbouring frames are almost identical, so the 32-frame gap stops validation from measuring
  memorisation.
- About **2,779 distinct scenes**, since right-camera images show nearly the same scenes as the
  left-camera ones.
- **No leakage:** none of these drives is a KITTI odometry sequence, so the visual odometry test
  sequences of Part II are never seen during pretraining.

---

## ⚙️ Training Settings

| Setting | Value |
|:---|:---|
| Initialisation | ImageNet MAE ViT-B (`mae_visualize_vit_base`, Meta, public) |
| Encoder | ViT-B: 12 blocks, width 768, 12 heads, 16 × 16 patches |
| Decoder | 8 blocks, width 512 |
| Input / patch grid | 192 × 640 / 12 × 40 |
| Position embedding | Fixed 2-D sine–cosine for the 12 × 40 grid |
| Mask ratio | 75% (random patches) |
| Loss target | ImageNet-normalised pixels, no per-patch normalisation |
| Optimiser | AdamW, weight decay 0.1 |
| Batch size | 32 |
| Learning rate | Peak 1.5 × 10⁻⁵ (encoder × 0.3), 10-epoch warm-up, cosine decay |
| Drop path | 0.1 |
| Epochs | At most 100; stopped after 77; **checkpoint of epoch 38 used** |

---

## 📂 Project Structure

```text
.
├── MAE_code/
│   ├── kitti_mae.py                     # MAE model for 192×640, loads Meta's ImageNet MAE weights
│   └── train_kitti_mae.py               # training, blocked split, PSNR evaluation
│
├── Visualizations/
│   └── enhanced_mae_visualization.py    # all figures in figures/kitti_mae
│
└── figures/
    └── kitti_mae/                       # figures (PNG + PDF)
```

### Main Components

| File | Responsibility |
|:---|:---|
| `kitti_mae.py` | ViT-B MAE for 192 × 640 inputs, sine–cosine positions, weight loading |
| `train_kitti_mae.py` | Blocked train/validation split, training loop, fixed-mask PSNR evaluation |
| `enhanced_mae_visualization.py` | Loss curves, reconstructions, error and attention maps, statistics |

> **Weights:** the checkpoints are larger than GitHub's 100 MB file limit and are attached to the
> [Releases](../../releases) page: `mae_best.pth` (encoder + decoder) and `mae_encoder_best.pth`
> (encoder only, for fine-tuning).

---

## 🚀 Usage

### 1. Install Dependencies

```bash
pip install torch timm numpy pillow opencv-python matplotlib pandas
```

### 2. Download KITTI Raw

Download the five drives above from the
[KITTI raw data page](https://www.cvlibs.net/datasets/kitti/raw_data.php) ("synced+rectified data")
and unpack them as:

```text
dataset/
└── 2011_09_26/
    └── 2011_09_26_drive_0011_sync/
        ├── image_02/data/*.png
        └── image_03/data/*.png
```

### 3. Train

Meta's ImageNet MAE weights are downloaded automatically.

```bash
python MAE_code/train_kitti_mae.py \
    --source dataset "**/image_02/data/*.png" \
    --source dataset "**/image_03/data/*.png" \
    --model base --init mae --img_size 192 640 --mask_ratio 0.75 \
    --batch_size 32 --lr 1.5e-5 --encoder_lr_scale 0.3 --warmup_epochs 10 \
    --weight_decay 0.1 --drop_path 0.1 --epochs 100 \
    --output_dir weights/kitti_mae_base
```

Training writes `mae_best.pth`, `mae_encoder_best.pth`, `metrics.csv`, `config.json` and `split.json`.

### 4. Generate the Figures

```bash
python Visualizations/enhanced_mae_visualization.py \
    --run_dir weights/kitti_mae_base \
    --out figures/kitti_mae
```

---

## 📊 Results and Evaluation

### Reconstruction Quality

Hidden-patch PSNR on the KITTI validation images (fixed masks):

| Model | PSNR ↑ |
|:---|:---:|
| Simple interpolation baseline | 14.21 dB |
| ImageNet MAE (before KITTI training) | 12.15 dB |
| **KITTI-adapted MAE (epoch 38)** | **17.77 dB** |
| KITTI-adapted MAE, whole image (visible patches included) | 19.03 dB |

- After KITTI training the MAE reconstructs the hidden patches **5.6 dB better** than before and
  clearly beats the interpolation baseline, which the ImageNet MAE did not.
- **Road layout, lane markings and building edges** are recovered from 25% of the patches; fine
  detail such as foliage and pedestrians stays blurred.
- The value before training also reflects the change of image size (224 × 224 → 192 × 640), so the
  gain cannot be attributed to the change of domain alone.

### Training Behaviour

<table>
<tr>
<td align="center" width="50%">

**1. Training and Validation Loss**

<img src="figures/kitti_mae/01_loss_curves.png" width="100%" alt="Loss curves">

</td>
<td align="center" width="50%">

**2. Validation PSNR**

<img src="figures/kitti_mae/07_psnr_progress.png" width="100%" alt="PSNR progress">

</td>
</tr>
<tr>
<td align="center">

**3. Learning-Rate Schedule**

<img src="figures/kitti_mae/02_lr_schedule.png" width="100%" alt="Learning-rate schedule">

</td>
<td align="center">

**4. Smoothed Validation Loss**

<img src="figures/kitti_mae/03_val_smoothed.png" width="100%" alt="Smoothed validation loss">

</td>
</tr>
</table>

### Reconstructions

<p align="center">
  <img src="figures/kitti_mae/04_reconstruction_single.png" width="95%" alt="Single reconstruction">
</p>
<p align="center"><em>A KITTI validation frame: original, masked input and reconstruction.</em></p>

<p align="center">
  <img src="figures/kitti_mae/06_error_maps.png" width="95%" alt="Error maps">
</p>
<p align="center"><em>Per-pixel reconstruction error maps.</em></p>

### What the Encoder Learned

<table>
<tr>
<td align="center" width="50%">

**5. Edge Comparison**

<img src="figures/kitti_mae/09_edge_comparison.png" width="100%" alt="Edge comparison">

</td>
<td align="center" width="50%">

**6. Attention Maps**

<img src="figures/kitti_mae/10_attention_maps.png" width="100%" alt="Attention maps">

</td>
</tr>
<tr>
<td align="center">

**7. Attention–Edge Alignment**

<img src="figures/kitti_mae/11_alignment_check.png" width="100%" alt="Alignment check">

</td>
<td align="center">

**8. Error Statistics**

<img src="figures/kitti_mae/12_error_statistics.png" width="100%" alt="Error statistics">

</td>
</tr>
</table>

### Run Summary

<p align="center">
  <img src="figures/kitti_mae/08_summary_table.png" width="70%" alt="Summary of the run">
</p>

---

## 🎬 Demonstration Video

### 🎞️ MAE Reconstruction on an Unseen Sequence

Frame-by-frame reconstruction on KITTI odometry sequence 03, which the MAE never saw during
training: original frame, masked input (75% hidden) and reconstruction.

<div align="center">

<img src="figures/kitti_mae/mae_seq03.gif" width="95%" alt="MAE reconstruction on KITTI sequence 03">

**▶️ [Full-length video (MP4)](mae-seq03.mp4)**

</div>

---
---

## 🧪 Development Workflow

```mermaid
flowchart LR
    A["Data Selection"] --> B["Leakage Check"]
    B --> C["Blocked Split"]
    C --> D["MAE Training"]
    D --> E["PSNR Evaluation"]
    E --> F["Visual Diagnostics"]
    F --> G["Encoder Export"]
    G --> H["Part II:<br/>TSformer-VO"]

    style A fill:#dbeafe,stroke:#2563eb,color:#111827
    style B fill:#dbeafe,stroke:#2563eb,color:#111827
    style C fill:#dcfce7,stroke:#16a34a,color:#111827
    style D fill:#fef9c3,stroke:#ca8a04,color:#111827
    style E fill:#fce7f3,stroke:#db2777,color:#111827
    style F fill:#fce7f3,stroke:#db2777,color:#111827
    style G fill:#e0e7ff,stroke:#4f46e5,color:#111827
    style H fill:#e0e7ff,stroke:#4f46e5,color:#111827
```

---

## 🚗 Part II — MAE for Transformer-Based Visual Odometry

This MAE leads to the main experiment of the study:

> **Does domain-adapted MAE pretraining help transformer-based monocular visual odometry?**

In Part II, the KITTI-adapted encoder initialises **TSformer-VO**, a video transformer with divided
space–time attention that estimates the relative camera motion between consecutive frames. The same
model is also trained **from random weights** with the same data, recipe and evaluation, so the
comparison isolates the effect of the pretrained initialisation.

```mermaid
flowchart LR
    A[" KITTI-adapted<br/>MAE encoder"] --> C["TSformer-VO<br/>MAE initialisation"]
    B[" Random<br/>weights"] --> D["TSformer-VO<br/>from scratch"]
    C --> E[" Same recipe, same data,<br/>same evaluation on KITTI"]
    D --> E

    style A fill:#fef9c3,stroke:#ca8a04,color:#111827
    style B fill:#e5e7eb,stroke:#6b7280,color:#111827
    style C fill:#dcfce7,stroke:#16a34a,color:#111827
    style D fill:#dcfce7,stroke:#16a34a,color:#111827
    style E fill:#e0e7ff,stroke:#4f46e5,color:#111827
```

On six KITTI test sequences, MAE initialisation lowered the translational drift by **12.5%**, the
rotational drift by **21.2%** and the per-frame translation error by **10.4%**, while the per-frame
rotation error rose and the absolute trajectory error stayed about equal.

The Part II code and full analysis are in
**[Does-MAE-Pretraining-Help-Transformer-Visual-Odometry](https://github.com/komaldm/Does-MAE-Pretraining-Help-Transformer-Visual-Odometry)**.

---

## 🔮 Future Improvements

- Pretraining on more and more varied driving data.
- Multi-frame or video pretraining (e.g. VideoMAE, CroCo) for motion-aware features.
- Comparison with other self-supervised encoders such as DINOv2.
- Separating the ImageNet and KITTI contributions with an ImageNet-only baseline.
- Per-patch normalised targets to study their effect on transferred features.

---

## 📚 References

1. **K. He, X. Chen, S. Xie, Y. Li, P. Dollár and R. Girshick** — "Masked Autoencoders Are Scalable
   Vision Learners," CVPR 2022.

   https://github.com/facebookresearch/mae

2. **A. Geiger, P. Lenz, C. Stiller and R. Urtasun** — "Vision meets Robotics: The KITTI Dataset,"
   IJRR 2013.

   https://www.cvlibs.net/datasets/kitti/raw_data.php

3. **A. Dosovitskiy et al.** — "An Image is Worth 16x16 Words: Transformers for Image Recognition at
   Scale," ICLR 2021.

4. **A. O. Françani and M. R. O. A. Maximo** — "Transformer-Based Model for Monocular Visual
   Odometry: A Video Understanding Approach," IEEE Access 2025.

---

## 📄 Acknowledgments

This work was carried out as the group project of the **Machine Learning and Deep Learning** course
of the **VIBOT MSc Programme, Université de Bourgogne**.

**Team:** Komal Dawood · Sadia Saeed · Xinning Li · Terryl Ngueti Ngouadjio

We thank Professor Joaquin Rodriguez **(Université Bourgogne Europe)** for project supervision and and academic guidance. 


The model builds on the public TSformer-VO code and Meta's MAE.

---

<div align="center">

### 🚗 Masked Autoencoder on KITTI Raw — Part I

**Self-Supervised Learning | ViT-B MAE | KITTI Driving Scenes**

*From unlabelled driving images to a road-aware transformer encoder.*

</div>
