# ViVLM-MoE: Vietnamese Vision-Language Model

[![PyTorch](https://img.shields.io/badge/PyTorch-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)
[![Weights & Biases](https://img.shields.io/badge/W%26B-Tracking-gold.svg)](https://wandb.ai/)

A lightweight, modular **Vietnamese Vision-Language Model (VLM)** implemented in PyTorch. This project explores building a VLM pipeline from scratch—including a custom Vision Transformer (ViT), Multimodal Projector, and Sparse Mixture-of-Experts (MoE) adapter—while demonstrating how pretrained vision and language backbones can be integrated to improve training efficiency and convergence on consumer GPUs (≤ 12 GB VRAM).

---

## Architecture

![ViVLM-MoE Architecture](assets/vivlm_moe_architecture.png)

*Architecture diagram generated using Gemini Banana Pro.*

ViVLM-MoE follows a two-stage training design with a frozen language decoder and an optional sparse MoE adapter applied after multimodal sequence fusion:

- **Vision Encoder (From Scratch or Pretrained)**
  - **Custom ViT (`scratch`):** 2D convolutional patch projection (`16×16`, stride 16), learnable positional embeddings, and 6 Pre-Norm Transformer encoder blocks (`d_vision = 512`, 8 heads).
  - **Pretrained Backbone (`pretrained`, recommended):** Supports frozen `google/siglip-base-patch16-224` (`d_vision = 768`, 196 patch tokens) or `openai/clip-vit-base-patch16` for stronger visual representations.
- **Multimodal Projector (From Scratch)**
  - 2-layer MLP with GELU activation that maps visual features (`d_vision`: 512 or 768) into the language model hidden space (`d_llm = 896`).
- **Sequence Fusion**
  - Concatenates projected visual tokens and Vietnamese text token embeddings into a unified sequence:

$$
\mathbf{H}_{\mathrm{fused}} = [\mathbf{H}_{\mathrm{vision}} \parallel \mathbf{H}_{\mathrm{text}}] \in \mathbb{R}^{B \times (196 + N_t) \times 896}
$$

- **Sparse Multimodal MoE Adapter (Stage 2)**
  - Linear router (`896 → 4`) with Top-k (`k = 2`) softmax gating over 4 independent MLP experts and a residual skip connection.
  - Trained with a Switch Transformer auxiliary load-balancing loss (`α = 0.01`) to prevent router collapse.
- **Pretrained Language Decoder**
  - Uses frozen `Qwen/Qwen2.5-0.5B-Instruct` to preserve fluent Vietnamese generation without catastrophic forgetting.

### Parameter & Training Profile

| Component | Source | Stage 1 (Base) | Stage 2 (MoE) |
| :--- | :--- | :--- | :--- |
| Vision Encoder | Custom ViT / Pretrained | Trainable (if scratch) / Frozen | Frozen |
| Multimodal Projector | From scratch | Trainable | Frozen |
| Multimodal MoE Adapter | From scratch | Disabled | Trainable |
| LLM Decoder (`Qwen2.5-0.5B-Instruct`) | Pretrained | Frozen | Frozen |

- **Memory Footprint:** ~4.2–5.0 GB VRAM in FP16 mixed precision (batch size 8, gradient accumulation 2; compatible with ≥ 6 GB VRAM GPUs).
- **Training Utilities:** Validation-loss early stopping, `best`/`last` checkpoint retention, and Weights & Biases logging.

---

## Project Structure

```text
VLM_from_scratch/
├── assets/                 # Architecture diagram
├── configs/default.yaml    # Model, MoE, data, and training configuration
├── docs/                   # Architecture notes and checklists
├── scripts/
│   ├── download_images.py  # Multi-threaded MS COCO image downloader for ViVQA
│   ├── train.py            # Two-stage training script
│   └── evaluate.py         # Evaluation script (BLEU-4, ROUGE-L, METEOR, CIDEr, BERTScore)
├── src/
│   ├── model/              # ViT, pretrained vision wrapper, projector, MoE, and VLM
│   ├── training/           # Trainer and metric evaluator
│   └── utils/              # Configuration, device, and seed utilities
├── main.py                 # Gradio web demo
└── requirements.txt
```

---

## Installation

```powershell
# Activate virtual environment
.\.venv\Scripts\activate

# Install dependencies (using uv or pip)
uv pip install -r requirements.txt
```

---

## Usage

All default settings are defined in [`configs/default.yaml`](configs/default.yaml) and can be overridden via CLI flags (`--vision-encoder`, `--epochs`, `--batch-size`, `--lr`, `--max-samples`, `--checkpoint`).

### 1. Download Dataset Images (Optional)

Downloads MS COCO images referenced by `ThucPD/ViVQA` (if skipped, the dataloader falls back to synthetic placeholder images):

```powershell
python scripts/download_images.py
```

### 2. Stage 1: Base Vision-Language Alignment

Trains the projector (and custom ViT if `vision_encoder_type: "scratch"`), saving `checkpoints/stage1_best.pt` and `checkpoints/stage1_last.pt`:

```powershell
python scripts/train.py
```

### 3. Stage 2: Sparse MoE Adapter Training

Loads the Stage 1 checkpoint, freezes the base model, and trains the `MultimodalMoELayer`, saving `checkpoints/stage2_best.pt` and `checkpoints/stage2_last.pt`:

```powershell
python scripts/train.py --stage 2
```

### 4. Evaluation

Computes BLEU-4, ROUGE-L, METEOR, CIDEr, and BERTScore on the test split (auto-detects the best checkpoint in `checkpoints/`, or pass `--checkpoint`):

```powershell
python scripts/evaluate.py
```

### 5. Interactive Web Demo

Launches the Gradio interface at `http://localhost:7860` for image upload, Vietnamese VQA, and toggling the MoE adapter in real time:

```powershell
python main.py
```

---

## Configuration

Key settings in [`configs/default.yaml`](configs/default.yaml):

```yaml
model:
  vision_encoder_type: "pretrained"   # "pretrained" (SigLIP/CLIP) or "scratch" (Custom ViT)
  pretrained_vision_name: "google/siglip-base-patch16-224"
  freeze_vision_encoder: true
  d_vision: 512                       # Used when vision_encoder_type is "scratch"
  llm_name: "Qwen/Qwen2.5-0.5B-Instruct"

moe:
  enabled: false                      # Automatically enabled in Stage 2
  num_experts: 4
  top_k: 2
  aux_loss_weight: 0.01

training:
  stage: 1
  batch_size: 8
  learning_rate: 1.0e-4
  num_epochs: 5
  fp16: true
```

---

## License

Distributed under the **MIT License**. Built for educational and research purposes.
