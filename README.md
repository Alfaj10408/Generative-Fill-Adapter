# 🎨 Generative Fill Adapter  
### Mask-Conditional Image Editing with ControlNet & Conditional Diffusion

> An experimental **generative fill pipeline** for **text-guided, mask-conditional image editing**, built on top of **Stable Diffusion–style models** using **ControlNet conditioning** and **attention-based adapters** for efficient, style-consistent inference.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![Diffusion](https://img.shields.io/badge/Model-Conditional%20Diffusion-orange)
![ControlNet](https://img.shields.io/badge/Conditioning-ControlNet-purple)
![Vision](https://img.shields.io/badge/Domain-Computer%20Vision-informational)
![Status](https://img.shields.io/badge/Status-In%20Progress-yellow)

---

## 🚀 Why This Project Matters

Generative image editing (e.g., **generative fill**) is a core capability in modern multimodal systems, powering tools like inpainting, content-aware fill, and guided image manipulation.

Key challenges include:
- Conditioning generation on **both text and spatial constraints**
- Preserving **global style consistency**
- Performing edits **without retraining large diffusion models**

This project demonstrates a **production-style solution** using:
- **ControlNet-style spatial conditioning** for mask guidance
- **Adapter-based attention injection** for efficient inference
- A **frozen diffusion backbone** to minimize compute and training cost

---

## 🧠 High-Level Architecture

Input Image + Binary Mask + Text Prompt
↓
ControlNet Conditioning Encoder
↓
Frozen Diffusion U-Net
(Attention Adapter Injection)
↓
Mask-Conditional Diffusion Steps
↓
Edited Output Image



---

## ✨ Key Features

- 🖌️ **Mask-conditional generative fill**
- 🧠 **Text-guided semantic editing**
- 🧩 **ControlNet-style spatial conditioning**
- ⚡ **Attention adapters for efficient inference**
- 🧊 **Frozen base model (non-destructive editing)**
- 🧪 **Modular, research-oriented codebase**

---

## 🛠 Tech Stack

| Component | Technology |
|---------|------------|
| Language | Python |
| Framework | PyTorch |
| Diffusion Model | Stable Diffusion (abstracted) |
| Conditioning | ControlNet |
| Optimization | Attention-based adapters |
| Editing Mode | Mask-guided generative fill |
| Focus | Multimodal image editing pipelines |

---

## 📂 Project Structure

Generative-Fill-Adapter/
│
├── data/
│ ├── images/
│ └── masks/
│
├── pipelines/
│ ├── load_models.py
│ ├── conditioning.py
│ └── generative_fill.py
│
├── adapters/
│ └── attention_adapter.py
│
├── utils/
│ └── image_utils.py
│
├── demo_outputs/
│ └── edited_sample.png
│
├── app.py
├── requirements.txt
└── README.md



---

## ▶️ How to Run

### 1️⃣ Install dependencies
```bash
pip install -r requirements.txt
