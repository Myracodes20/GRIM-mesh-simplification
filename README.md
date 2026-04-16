# Hybrid Mesh Simplification using Classical Geometry and Graph Neural Networks

This project implements a **hybrid approach** to 3D mesh simplification that combines the mathematical stability of **Quadric Error Metrics (QEM)** with the semantic awareness of a **category‑conditioned Graph Attention Network (GATv2)**. The GNN predicts vertex importance, which then guides the QEM edge‑collapse cost to preserve perceptually and structurally important regions (e.g., chair armrests, airplane wingtips).

---

## ✨ Features

- **Custom QEM** with collapse‑order recording for pseudo‑label generation.
- **Category‑conditioned GATv2** that learns to predict vertex importance (0–1) for chairs, airplanes, and tables.
- **Hybrid simplification** where the QEM cost is modulated by GNN‑predicted importance:  
  `cost_hybrid = cost_QEM × (1 + β × importance)`
- **Quantitative evaluation** (relative Hausdorff error, runtime) and **qualitative visualisations** (heatmaps, wireframe, shading, error maps).

---

## 📁 Project Structure

hybrid_mesh_simplification/
├── src/
│ ├── custom_qem_fixed.py # Custom QEM with collapse recording
│ ├── batch_generate_importance.py # Generate .imp.npy pseudo‑labels
│ ├── train_importance_gnn.py # Train category‑conditioned GATv2
│ ├── hybrid_simplify.py # Main hybrid simplification script
│ ├── quantitative_analysis_multi.py # Compute metrics & CSV
│ ├── visualize_results.py # Heatmaps & side‑by‑side comparisons
│ ├── wireframe_comparison.py # Wireframe renderings
│ ├── shading_comparison.py # Smooth shading renderings
│ ├── error_heatmap.py # Metro‑style error heatmaps
│ └── ... (other utility scripts)
├── data/ # (ignored on GitHub)
├── best_importance_model.pth # Trained GNN weights
├── full_results.csv # Quantitative results (optional)
├── requirements.txt
├── .gitignore
└── README.md


> **Note:** All dataset files (`.obj`, `.off`, `.npy`, `.png`) are excluded from the repository. Only code and the trained model are uploaded.

---

## 🔧 Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/hybrid-mesh-simplification.git
   cd hybrid-mesh-simplification


2. **Create a virtual environment (Python 3.9–3.11 recommended)**
    ```bash

    python -m venv venv
    source venv/bin/activate   # On Windows: venv\Scripts\activate

3. **Install dependencies**
    ```bash

    pip install -r requirements.txt

> **Note:**If you have a GPU, install PyTorch with CUDA support from pytorch.org.

