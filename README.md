# 🔬 HRTEM / SAED Bravais Lattice Classifier

AI-based recognition of SAED diffraction patterns for all 14 Bravais lattices,  
using SimCLR self-supervised pre-training and physics-feature fusion.

## Live Demo

Deploy this app on [Streamlit Cloud](https://streamlit.io/cloud) for free — see instructions below.

---

## Architecture

- **Encoder** — ResNet-style, dual-channel (raw SAED + log-FFT magnitude)
- **SSL pre-training** — SimCLR contrastive learning (NT-Xent loss)
- **Physics features** — d-spacing ratios, inter-spot α angles, fold symmetry, crystallographic residuals (128-D vector)
- **Classifier** — Encoder + Physics MLP fused → 14-class head (all Bravais lattices)

---

## Deployment on Streamlit Cloud via GitHub

### Step 1 — Push to GitHub

```bash
git init
git add .
git commit -m "Initial commit: HRTEM SAED Classifier"
git branch -M main
git remote add origin https://github.com/<your-username>/<your-repo>.git
git push -u origin main
```

### Step 2 — Deploy on Streamlit Cloud

1. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
2. Click **New app**.
3. Set:
   - **Repository:** `<your-username>/<your-repo>`
   - **Branch:** `main`
   - **Main file path:** `app.py`
4. Click **Deploy**.

Streamlit Cloud will automatically install dependencies from `requirements.txt` and launch the app.

---

## Repository Structure

```
.
├── app.py                  # Main Streamlit application
├── requirements.txt        # Python dependencies
├── .streamlit/
│   └── config.toml        # Streamlit server/theme configuration
└── README.md
```

---

## Features

| Tab | Description |
|-----|-------------|
| 🧪 Predict | Upload a real SAED/HRTEM image or generate a simulated pattern and classify it |
| ⚙️ Train Model | Run the full training pipeline (data generation → SSL → fine-tuning) |
| 📊 Evaluate | Classification report, confusion matrix, t-SNE embedding visualisation |
| ℹ️ About | Architecture overview and Bravais lattice reference table |

---

## Local Development

```bash
pip install -r requirements.txt
streamlit run app.py
```

---

## Notes

- **Training on Streamlit Cloud (free tier):** CPU only; use small epoch counts (SSL ≤ 20, FT ≤ 30) for a quick demo. For production, train locally or on a GPU machine and upload the checkpoint files (`hrtem_data/models/encoder_ssl.pt` and `hrtem_data/models/best_clf.pt`).
- **Persisting trained models:** Streamlit Cloud does not persist files between deployments. To ship a pre-trained model, commit the `.pt` files to your repo (if small enough) or load them from a remote URL / cloud storage.
- The `hrtem_data/` directory is created at runtime in the working directory and lives for the duration of the app session.

---

## 14 Bravais Lattices Supported

`cP · cI · cF · tP · tI · oP · oI · oF · oC · hP · hR · mP · mC · aP`
