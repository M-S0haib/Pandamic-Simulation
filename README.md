# 🦠 Pandemic Simulation — ABM + Deep Learning

A Streamlit-powered interactive application that simulates pandemic spread using
**Agent-Based Modeling (SIR model)** and predicts outbreak severity with
**Artificial Neural Networks**.

| Field | Detail |
|---|---|
| Team Member 1 | Muhammad Sohaib — BAI-24S-007 |
| Team Member 2 | Shamoon Ahmed — BAI-24S-014 |
| Course | BSAI 2024 — Semester Project |

---

## 📁 Project Structure

```
pandemic_abm_dl/
├── app.py             # Main Streamlit application (run this)
├── pandemic_abm.py    # ABM simulation engine (Mesa / SIR model)
├── ml_pipeline.py     # ANN training, evaluation, feature importance
├── requirements.txt   # Python dependencies
└── README.md          # This file
```

---

## ⚙️ Requirements

| Requirement | Version |
|---|---|
| Python | 3.10 or 3.11 recommended |
| pip    | latest |

> **Note:** TensorFlow 2.x does not officially support Python 3.12 yet.
> Use Python 3.10 or 3.11 to avoid compatibility issues.

---

## 🚀 Installation & Setup

### 1 — Clone or download the project

```bash
# If using git
git clone <your-repo-url>
cd pandemic_abm_dl

# Or simply place all files in a folder and cd into it
```

### 2 — Create a virtual environment (recommended)

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### 3 — Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

> **CPU-only machines:** Replace `tensorflow` with `tensorflow-cpu` in
> `requirements.txt` to avoid downloading GPU libraries (~900 MB saved).

### 4 — Run the application

```bash
streamlit run app.py
```

The app will open automatically in your browser at `http://localhost:8501`.

---

## 🖥️ Application Pages

### 🏠 Home
Project overview, team information, technology stack, and pipeline description.

---

### 🔬 Simulation
Run a **single SIR simulation** with custom parameters.

| Parameter | Range | Description |
|---|---|---|
| Population Size | 100–2000 | Total number of agents |
| Infection Rate | 0.05–0.95 | Transmission probability per contact |
| Recovery Rate | 0.01–0.50 | Recovery probability per step |
| Mobility Level | Low / Medium / High | Distance agents travel per step |
| Initial Infected | 1–20 | Seed infections at t = 0 |
| Max Steps | 50–500 | Simulation time limit |

**Outputs:**
- SIR infection curve (interactive Plotly chart)
- Final agent grid heatmap
- Key metrics: peak infected, total infected, attack rate, duration, outbreak status

---

### 📊 Dataset Generation
Execute **batch simulations** across a swept parameter space.

- Configurable number of runs (20–500)
- Parameter ranges for all five inputs
- Progress bar tracking
- Preview table and EDA plots (distribution, scatter, correlation heatmap)
- Download dataset as CSV

> Alternatively, upload your own CSV dataset if you already have one.

**Expected CSV columns:**

```
population, infection_rate, recovery_rate, mobility, initial_infected,
peak_infected, total_infected, epidemic_duration, outbreak, attack_rate
```

---

### 🧠 Model Training
Train two ANNs on the generated dataset.

#### Architecture (both models)
```
Input → Dense(128, ReLU) → BatchNorm → Dropout(0.3)
      → Dense(64,  ReLU) → BatchNorm → Dropout(0.2)
      → Dense(32,  ReLU) → BatchNorm → Dropout(0.1)
      → Output
```

| Task | Output Layer | Loss |
|---|---|---|
| Regression (peak infected) | `Dense(1, linear)` | MSE |
| Classification (outbreak) | `Dense(1, sigmoid)` | Binary Cross-Entropy |

**Training options:**
- Epochs (20–300)
- Batch size (8–64)
- Test split percentage

**Outputs:**
- Training curves (loss / accuracy)
- Actual vs Predicted scatter (regression)
- Confusion matrix (classification)
- Metrics: RMSE, R², Accuracy, F1-Score

---

### 📈 Factor Analysis
Identify which parameters most influence pandemic outcomes.

#### Permutation Feature Importance (Fast ~seconds)
Shuffles each feature column and measures the drop in model performance.
Works for both regression and classification models.

#### SHAP Analysis (Optional ~1–2 minutes)
Uses `shap.KernelExplainer` to compute SHapley Additive exPlanations.
Requires the `shap` package (included in `requirements.txt`).

---

## 🧪 Typical Workflow

```
1. Home           → Read the overview
2. Simulation     → Run a quick single simulation to verify setup
3. Dataset Gen    → Generate 100–200 runs (≈ 2–5 minutes)
4. Model Training → Train with default 100 epochs
5. Factor Analysis→ Compute permutation importance (fast)
                    Optionally run SHAP (slow)
```

---

## 🛠️ Troubleshooting

| Problem | Solution |
|---|---|
| `ModuleNotFoundError: mesa` | `pip install "mesa>=2.1.0,<3.0.0"` |
| `ModuleNotFoundError: tensorflow` | `pip install tensorflow` (or `tensorflow-cpu`) |
| `ModuleNotFoundError: shap` | `pip install shap` (optional, only for SHAP page) |
| Mesa 3.x installed | Uninstall and reinstall: `pip install "mesa>=2.1.0,<3.0.0"` |
| TensorFlow + Python 3.12 errors | Use Python 3.10 or 3.11 |
| Streamlit not opening | Check port 8501 is free; try `streamlit run app.py --server.port 8502` |
| Slow dataset generation | Reduce population size range and max steps; start with 50 runs |
| Out-of-memory during training | Reduce batch size or dataset size |

---

## 📦 Key Dependencies

| Library | Purpose |
|---|---|
| `mesa` 2.x | Agent-based simulation framework |
| `tensorflow` / `keras` | Neural network building and training |
| `streamlit` | Interactive web GUI |
| `plotly` | Interactive charts and visualisations |
| `scikit-learn` | Preprocessing, metrics, train/test split |
| `pandas` / `numpy` | Data manipulation |
| `shap` *(optional)* | SHapley Additive exPlanations |

---

## 📊 SIR Model Reference

```
S → I : Susceptible agent contacts an Infected agent
          with probability = infection_rate

I → R : Infected agent recovers each step
          with probability = recovery_rate

Outbreak : peak_infected > 20% of population  (binary label = 1)
```

---

## 📄 License

This project is submitted as an academic assignment for BSAI 2024.
All code is original work by the team members listed above.
