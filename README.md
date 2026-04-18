# Datathon 2026 — Sales Forecasting

**Transforming Data into Business Solutions**

Fashion e-commerce dataset (VinTelligence / VinUniversity Data Science & AI Club)

---

## Competition Structure

- **Part 1:** Multiple Choice Questions (10 questions, 20 pts)
- **Part 2:** EDA & Data Visualization (60 pts)
- **Part 3:** Sales Forecasting Model (20 pts)

## Project Structure

```
datathon-2026/
├── notebooks/
│   ├── 01_data_audit.ipynb
│   ├── 02_build_marts.ipynb
│   ├── 03_mcq.ipynb
│   ├── 04_eda.ipynb
│   └── 05_forecasting.ipynb
├── src/
│   ├── config.py
│   ├── preprocess.py
│   ├── features.py
│   ├── train.py
│   └── predict.py
├── outputs/
│   ├── figures/
│   ├── tables/
│   └── submission.csv
├── report/
│   └── main.tex
├── data_dictionary.md
├── constraints_checklist.md
├── freeze_dates.md
└── requirements.txt
```

## Quick Start

### Step 1 — Create the environment

**For Mac M1/M2/M3 (recommended):**
```bash
conda env create -f environment_mac_m1.yml
```

**For other systems:**
```bash
conda env create -f environment.yml
```

### Step 2 — Activate the environment

```bash
conda activate sales_forecast
```

### Step 3 — Install additional packages

```bash
pip install jupyterlab shap lightgbm
```

### Step 4 — Start Jupyter Lab

```bash
jupyter lab
```

Open `http://localhost:8888` in your browser.

### Step 5 — Run notebooks

1. Open any notebook from the `notebooks/` folder in Jupyter Lab.
2. **Kernel → Restart & Run All** to ensure a clean state.
3. The first setup cell prints `Project root: .../Datathon` to confirm paths are resolved correctly.

**Recommended notebook order:**
1. `01_data_audit.ipynb` — audit raw data
2. `02_build_marts.ipynb` — build analytical marts
3. `03_mcq.ipynb` — multiple choice questions
4. `04_eda.ipynb` — exploratory data analysis
5. `05_forecasting.ipynb` — build and submit predictions

### VS Code — Select the Right Kernel

If notebooks fail to run in VS Code, you may need to select the correct interpreter:

1. Open Command Palette: `Cmd + Shift + P`
2. Type: **Python: Select Interpreter**
3. Choose **Enter interpreter path...**
4. Paste: `/opt/miniconda3/envs/sales_forecast/bin/python`

## Key Constraints

- No external data
- No Revenue/COGS from `sales_test.csv` as features
- Reproducible with `SEED = 42`
- `submission.csv` must match `sample_submission.csv` row order exactly

## License

For competition use only.
