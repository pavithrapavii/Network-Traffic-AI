# Privacy-Aware Open-World Classification of Encrypted Network Traffic Using Self-Supervised Machine Learning and Generative AI

MCA Final-Year Individual Project — CPU-Only Windows Implementation.

> **Dataset Transparency Note:** Experiments use the **CIC-IDS2017 MachineLearningCSV** dataset, which contains labeled network-flow metadata and is not exclusively encrypted traffic.

## Quick Start (Windows PowerShell)

```powershell
# 1. Create and activate virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Place CIC-IDS2017 CSV files in datasets/CIC-IDS2017/

# 4. Run end-to-end unit test
pytest -v

# 5. Start the Flask Web Application
python app.py
```

Open `http://127.0.0.1:5000` in your browser.
