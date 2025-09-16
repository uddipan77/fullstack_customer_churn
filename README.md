# Customer Churn Prediction — FastAPI + React

A full‑stack machine learning app for predicting customer churn.  
**Backend**: FastAPI serving multiple trained models and preprocessing pipeline.  
**Frontend**: React (Create React App) with UIs for single and batch prediction.

![Demo Image](images/churn1.png)
![Demo Image](images/churn2.png)

---

## ✨ Features

- **Trained models** (KNN, SVM, Random Forest, Logistic Regression, Decision Tree, AdaBoost)
- **Serialized artifacts** for production:
  - `models/scaler.pkl`
  - `models/label_encoders.pkl`
  - `models/feature_columns.pkl`
  - `models/numerical_columns.pkl`
  - `models/model_metrics.pkl`
  - Model files: `knn_model.pkl`, `svm_model.pkl`, `random_forest_model.pkl`, `logistic_regression_model.pkl`, `decision_tree_model.pkl`, `adaboost_model.pkl`
- **FastAPI** endpoints:
  - `GET /` (info)
  - `GET /health` (health check)
  - `GET /models` (available models + accuracy)
  - `POST /predict` (single record)
  - `POST /predict-batch` (Excel upload → returns .xlsx with predictions)
- **CORS** enabled for React dev server (`http://localhost:3000`)
- **React components**:
  - `SinglePrediction.js` — form for one customer
  - `BatchPrediction.js` — drag‑and‑drop Excel for many customers

---

## 🗂️ Project Structure

```
churn/
├─ main.py
├─ models/
│  ├─ scaler.pkl
│  ├─ label_encoders.pkl
│  ├─ feature_columns.pkl
│  ├─ numerical_columns.pkl
│  ├─ model_metrics.pkl
│  ├─ knn_model.pkl
│  ├─ svm_model.pkl
│  ├─ random_forest_model.pkl
│  ├─ logistic_regression_model.pkl
│  ├─ decision_tree_model.pkl
│  └─ adaboost_model.pkl
├─ churn-prediction-frontend/
│  ├─ package.json
│  ├─ src/
│  │  ├─ components/
│  │  │  ├─ SinglePrediction.js
│  │  │  └─ BatchPrediction.js
│  │  ├─ App.js
│  │  └─ index.js
└─ README.md
```

> Note: A Gradient Boosting model was intentionally skipped due to version compatibility;
> it’s safe to ignore if not present.

---

## ✅ Prerequisites

- **Python 3.11** (or compatible 3.10/3.12 if your artifacts match)
- **Node.js** (LTS 18/20) + **npm**
- Trained model artifacts in the `models/` folder (listed above)

---

## 🚀 Quick Start (Development)

### 1) Backend — FastAPI

From the project root (the folder that contains `main.py` and `models/`):

<details>
<summary><b>Windows (PowerShell)</b></summary>

```powershell
cd "to_your_dir"

py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install fastapi "uvicorn[standard]" pandas numpy scikit-learn joblib openpyxl xlsxwriter

# Run the API (hot reload)
uvicorn main:app --reload --host 127.0.0.1 --port 8000
```
</details>

<details>
<summary><b>macOS / Linux</b></summary>

```bash
cd /path/to/churn

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install fastapi "uvicorn[standard]" pandas numpy scikit-learn joblib openpyxl xlsxwriter

# Run the API (hot reload)
uvicorn main:app --reload --host 127.0.0.1 --port 8000
```
</details>

Verify:
- Health: http://127.0.0.1:8000/health  
- Docs (Swagger): http://127.0.0.1:8000/docs


### 2) Frontend — React

In a **second** terminal:

```bash
cd "C:\job\abhishek pal course\churn\churn-prediction-frontend"
npm ci   # or: npm install
```

**Option A — Environment variable (recommended):** create `.env` in `churn-prediction-frontend/`:

```
REACT_APP_API_BASE_URL=http://127.0.0.1:8000
```

In code, call your API like:
```js
await fetch(`${process.env.REACT_APP_API_BASE_URL}/predict`, { ... })
```

**Option B — CRA proxy:** add this to `package.json`:
```json
"proxy": "http://127.0.0.1:8000"
```
Then use relative paths:
```js
await fetch('/predict', { ... })
```

Run the dev server:
```bash
npm start
```
- Frontend: http://localhost:3000

---

## 📡 API Usage

### `GET /`
Basic info and model list.

**Response:**
```json
{
  "message": "Customer Churn Prediction API",
  "models": ["KNN","SVM","Random Forest","Logistic Regression","Decision Tree","AdaBoost"],
  "status": "Running",
  "total_models": 6
}
```

### `GET /models`
Returns available models and their accuracies.

**Response:**
```json
{
  "models": [
    {"name":"Random Forest","accuracy":"0.9032"},
    {"name":"Logistic Regression","accuracy":"0.8675"}
  ]
}
```

### `POST /predict`
Predict churn for one customer.

**Request body:**
```json
{
  "model_name": "Random Forest",
  "customer_data": {
    "MonthlyCharges": 70.35,
    "PaperlessBilling": "Yes",
    "SeniorCitizen": 0,
    "PaymentMethod": "Electronic check",
    "MultipleLines": "No",
    "PhoneService": "Yes",
    "gender": "Female",
    "StreamingTV": "No",
    "StreamingMovies": "Yes",
    "InternetService": "Fiber optic",
    "Partner": "No",
    "Dependents": "No",
    "DeviceProtection": "No",
    "OnlineBackup": "Yes",
    "TotalCharges": 1390.55,
    "TechSupport": "No",
    "OnlineSecurity": "No",
    "tenure": 24,
    "Contract": "Month-to-month"
  }
}
```

**Response:**
```json
{
  "prediction": 1,
  "prediction_text": "Will Churn",
  "probability": {
    "no_churn": 0.21,
    "churn": 0.79
  },
  "model_used": "Random Forest",
  "model_accuracy": "0.9032"
}
```

**cURL example:**
```bash
curl -X POST "http://127.0.0.1:8000/predict" ^
  -H "Content-Type: application/json" ^
  -d "{\"model_name\":\"Random Forest\",\"customer_data\":{...}}"
```

### `POST /predict-batch`
Upload an Excel file with many customers. Returns an `.xlsx` with predictions and a summary sheet.

**Form fields:**
- `file` — Excel file (`.xlsx`)
- `model_name` — e.g. `Random Forest`

**Required columns in Excel:**
```
MonthlyCharges, PaperlessBilling, SeniorCitizen, PaymentMethod, MultipleLines,
PhoneService, gender, StreamingTV, StreamingMovies, InternetService, Partner,
Dependents, DeviceProtection, OnlineBackup, TotalCharges, TechSupport,
OnlineSecurity, tenure, Contract
```

**cURL example (Windows PowerShell):**
```powershell
curl -X POST "http://127.0.0.1:8000/predict-batch?model_name=Random%20Forest" `
  -H "Content-Type: multipart/form-data" `
  -F "file=@C:\path\to\customers.xlsx" `
  --output churn_predictions.xlsx
```

**cURL example (bash):**
```bash
curl -X POST "http://127.0.0.1:8000/predict-batch?model_name=Random%20Forest" \
  -F "file=@/path/to/customers.xlsx" \
  --output churn_predictions.xlsx
```

---

## 🧠 Model & Preprocessing Artifacts

Artifacts are saved from training (e.g., a Jupyter notebook) to ensure **identical preprocessing** in production:

- `scaler.pkl` — `StandardScaler` fitted on training numeric columns
- `label_encoders.pkl` — per‑column `LabelEncoder` for categoricals (unseen values default to `0`)
- `feature_columns.pkl` — exact column order used in training
- `numerical_columns.pkl` — list of numeric columns to scale
- Model `.pkl` files — trained estimators (`scikit-learn`)
- `model_metrics.pkl` — mapping `{model_name: accuracy}`; if missing, defaults will be used

Place all of these inside `models/` next to `main.py`.

---

## 🔐 CORS

`main.py` enables CORS for the React dev server:
```python
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
```
If you serve the frontend from a different origin/port in production, update `allow_origins` accordingly.

---

## 🛠️ Troubleshooting

- **404 /predict or /predict-batch**  
  Check the exact route, method (POST), and that `uvicorn` is running from the folder containing `main.py` and `models/`.

- **CORS errors in the browser**  
  Verify `allow_origins` matches the frontend origin (e.g., `http://localhost:3000`).

- **Model file not found**  
  Ensure all `.pkl` files are in `models/`. Use robust paths in `main.py` if needed:
  ```python
  from pathlib import Path
  BASE_DIR = Path(__file__).resolve().parent
  joblib.load(BASE_DIR / "models" / "random_forest_model.pkl")
  ```

- **Version mismatch (e.g., Gradient Boosting)**  
  Retrain or re‑save models with the same scikit‑learn version as production. The app already skips Gradient Boosting if incompatible.

- **Excel read errors**  
  Install the engine: `pip install openpyxl`. Ensure required columns exist.

- **Port already in use**  
  Change backend port `--port 8001` or set frontend port:  
  Windows: `set PORT=3001 && npm start`  
  macOS/Linux: `PORT=3001 npm start`

---

## 📦 Production Notes

- Backend:
  ```bash
  uvicorn main:app --host 0.0.0.0 --port 8000
  # Linux example with Gunicorn:
  # pip install gunicorn
  # gunicorn -k uvicorn.workers.UvicornWorker main:app --bind 0.0.0.0:8000 --workers 2
  ```
- Frontend:
  ```bash
  npm run build
  # deploy ./build via any static host (Netlify, Vercel, Nginx, S3, etc.)
  ```
- Update CORS `allow_origins` to the deployed frontend URL.

---

## 🤝 Acknowledgments

- [FastAPI](https://fastapi.tiangolo.com/)
- [Create React App](https://create-react-app.dev/)
- [scikit‑learn](https://scikit-learn.org/)
- [Pandas](https://pandas.pydata.org/)

---

Happy shipping! 🚀
