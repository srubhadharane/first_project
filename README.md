# Airline Passenger Satisfaction — End-to-End ML Project & React App

An end-to-end machine learning project that predicts whether an airline passenger is **Satisfied** or **Neutral/Dissatisfied** based on 129,880 passenger survey records, wrapped in a local **FastAPI** backend and a **React (Vite)** web application.

## Project Structure

```text
airline_website/
├── data/
│   └── airline_passenger_satisfaction.csv   # Raw Kaggle dataset (129,880 rows x 24 columns)
├── notebooks/
│   └── ml_pipeline.py                       # Numbered Steps 1–11 (cleaning, EDA, training, evaluation, persistence)
├── eda_charts/                              # Saved PNG visualizations from EDA & model comparison
├── models/                                  # Persisted winning model, scaler, encoders, feature list, metadata
├── backend/
│   ├── main.py                              # FastAPI server (GET /health, POST /predict)
│   └── requirements.txt                     # Backend Python dependencies
├── frontend/                                # Vite + React interactive prediction app
├── requirements.txt                         # Full Python dependencies with pinned versions
└── README.md
```

## Setup & Installation (Windows / Local)

### 1. Python Environment

Create or activate a Python virtual environment (`.venv` is already configured if using the existing setup) and install all dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Run the ML Pipeline (Steps 1–11)

Reproduces data cleaning, all EDA PNG charts in `eda_charts/`, model training/evaluation, and saves the winning model artifacts in `models/`:

```powershell
.\.venv\Scripts\python.exe notebooks\ml_pipeline.py
```

### 3. Run the FastAPI Backend

```powershell
cd backend
..\.venv\Scripts\uvicorn.exe main:app --reload --port 8000
```

- Health check: `GET http://localhost:8000/health`
- Prediction endpoint: `POST http://localhost:8000/predict`
- Interactive Swagger docs: `http://localhost:8000/docs`

### 4. Run the React Frontend

In a second terminal:

```powershell
cd frontend
npm install && npm run dev
```

Open `http://localhost:5173` in your browser.

---

## Model Comparison Results (80/20 Stratified Split, `RANDOM_STATE = 42`)

All four classifiers were trained on the `StandardScaler`-transformed training split (`103,904` rows) and evaluated on the held-out test split (`25,976` rows), with hyperparameters tuned to prevent overfitting (all train-vs-test accuracy gaps are under `1.4%`):

| Model | Train Accuracy | Test Accuracy | Overfit Gap | Precision | Recall | F1 Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost (Winner)** | **0.9758** | **0.9659** | **+0.0099** | **0.9746** | **0.9462** | **0.9602** | **0.9955** |
| Random Forest | 0.9728 | 0.9593 | +0.0135 | 0.9652 | 0.9404 | 0.9526 | 0.9934 |
| Decision Tree | 0.9549 | 0.9515 | +0.0035 | 0.9620 | 0.9249 | 0.9431 | 0.9890 |
| Logistic Regression | 0.8736 | 0.8773 | -0.0037 | 0.8717 | 0.8415 | 0.8563 | 0.9295 |

**Winner:** **XGBoost** achieved the highest test accuracy (**96.59%**), F1 score (**0.9602**), and ROC-AUC (**0.9955**), generalizing cleanly without overfitting.

---

## Top Satisfaction Drivers (Step 11 Summary)

Both the winning **XGBoost** model and **Random Forest** agree closely on the primary factors driving airline passenger satisfaction. **Online Boarding** is the single strongest predictor (XGBoost importance `0.2744`, Random Forest `0.1818`), showing that a frictionless digital boarding experience sets passenger expectations early. Cabin and trip context also play a major role: flying in **Business Class** (`0.1656` XGBoost) and traveling for **Business** rather than Personal reasons (`0.1079` XGBoost) are strongly associated with higher satisfaction rates. Among onboard services, **In-flight Wifi Service** (`0.1278` XGBoost, `0.1568` Random Forest) and **In-flight Entertainment** (`0.0521` XGBoost) have the largest impact, followed by **Customer Type** (Returning vs. First-time, `0.0592`). Operational delays (`Departure Delay`, `Arrival Delay`) and demographics (`Age`, `Gender`) have far less predictive weight than digital touchpoints, cabin tier, and core in-flight amenities.
