# VCR-Utilization-Prediction/Forecasting Engine
Predict Utilization of Cisco VCR Devices using XGBoost and a Seq2Seq Model. This project implements a dual-model approach to balance short-term precision with long-term trend visibility. Built on anonymized Cisco Webex Control Hub weekly telemetry (July 2025 – April 2026). This project addresses the BYOD (Bring Your Own Device) visibility gap—where non-bookable meeting rooms lack calendar reservation data—by predicting upcoming weekly utilization across 1,000+ Cisco VCR endpoints and flagging High-Demand and Low-Demand devices for proactive capacity planning.

Developed as part of CS5998 – Capstone Project, Master of Data Science & Artificial Intelligence, Department of Computer Science & Engineering, University of Moratuwa.

## Project Overview
This project uses **XGBoost Machine Learning** to predict the weekly utilization of 1,000+ VCR devices. It also helps capacity planning by providing:
- **Tactical Alerts:** 1-week predictions via XGBoost.
- **Strategic Trends:** 4-week forecast horizons via a Seq2Seq RNN

## Key Features
* **Automated Data Ingestion:** Stacks 40 weeks of telemetry reports.
* **PII Masking:** Custom character mapping to anonymize device names (Not Implemented Due to Complexity).
* **Time-Series Engineering:** Uses 4-week rolling averages and lag features.
* **Forecasting:** Recursive logic to predict usage 4 weeks into the future.

## Modeling Approaches
### 1. XGBoost (Baseline)
- **Architecture:** Gradient Boosted Decision Trees.
- **Input:** 2-week lagged usage + Holiday flags.
- **Performance:** **4.00 MAE**.
- **Best For:** Immediate, high-precision weekly capacity balancing.

### 2. RNN Seq2Seq (Advanced)
- **Architecture:** Encoder-Decoder LSTM (Long Short-Term Memory).
- **Input:** 8-week sequential "lookback" windows.
- **Output:** 4-week continuous forecast horizon.
- **Performance:** **4.20 MAE**.
- **Best For:** Identifying long-term growth momentum and month-ahead planning.

### 3. Actionable High/Low Demand Alerting Layer
Automatically classifies devices into Chronic High Demand ($\ge 25$ hrs/wk), Chronic Low Demand ($< 5$ hrs/wk). 
Highlight Spike Risk and Optimal / Normal tiers using persistence across the 4-week horizon.

### 4. Privacy-First Data Governance

Includes a standalone anonymize_data.py utility that replaces Assigned To identifiers with synthetic IDs (VCR_0001…) and strips sensitive fields (IP Address, Mac Address, Device ID).

### 5. Decoupled Interactive Dashboard (Streamlit)

Instant loading via pre-computed forecast CSVs, featuring KPI scorecards, High/Low Demand Watchlists, one-click CSV exports, individual device inspection, and model explainability tabs (XGBoost Feature Importance 

## Results
* **Mean Absolute Error (MAE):** 4.0 Hours (XGBoost) and 4.2 Hours (RNN Seq2Seq)
* **Top Predictor:** 4-Week Rolling Average
* **Accuracy:** ~90% for typical usage ranges.

## Installation & Usage

## How to Run
1.**Clone the repository:**

   git clone [https://github.com/mohamed25MRT/VCR-Utilization-Prediction.git](https://github.com/mohamed25MRT/VCR-Utilization-Prediction)
   cd VCR-Utilization-Prediction
   
2. Install dependencies: pip install -r requirements.txt

3. Re-Run the ML Pipelines
      python src/main.py 
      python src/mainRNN.py

4. Launch the Dashboard: streamlit run app_modified.py
      Open your browser at http://localhost:8501

**## How to RunDashboard Features**

**Device Selection**: Interactive lookup for any device in the 1,000+ fleet.

**Model Comparison**: Side-by-side visualization of XGBoost vs. RNN predictions.

**Global Metrics**: Real-time tracking of MAE and RMSE across the entire fleet


**Project Structure**

**vcr-utilization-prediction/**

**├── data/**
│   └── anonymized_rdd/               # Anonymized weekly CSV exports (no PII)


**├── outputs/**
│   ├── Final_VCR_Forecast_Report.csv # Full XGBoost 4-week forecast & tiers

│   ├── rnn_fleet_forecast.csv        # Full RNN Seq2Seq 4-week forecast & tiers

│   ├── High_Demand_Watchlist.csv     # Flagged high-utilization devices (>=35 hrs/wk)

│   ├── Low_Demand_Watchlist.csv      # Flagged under-utilized devices (<5 hrs/wk)

│   ├── XGBoost_Feature_Importance.csv# Feature importance scores for explainability

│   └── RNN_Cold_Start_Devices.csv    # Devices with <8 weeks history

**├── src/**
│   ├── Data_Processor.py

│   ├── Data_Processor_RNN.py

│   ├── Model_Train.py

│   ├── Forecasts_Prediction.py

│   ├── Seq2Seq_Pred.py

│   ├── main.py                       # Entry point for XGBoost pipeline

│   └── mainRNN.py                    # Entry point for RNN Seq2Seq pipeline

├── app.py                            # Streamlit interactive dashboard

├── PII_Anonymization.py                 # PII scrubbing script

├── requirements.txt                  # Python dependencies

├── .gitignore

└── README.md

***Python Dependencies***

pandas>=2.0.0

numpy>=1.24.0

scikit-learn>=1.3.0

xgboost>=2.0.0

tensorflow>=2.15.0

matplotlib>=3.7.0

streamlit>=1.30.0

**Author**
M.Z.M. Rizmy (258736A)

Master of Data Science & Artificial Intelligence

Department of Computer Science & Engineering, University of Moratuwa
