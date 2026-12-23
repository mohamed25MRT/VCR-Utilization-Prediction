#Dashboard Application for Easy View

#Import Libraries
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from Data_Processor import data_extract
from Model_Train import Train_Model
from Forecasts_Prediction import Week_prediction
from Data_Processor_RNN import data_extract_RNN
from Seq2Seq_Pred import Seq_2_Seq_Model,Seq2seq_Data
from mainRNN import mainRNN
from main import VCR_Util_pipeline

st.set_page_config(page_title="VCR Utilization AI", layout="wide")

# Cache the data so the app stays fast
@st.cache_data
def get_data_and_forecast():
    #A. XGBoost Logic
    Master_DFRDD = data_extract("C:/Users/DELL/projects/CS5998/Data/anonymized_rdd")
    #model, model_features = Train_Model(Master_DFRDD)
    #forecast_results = Week_prediction(model, Master_DFRDD, model_features)

    xgb_forecast = pd.read_csv("Final_VCR_Forecast_Report.csv")
    rnn_forecast = pd.read_csv("rnn_fleet_forecast.csv")

    #Explainability Factors
    xgb_importance = pd.read_csv("XGBoost_Feature_Importance.csv")
    cold_start = pd.read_csv("RNN_Cold_Start_Devices.csv")


    #return Master_DFRDD, forecast_results, rnn_forecast
    return Master_DFRDD, xgb_forecast, rnn_forecast, xgb_importance, cold_start

def ensure_demand_tiers(df, week_cols, high_thresh=25.0, low_thresh=5.0):
    """Adds Demand_Tier and Flags, if not already saved in the CSV."""
    df = df.copy()
    if 'Demand_Tier' not in df.columns:
        df['High_Demand_Weeks'] = (df[week_cols] >= high_thresh).sum(axis=1)
        df['Low_Demand_Weeks'] = (df[week_cols] < low_thresh).sum(axis=1)
        df['Avg_4W_Forecast'] = df[week_cols].mean(axis=1)

        conditions = [
            df['High_Demand_Weeks'] >= 3,
            df['Low_Demand_Weeks'] >= 3,
            df[week_cols[0]] >= high_thresh,
            df[week_cols[0]] < low_thresh
        ]
        choices = [
            'Chronic High Demand (Capacity Risk)',
            'Chronic Low Demand (Under-utilized)',
            'Spike Risk (Week +1 High)',
            'Idle Next Week (Week +1 Low)'
        ]
        df['Demand_Tier'] = np.select(conditions, choices, default='Optimal / Normal')
    return df

#Loading the Data to Steamlit App and Modifying it
#Master_DFRDD, forecast_results, rnn_forecast = get_data_and_forecast()
Master_DFRDD, xgb_forecast, rnn_forecast, xgb_importance, cold_start = get_data_and_forecast()

# Ensure demand tiers exist even if using older CSV exports
xgb_weeks = [c for c in ['Week_+1', 'Week_+2', 'Week_+3', 'Week_+4'] if c in xgb_forecast.columns]
rnn_weeks = [c for c in ['Week+1', 'Week+2', 'Week+3', 'Week+4', 'Week_+1', 'Week_+2', 'Week_+3', 'Week_+4'] if c in rnn_forecast.columns]

xgb_forecast = ensure_demand_tiers(xgb_forecast, xgb_weeks)
rnn_forecast = ensure_demand_tiers(rnn_forecast, rnn_weeks)

high_xgb = xgb_forecast[xgb_forecast['Demand_Tier'].str.contains('High|Spike')].sort_values('Avg_4W_Forecast', ascending=False)
low_xgb = xgb_forecast[xgb_forecast['Demand_Tier'].str.contains('Low|Idle')].sort_values('Avg_4W_Forecast', ascending=True)

high_rnn = rnn_forecast[rnn_forecast['Demand_Tier'].str.contains('High|Spike')].sort_values('Avg_4W_Forecast', ascending=False)
low_rnn = rnn_forecast[rnn_forecast['Demand_Tier'].str.contains('Low|Idle')].sort_values('Avg_4W_Forecast', ascending=True)


##### --- Header & KPIs ---######

st.title ("Cisco VCR Utilization Forecast")

# Assuming your variables are rnn_mae = 4.2 and xgb_mae = 4.0
st.header("🏆 Model Performance Summary")

col1, col2, col3, col4, col5 = st.columns(5)

col1.metric("XGBoost MAE", "4.00 hrs", help="Average weekly error for the Tabular baseline model.")
# This shows the RNN MAE and highlights that it is 0.2 higher than XGBoost
col2.metric("RNN Seq2Seq MAE", "4.20 hrs", delta="-0.20", delta_color="inverse", help="Average error across the 4-week forecast horizon.")

col3.metric("Target Accuracy", "< 5.00 hrs", delta="Goal Met", delta_color="normal")

col4.metric("High-Demand Alerts (XGB)", len(high_xgb), help="Devices flagged >= 25 hrs/week.")
col5.metric("Low-Demand Alerts (XGB)", len(low_xgb), help="Devices flagged < 5 hrs/week.")

st.divider()

#Sidebar Controls and Download Option

Device_list = [""] + list(Master_DFRDD['Assigned To'].unique())
st.sidebar.header("Controls")
Selected_Device = st.sidebar.selectbox(
    "Select a Device ID to begin:", 
    options=Device_list,
    index=0  # This ensures it starts on the empty string ""
)

#st.sidebar.header("Controls")
#Device_list = [""] + sorted(list(Master_DFRDD['Assigned To'].unique()))
#Selected_Device = st.sidebar.selectbox("Select a Device ID to inspect:", options=Device_list, index=0)

st.sidebar.header("Data Actions")
csv = xgb_forecast.to_csv(index=False).encode('utf-8')
st.sidebar.download_button(
    label="Download Full XGBoost 4-Week Forecast CSV",
    data=csv,
    file_name='Final_VCR_Forecast_Report.csv',
    mime='text/csv',
)
st.sidebar.download_button(
    label="Download High-Demand Watchlist",
    data=high_xgb.to_csv(index=False).encode('utf-8'),
    file_name='High_Demand_Watchlist.csv',
    mime='text/csv',
)
st.sidebar.download_button(
    label="Download Low-Demand Watchlist",
    data=low_xgb.to_csv(index=False).encode('utf-8'),
    file_name='Low_Demand_Watchlist.csv',
    mime='text/csv',
)

# Dashboard UI || Main View

#Prediction_DF = forecast_results[forecast_results['Assigned To'] == Selected_Device]
Prediction_DF = xgb_forecast[xgb_forecast['Assigned To'] == Selected_Device]


#Plotly Chart
#Figure = px.line(Device_DF, x = 'ReportStart', y ='Total Hours Used', title = f"Trend for {Selected_Device}")
#st.plotly_chart(Figure)

st.write("4 Week Prediction")
st.dataframe(Prediction_DF)

if Selected_Device == "":
    tab_high, tab_low, tab_explain, tab_overview = st.tabs([
        "🔴 High-Demand Watchlist",
        "🟡 Low-Demand Watchlist",
        "🔍 Model Explainability",
        "📊 Fleet Overview"
    ])
    with tab_high:
        st.subheader("Devices Predicted for High Demand (≥ 35 hrs/week)")
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown(f"**XGBoost Flagged ({len(high_xgb)} devices)**")
            st.dataframe(high_xgb[['Assigned To', 'Demand_Tier', 'Avg_4W_Forecast'] + xgb_weeks], use_container_width=True)
        with col_b:
            st.markdown(f"**RNN Seq2Seq Flagged ({len(high_rnn)} devices)**")
            st.dataframe(high_rnn[['Assigned To', 'Demand_Tier', 'Avg_4W_Forecast'] + rnn_weeks], use_container_width=True)

    with tab_low:
        st.subheader("Devices Predicted for Low Demand (< 5 hrs/week)")
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown(f"**XGBoost Flagged ({len(low_xgb)} devices)**")
            st.dataframe(low_xgb[['Assigned To', 'Demand_Tier', 'Avg_4W_Forecast'] + xgb_weeks], use_container_width=True)
        with col_b:
            st.markdown(f"**RNN Seq2Seq Flagged ({len(low_rnn)} devices)**")
            st.dataframe(low_rnn[['Assigned To', 'Demand_Tier', 'Avg_4W_Forecast'] + rnn_weeks], use_container_width=True)

    with tab_explain:
        st.subheader("Model Explainability & Diagnostics")
        col_x, col_r = st.columns(2)
        with col_x:
            st.markdown("**XGBoost Feature Importance**")
            if xgb_importance is not None:
                st.bar_chart(xgb_importance.set_index('Feature')['Importance'])
            else:
                st.info("Run your updated XGBoost script to generate `XGBoost_Feature_Importance.csv`.")
        #with col_r:
        #    st.markdown("**RNN Accuracy by Forecast Horizon (W+1 to W+4)**")
        #    if rnn_horizon is not None:
        #        st.dataframe(rnn_horizon, use_container_width=True)
        #        st.line_chart(rnn_horizon.set_index('Horizon')[['MAE_Hours', 'RMSE_Hours']])
        #    else:
        #        st.info("Run your updated RNN script to generate `RNN_Horizon_Metrics.csv`.")

        if cold_start is not None and not cold_start.empty:
            st.warning(f"{len(cold_start)} device(s) have < 8 weeks of history (Cold-Start) and rely on the XGBoost baseline.")

    with tab_overview:
        m1, m2 = st.columns(2)
        m1.metric("Total Devices Monitored", len(Master_DFRDD['Assigned To'].unique()))
        m2.metric("Latest Report Date", Master_DFRDD['ReportStart'].max().strftime('%Y-%m-%d'))
        st.caption("Select any Device ID from the sidebar to inspect individual historical trends and dual-model forecasts.")

else:
    st.subheader(f"Device Inspection: {Selected_Device}")
    col1, col2 = st.columns([2, 1])

    with col1:
        st.subheader("Historical Usage")
        hist_data = Master_DFRDD[Master_DFRDD['Assigned To'] == Selected_Device]
        st.line_chart(hist_data.set_index('ReportStart')['Total Hours Used'])

    with col2:
        st.subheader("***XGBoost 4-Week Prediction")
        dev_forecast = xgb_forecast[xgb_forecast['Assigned To'] == Selected_Device].iloc[:,1:].T
        #st.dataframe(dev_forecast.iloc[1:], columns=["Predicted Hours"])
        #st.dataframe(dev_forecast.iloc[1:])
        
        dev_forecast.columns = ["predicted Hours"]
        st.table(dev_forecast)

        next_week = dev_forecast.iloc[0, 0]
        if next_week > 40:
            st.warning(f"High usage predicted: {next_week:.1f} hrs")


# Load the pre-calculated RNN results
    st.divider()

    # --- RNN Section ---
    st.subheader(f"RNN Seq2Seq Prediction for {Selected_Device}")
    
    # Filter the RNN dataframe for the selected device
    dev_rnn_row = rnn_forecast[rnn_forecast['Assigned To'] == Selected_Device]

    if not dev_rnn_row.empty:
        # Transpose it so it looks like a vertical table (matching XGBoost style)
        dev_rnn_display = dev_rnn_row.drop(columns=['Assigned To']).T
        dev_rnn_display.columns = ["RNN Predicted Hours"]
        
        # Display the table and a small plot
        col_table, col_plot = st.columns([1, 2])
        
        with col_table:
            st.table(dev_rnn_display)
            
        with col_plot:
            # Simple line chart for the 4-week trend
            st.line_chart(dev_rnn_display)
    else:
        st.warning("No RNN sequence data available for this device (requires 8 weeks of history).")