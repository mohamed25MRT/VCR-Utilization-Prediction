#Function for Forecast Classifying and Watchlist for High and Low Usage

import numpy as np

def classify_and_export_watchlists(forecast_results, high_thresh=25.0, low_thresh=5.0):
    weeks = ['Week+1', 'Week+2', 'Week+3', 'Week+4']
    
    # Calculate persistence across the 4-week horizon
    forecast_results['High_Demand_Weeks'] = (forecast_results[weeks] >= high_thresh).sum(axis=1)
    forecast_results['Low_Demand_Weeks'] = (forecast_results[weeks] < low_thresh).sum(axis=1)
    forecast_results['Avg_4W_Forecast'] = forecast_results[weeks].mean(axis=1)
    
    # Classify devices
    conditions = [
        forecast_results['High_Demand_Weeks'] >= 3,
        forecast_results['Low_Demand_Weeks'] >= 3,
        forecast_results['Week+1'] >= high_thresh,
        forecast_results['Week+1'] < low_thresh
    ]
    choices = [
        'Chronic High Demand (Capacity Risk)',
        'Chronic Low Demand (Under-utilized)',
        'Spike Risk (Week +1 High)',
        'Idle Next Week (Week +1 Low)'
    ]
    forecast_results['Demand_Tier'] = np.select(conditions, choices, default='Optimal / Normal')
    
    # Export separate watchlists for Streamlit & IT ops
    high_df = forecast_results[forecast_results['Demand_Tier'].str.contains('High|Spike')].sort_values('Avg_4W_Forecast', ascending=False)
    low_df = forecast_results[forecast_results['Demand_Tier'].str.contains('Low|Idle')].sort_values('Avg_4W_Forecast', ascending=True)
    
    high_df.to_csv("High_Demand_Watchlist.csv", index=False)
    low_df.to_csv("Low_Demand_Watchlist.csv", index=False)
    
    return forecast_results, high_df, low_df