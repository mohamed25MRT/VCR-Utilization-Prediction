#Main Python File

#Import Libraries
import pandas as pd

#Function Calls
from Data_Processor import data_extract
from Model_Train import Train_Model
from Forecasts_Prediction import Week_prediction
from Classify_Demand import classify_and_export_watchlists
from Visualizer import Visualization_Plot
#FolderPath = "C:/Users/DELL/projects/CS5998/RDD" 

def VCR_Util_pipeline():
    print("---Starting Cisco VCR Utilization Pipeline ---")
    
    # 1. Import, Extract and Perform Feature Modeling (Create The Master Data Frame)
    print("### Step 1: Loading and processing weekly Utilization data...")
    #Master_DFRDD = data_extract("C:/Users/DELL/projects/CS5998/RDD")
    Master_DFRDD = data_extract("C:/Users/DELL/projects/CS5998/Data/anonymized_rdd")
    print(f"Loaded {len(Master_DFRDD)} rows across {Master_DFRDD['Assigned To'].nunique()} devices.")
    print("Master_DFRDD Columns : ", Master_DFRDD.columns.tolist())
    
    # 2. Train Model
    print("\n### Step 2: Training XGBoost Model...")
    model, model_features = Train_Model(Master_DFRDD)
    print("Model training complete and saved as 'vcr_model.json'.")

    # 2.1 Feature Importance
    importance_df = pd.DataFrame({
        'Feature' : model_features,
        'Importance' : model.feature_importances_        
    }).sort_values('Importance', ascending= False)
    importance_df.to_csv("XGBOost_Feature_Importance.csv", index=False)
    print("\nTop 3 Contributors for Device Utilization:")
    print(importance_df.head(3).to_string(index=False))
    
    
    # 3. Generate 4-Week Forecast
    print("\n### Step 3: Generating 4-week recursive forecast...")
    forecast_results = Week_prediction(model, Master_DFRDD, model_features)
    
    # 4. Export
    print("\n### Step 4: Classify Demand Tiers & Export Watchlists")
    forecast_results, high_df, low_df = classify_and_export_watchlists(forecast_results)

    output_file = "Final_VCR_Forecast_Report.csv"
    forecast_results.to_csv(output_file, index=False)

    print(f"High-Demand Alerts: {len(high_df)} devices -> High_Demand_Watchlist.csv")
    print(f"Low-Demand Alerts:  {len(low_df)} devices -> Low_Demand_Watchlist.csv")

    # 5. Visualization
    Visualization_Plot(Master_DFRDD)
    
    print(f"\n--- ✅ Success! ---")
    print(f"Final forecast for 1,000 devices exported to: {output_file}")
    
    # Quick summary for the console
    avg_util = forecast_results[['Week+1', 'Week+2', 'Week+3', 'Week+4']].mean()
    print("\nFleet-Wide Predicted Averages:")
    print(avg_util)

if __name__ == "__main__":
    VCR_Util_pipeline()