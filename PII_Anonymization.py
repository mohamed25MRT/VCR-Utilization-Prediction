#PII Info Anonymization

import pandas as pd
import glob
import os


Raw_Folder = "C:/Users/DELL/projects/CS5998/RDD"
Safe_Folder = "data/anonymized_rdd"
os.makedirs(Safe_Folder, exist_ok = True)

#A Consistent Reversible Free-Mapping across all Files
All_Files = sorted(glob.glob(os.path.join(Raw_Folder, "RDD_*.csv")))
unique_devices = set()

for f in All_Files:
    df = pd.read_csv(f)
    if 'Assigned To' in df.columns:
        unique_devices.update(df['Assigned To'].dropna().unique())

device_Map = {name: f"VCR_{idx+1:04d}" for idx, name in enumerate(sorted(unique_devices))}

#Remove PII Columns and Save Anonymized Copies
drop_columns = ['IP Address', 'Mac Address', 'Device ID'] #Drop Sensitive Network Elements

for f in All_Files:
    df =pd.read_csv(f)
    if 'Assigned To' in df.columns:
        df['Assigned To'] = df['Assigned To'].map(device_Map)
    df = df.drop(columns=[c for c in drop_columns if c in df.columns])

    output_Path = os.path.join(Safe_Folder, os.path.basename(f))
    df.to_csv(output_Path, index=False)

print(f"Anonymized {len(All_Files)} files across {len(device_Map)} dvices into {Safe_Folder}.")

