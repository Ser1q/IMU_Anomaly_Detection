import pandas as pd
import glob
import os

# dataset directory
DATASET_DIR = "./raw dataset"

# Containers for all data
all_data = []

# Traverse subjects
for subj_path in glob.glob(os.path.join(DATASET_DIR, "sub*")):
    subject = os.path.basename(subj_path)

    # Traverse each activity type folder
    for trial_type in ["ADLs", "Falls", "Near_Falls"]:
        folder_path = os.path.join(subj_path, trial_type)
        if not os.path.exists(folder_path):
            continue
        
        # Traverse all .xlsx files in the folder
        for file_path in glob.glob(os.path.join(folder_path, "*.xlsx")):
            try:
                df = pd.read_excel(file_path)
                df["Subject"] = subject
                df["TrialType"] = trial_type
                df["TrialFile"] = os.path.basename(file_path)
                
                # Normalize time column
                if "Time" in df.columns:
                    df["Time"] = pd.to_datetime(df["Time"], unit="us", origin="unix", errors="coerce")
                
                all_data.append(df)
            
            except Exception as e:
                print(f"Error reading {file_path}: {e}")

merged_df = pd.concat(all_data, ignore_index=True)

# Numerical labels for ML
label_map = {"ADLs": 0, "Near_Falls": 1, "Falls": 2}
merged_df["Label"] = merged_df["TrialType"].map(label_map)

# Save
merged_df.to_csv("imu_fall_detection_combined.csv", index=False)

print("Combined dataset shape:", merged_df.shape)
print("Saved to imu_fall_detection_combined.csv")

# Check
df = pd.read_csv("./cleaned datasets/imu_fall_detection_combined.csv")
df.head()
df.info()
df.value_counts("Subject")
df.value_counts("TrialType")
df.value_counts("Label")
