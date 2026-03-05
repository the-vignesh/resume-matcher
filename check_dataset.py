import kagglehub
import os
import pandas as pd

path = kagglehub.dataset_download("snehaanbhawal/resume-dataset")

csv_path = os.path.join(path, "Resume", "Resume.csv")

print("CSV Path:", csv_path)

df = pd.read_csv(csv_path)

print(df.head())
