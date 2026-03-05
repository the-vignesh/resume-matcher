import kagglehub
import os

path = kagglehub.dataset_download("snehaanbhawal/resume-dataset")

print("Dataset downloaded to:", path)

print("\nInside main folder:")
print(os.listdir(path))

print("\nInside 'data' folder:")
print(os.listdir(os.path.join(path, "data")))

print("\nInside 'Resume' folder:")
print(os.listdir(os.path.join(path, "Resume")))
