import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

#STEP1: LOAD THE DATASET

print("DATA VALIDATION AND DIMENSIONALITY REDUCTION")
print("-"*50)
file_path="input_data.csv"
try:
   df=pd.read_csv(file_path)
   print("\n Dataset loaded successfully!")

except FileNotFoundError:
   print("\n Error:Dataset file not found!")
   print("Please place input_data.csv in the project folder.")
   raise SystemExit

#STEP2: DISPLAY DATASET INFORMATION

   print("\n Original Dataset:")
   print(df.head())
   print("\n Dataset Shape:",df.shape)
   print("\n Column Data Types:")
   print(df.dtypes)

#STEP3: DATA VALIDATION

   print("\n DATA VALIDATION")
   print("-"*50)
   if not df.columns.is_unique:
    raise ValueError("Duplicate column names detected!")
    if not all(pd.api.types.is_numeric_dtype(dtype)
    for dtype in df.dtype):
      raise TypeError("All columns must contain numerical data!")
      if df.isnull().values.any():
        raise ValueError("Missing values detected in the dataset!")
        if not np.isfinite(df.to_numpy()).all():
          raise ValueError("Infinite values detected in the dataset!")
          print("Data validation successful!")
          print("All columns contain valid numerical data.")

#STEP4: FEATURE SCALING

scaler=StandardScaler()
scaled_data=scaler.fit_transform(df)
print("\n Feature scaling completed!")

#STEP5: APPLY PCA

pca=PCA(n_components=0.95)
reduced_data=pca.fit_tranform(scaled_data)
print("\n PCA applied successfully!")

#STEP6: DISPLAY PCA RESULTS

print ("\n DIMENSIOANALITY REDUCTION RESULTS ")
print("-"*50)
print("Original Number of Features:",df.shape[1])
print("Reduced Number of features:",reduced_data.shape[1])
print("\n Explained Variance Ratio:")
print(pca.explained_variance_ratio_)
print("\n Cumulative Explained Variance:")
print(np.sum(pca.explained_variance_ratio_))
print("\n Variance Preserved:{:.2f}%".format(
    np.sum(pca.explained_variance_ratio_)*100
))

#STEP7:CREATE TRANSFORMED DATAFRAME

columns=[
    f"Principal_Component_{i+1}"
    fori in range(reduced_data.shape[1])
]
reduced_df=pd.DataFrame(
    reduced_data,
    columns=columns
)
print("\n Transformed Dataset:")
print(reduced_df.head())

#STEP8: SAVE THE OUTPUT

reduced_df.to_csv("pca_output.csv",index=False)
print("\n Transformed dataset saved as pca_output.csv")
print("\n PROGRAM EXECUTED SUCCESSFULLY!")

