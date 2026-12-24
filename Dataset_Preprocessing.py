import pandas as pd

# Define file paths
file1 = "D:/Dheeraj/Dheeraj IV Sem/Bio-II/Project/MEGASTROKE_data/MEGASTROKE.2.AIS.EUR.out"
file2 = "D:/Dheeraj/Dheeraj IV Sem/Bio-II/Project/MEGASTROKE_data/MEGASTROKE.2.AIS.TRANS.out"

# Load datasets with explicit tab separator and error handling
try:
    df1 = pd.read_csv(file1, sep=r"\s+", engine="python", encoding="utf-8")
    df2 = pd.read_csv(file2, sep=r"\s+", engine="python", encoding="utf-8")
except Exception as e:
    print(f"Error loading files: {e}")
    exit()

# Check if 'MarkerName' column exists
if "MarkerName" not in df1.columns or "MarkerName" not in df2.columns:
    print("Error: 'MarkerName' column not found. Check delimiter in input files.")
    print("Columns found in File 1:", df1.columns)
    print("Columns found in File 2:", df2.columns)
    exit()

# Merge datasets
df_ais = pd.concat([df1, df2], axis=0).reset_index(drop=True)

# Drop missing values
df_ais.dropna(inplace=True)

# Drop duplicate SNPs based on 'MarkerName'
df_ais.drop_duplicates(subset=["MarkerName"], inplace=True)

# Convert numeric columns to float
numeric_cols = ["Freq1", "Effect", "StdErr", "P-value"]
df_ais[numeric_cols] = df_ais[numeric_cols].apply(pd.to_numeric, errors="coerce")

# Select important columns
df_ais = df_ais[["MarkerName", "Allele1", "Allele2", "Freq1", "Effect", "StdErr", "P-value"]]

# Final dataset summary
print("Final dataset shape:", df_ais.shape)
print(df_ais.head())

# Save the preprocessed dataset
output_path = "D:/Dheeraj/Dheeraj IV Sem/Bio-II/Project/MEGASTROKE_data/Preprocessed_AIS.csv"
df_ais.to_csv(output_path, index=False)
print(f"Preprocessed dataset saved at: {output_path}")
