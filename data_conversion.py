import pandas as pd
import os

INPUT_FILE = 'data/MachineLearningRating_v3.txt'
OUTPUT_FILE = 'insurance_data_cleaned.csv' 
# Using a clean name for the output file

# --- 1. Read the Pipe-Separated File ---
try:
    # Specify the delimiter as the pipe character ('|')
    # Use skipinitialspace=True to handle potential leading spaces, 
    # especially noted in the TotalClaims column (e.g., '.000000000000        ')
    print(f"Reading data from {INPUT_FILE}...")
    df = pd.read_csv(
        INPUT_FILE, 
        delimiter='|', 
        skipinitialspace=True,
        # Increase the max number of rows to display when inferring types, 
        # as the default (1000) might be too small for large files.
        low_memory=False 
    )

    # --- 2. Write to a standard Comma-Separated CSV File ---
    # Index=False prevents Pandas from writing the DataFrame index as a column
    print(f"Writing data to {OUTPUT_FILE}...")
    df.to_csv(OUTPUT_FILE, index=False)
    
    print(f"\n✅ Conversion successful! Data saved to {OUTPUT_FILE}.")

    # --- Optional: Basic Data Check ---
    print("\nVerification check (first 5 rows of new CSV):")
    print(df.head())
    
except FileNotFoundError:
    print(f"Error: The input file {INPUT_FILE} was not found.")
except Exception as e:
    print(f"An error occurred during conversion: {e}")