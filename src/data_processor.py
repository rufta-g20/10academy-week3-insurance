import pandas as pd
import numpy as np

def load_data(file_path: str = 'data/insurance_data_cleaned.csv') -> pd.DataFrame:
    """Loads the cleaned insurance data from a CSV file."""
    try:
        df = pd.read_csv(file_path, low_memory=False)
        print(f"Data Loaded Successfully from {file_path}.")
        return df
    except FileNotFoundError:
        print(f"Error: Could not find {file_path}. Please ensure the path is correct and run DVC pull.")
        return None

def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Performs essential preprocessing steps:
    1. Converts date columns.
    2. Imputes missing categorical features.
    """
    if df is None:
        return None
        
    # 1. Date Conversion
    if 'TransactionMonth' in df.columns:
        df['TransactionMonth'] = pd.to_datetime(df['TransactionMonth'])
        df['YearMonth'] = df['TransactionMonth'].dt.to_period('M') 
    
    # 2. Impute Categorical Features (Logic from Cell 2)
    categorical_for_imputation = ['Citizenship', 'Bank', 'AccountType', 'MaritalStatus', 'Gender']
    for col in categorical_for_imputation:
        if col in df.columns:
            df[col] = df[col].fillna('Missing')
            
    print("Preprocessing (Date Conversion, Imputation) complete.")
    return df

def summarize_numerical_data(df: pd.DataFrame, cols: list) -> pd.DataFrame:
    """Calculates descriptive statistics for a list of numerical columns."""
    return df[cols].describe()

def calculate_loss_ratio(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """Calculates Loss Ratio (TotalClaims / TotalPremium) segmented by a column (from Cell 3)."""
    
    grouped_data = df.groupby(group_col).agg(
        TotalClaims=('TotalClaims', 'sum'),
        TotalPremium=('TotalPremium', 'sum')
    ).reset_index()
    
    # Calculate Loss Ratio (Handle division by zero)
    grouped_data['LossRatio'] = np.where(
        grouped_data['TotalPremium'] != 0, 
        grouped_data['TotalClaims'] / grouped_data['TotalPremium'], 
        0
    )
    
    return grouped_data

def calculate_temporal_trends(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregates monthly trends for Claim Frequency and Severity (from Cell 5)."""
    if 'YearMonth' not in df.columns:
        raise ValueError("DataFrame must contain 'YearMonth' column. Run preprocess_data().")
        
    monthly_trends = df.groupby('YearMonth').agg(
        ClaimFrequency=('PolicyID', 'count'), 
        ClaimSeverity=('TotalClaims', lambda x: x[x > 0].mean()), # Average claim amount for claims > 0
        TotalPremium=('TotalPremium', 'sum')
    ).reset_index()

    monthly_trends['YearMonth'] = monthly_trends['YearMonth'].astype(str)
    return monthly_trends

def find_top_bottom_makes(df: pd.DataFrame, min_policies: int = 100) -> pd.DataFrame:
    """Finds the top 5 highest and lowest average claim makes (from Cell 7)."""
    if 'make' not in df.columns:
        return None
        
    make_claims = df.groupby('make')['TotalClaims'].agg(['mean', 'sum', 'count']).reset_index()
    make_claims.rename(columns={'mean': 'Avg_Claim', 'count': 'Policy_Count'}, inplace=True)

    filtered_makes = make_claims[make_claims['Policy_Count'] >= min_policies]

    top_makes = filtered_makes.sort_values('Avg_Claim', ascending=False).head(5)
    bottom_makes = filtered_makes.sort_values('Avg_Claim', ascending=True).head(5)
    
    plot_df = pd.concat([top_makes, bottom_makes])
    return plot_df

def calculate_postal_risk(df: pd.DataFrame, min_policies: int = 100) -> pd.DataFrame:
    """Calculates Loss Ratio by Postal Code and filters for high volume (from Cell 9)."""
    
    postal_risk = df.groupby('PostalCode').agg(
        TotalClaims=('TotalClaims', 'sum'),
        TotalPremium=('TotalPremium', 'sum'),
        PolicyCount=('PolicyID', 'count')
    ).reset_index()

    postal_risk['LossRatio'] = np.where(
        postal_risk['TotalPremium'] != 0, 
        postal_risk['TotalClaims'] / postal_risk['TotalPremium'], 
        0
    )

    filtered_postal_risk = postal_risk[postal_risk['PolicyCount'] >= min_policies]
    
    top_risk_codes = filtered_postal_risk.sort_values('LossRatio', ascending=False).head(10)
    return top_risk_codes

def get_percentile_groups(df: pd.DataFrame, group_col: str, metric_col: str, percentile: float = 0.05) -> dict:
    """Segments the data into top and bottom percentile groups based on a metric."""
    
    # 1. Calculate the metric for each group_col value
    grouped_data = df.groupby(group_col).agg(
        TotalClaims=('TotalClaims', 'sum'),
        TotalPremium=('TotalPremium', 'sum'),
        PolicyCount=('PolicyID', 'count')
    ).reset_index()

    # Calculate Loss Ratio
    grouped_data['LossRatio'] = np.where(
        grouped_data['TotalPremium'] != 0, 
        grouped_data['TotalClaims'] / grouped_data['TotalPremium'], 
        0
    )
    
    # Filter for groups with enough volume (e.g., > 100 policies)
    min_policies = 100
    high_volume_groups = grouped_data[grouped_data['PolicyCount'] >= min_policies]

    # 2. Determine percentile cutoffs based on the metric
    n_groups = len(high_volume_groups)
    n_top_bottom = int(n_groups * percentile)
    
    # 3. Get the lists of group IDs
    top_groups = high_volume_groups.nlargest(n_top_bottom, metric_col)[group_col].tolist()
    bottom_groups = high_volume_groups.nsmallest(n_top_bottom, metric_col)[group_col].tolist()
    
    return {'top': top_groups, 'bottom': bottom_groups}