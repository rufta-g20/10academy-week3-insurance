import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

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

def create_modeling_pipeline(df: pd.DataFrame, target_col: str, test_size: float = 0.2, random_state: int = 42) -> tuple:
    """
    Handles preprocessing, feature engineering, and splits data for modeling.
    
    Returns: X_train, X_test, y_train, y_test, preprocessor
    """
    
    # --- 1. Define Features and Targets ---
    # Drop calculated margin/claimflag features if they exist and are not the target
    features_df = df.drop(columns=['PolicyID', 'TransactionMonth', 'YearMonth', 
                                   'TotalPremium', 'TotalClaims', 'ClaimFlag', 'Margin'], 
                                   errors='ignore')
    
    X = features_df.drop(columns=[target_col], errors='ignore')
    y = df[target_col]
    
    # Identify column types
    numerical_cols = X.select_dtypes(include=np.number).columns.tolist()
    categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

    # --- 2. Feature Engineering (Log Transformation for Skewness) ---
    # Apply log(1+x) transformation to highly skewed numerical features
    skewed_cols = ['CustomValueEstimate', 'SumInsured'] # Assuming these were identified in EDA
    for col in skewed_cols:
        if col in numerical_cols:
            X[f'{col}_log'] = np.log1p(X[col])
            numerical_cols.remove(col)
            numerical_cols.append(f'{col}_log')
            X.drop(columns=[col], inplace=True)

    # --- 3. Preprocessing Pipelines ---
    
    # Numerical pipeline: Impute with median, then scale
    numerical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')), # <--- ADDED IMPUTATION
        ('scaler', StandardScaler())
    ])
    
    # Categorical pipeline: Impute with a constant ('missing_cat'), then One-hot encode
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='missing_category')), # <--- ADDED IMPUTATION
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])
    
    # Create the column transformer (preprocessor)
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numerical_transformer, numerical_cols),
            ('cat', categorical_transformer, categorical_cols)
        ],
        remainder='passthrough' # Keep any other columns, though none are expected
    )

    # --- 4. Train-Test Split ---
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, 
        stratify=df['ClaimFlag'] if target_col == 'ClaimFlag' else None # Stratify for classification
    )
    
    return X_train, X_test, y_train, y_test, preprocessor