# src/plotting_utils.py

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Set global plot style
sns.set_style("whitegrid")

def plot_distributions(df: pd.DataFrame, cols: list):
    """Plots log-scaled histograms with median lines for numerical features (from Cell 4)."""
    plt.figure(figsize=(15, 5))
    for i, col in enumerate(cols):
        plt.subplot(1, 3, i + 1)
        sns.histplot(df[col], kde=True, bins=30)
        plt.xscale('log') 
        plt.axvline(df[col].median(), color='red', linestyle='--', label='Median')
        plt.title(f'Distribution of {col} (Log Scale)')
        plt.legend()
    plt.tight_layout()
    plt.show()

def plot_outliers_zoomed(df: pd.DataFrame, cols: list, quantile: float = 0.95):
    """Plots box plots zoomed to a specified quantile to highlight core data (from Cell 4)."""
    plt.figure(figsize=(15, 5))
    for i, col in enumerate(cols):
        plt.subplot(1, 3, i + 1)
        sns.boxplot(y=df[col])
        plt.title(f'Box Plot for Outlier Detection in {col} (Zoomed)')
        
        # Set Y-limit dynamically
        upper_limit = df[col].quantile(quantile)
        if upper_limit > 0:
            plt.ylim(0, upper_limit) 
        else:
            # Set a small default limit if the 95th percentile is 0
            plt.ylim(0, df[col].max() + 1)
    plt.tight_layout()
    plt.show()

def plot_temporal_trend(df: pd.DataFrame, x_col: str, y_col: str, title: str):
    """Plots line charts for temporal trends (from Cell 5)."""
    plt.figure(figsize=(12, 5))
    sns.lineplot(x=x_col, y=y_col, data=df)
    plt.title(title)
    plt.xlabel('Month')
    plt.ylabel(y_col)
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.show()

def plot_correlation_heatmap(df: pd.DataFrame, cols: list, title: str):
    """Plots a heatmap for the correlation matrix (from Cell 6)."""
    corr_matrix = df[cols].corr()
    plt.figure(figsize=(6, 5))
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f")
    plt.title(title)
    plt.show()

def plot_segmented_bar(data: pd.DataFrame, x_col: str, y_col: str, title: str, hue_col: str = None, palette: list = None):
    """
    A versatile function to plot segmented bar charts (from Cells 7, 8, 10).
    Automatically creates horizontal bar chart if y_col is categorical and x_col is numerical.
    """
    plt.figure(figsize=(10, 6) if hue_col is None else (12, 7))
    
    # Determine orientation for readability (especially for Vehicle Make)
    if data[y_col].dtype == 'object' and data[x_col].dtype in ['float64', 'int64']:
        sns.barplot(x=x_col, y=y_col, data=data, hue=hue_col, palette=palette, dodge=(hue_col is not None))
        plt.xlabel(f"{x_col} ({'USD' if 'Claim' in x_col or 'Premium' in x_col else ''})")
        plt.ylabel(y_col)
    else:
        # Default vertical bar chart
        sns.barplot(x=x_col, y=y_col, data=data, hue=hue_col, palette=palette, dodge=(hue_col is not None))
        plt.xticks(rotation=45, ha='right')
        plt.xlabel(x_col)
        plt.ylabel(y_col)

    plt.title(title)
    if hue_col:
        plt.legend(title=hue_col)
    plt.tight_layout()
    plt.show()