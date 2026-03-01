import pandas as pd
import numpy as np
import matplotlib as plt
import seaborn as sns
from matplotlib.patches import Rectangle
import os

sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (14, 8)
plt.rcParams['fontsize'] = 10

def load_simulations_data(filepath='data/simulations.csv'):
    if not os.path.exists(filepath):
        print(f"ERROR: File not found: {filepath}")
        print("Please copy simulations_results.csv from C++ output to data/folder")
        return None
    
    df = pd.read_csv(filepath)
    print(f"Loaded {len(df)} timestamp from simulations")
    return df