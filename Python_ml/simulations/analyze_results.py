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

def plot_comprehensive_analysis(df, save_path='visulaization/simulations_analysis.png'):
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
    
    #for fitness
    ax1 = fig.add_subplot(gs[0, :2])
    ax1.plot(df['time'], df['fitness'], linewidth=2, color = '#2E86AB')
    ax1.fill_between(df['time'], df['fitness'], alpha=0.3, color='#2E86AB')
    ax1.set_xlabel('Time (s)', fontsize=12)
    ax1.set_ylabel('Global Fitness', fontsize=12)
    ax1.set_title('Swarm Fitness Evolution', fontsize=14, fontweight='bold')
    ax1.grid(alpha=0.3)
    
    