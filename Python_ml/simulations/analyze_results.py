import pandas as pd
import numpy as np
import matplotlib as plt
import seaborn as sns
from matplotlib.patches import Rectangle
import os

sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (14, 8)
plt.rcParams['fontsize'] = 10

def load_simulations_data(filepath='data/simul')