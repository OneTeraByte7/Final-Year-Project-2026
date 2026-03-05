import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.animation import FuncAnimation
import time
import os
from collections import deque


POSITION_FILE = r'F:\BTech Project\Shared\realtime_positions.txt'
UPDATE_INTERVAL = 10
TRAIL_LENGTH = 100

ROLE_COLORS = {
    0: '#E63946',
    1: '#F77F00',
    2: '#06AED5',
    3: '#118AB2',
    4: '#073B4C',
}

ROLE_NAMES = {0: 'Leader', 1:: 'Scout', 2: 'Realy', 4: 'Standby'}

cla