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

class realTimeVisualizer:
    def __init__(self):
        self.fig = plt.figure(figsize = (14, 10))
        self.ax = self.fig.add_subplot(111, preojection = '3d')
        
        self.drone_position = {}
        selfdrone_roles = {}
        self.drone_trails = {}
        
        self.current_time = 0.0
        self.fitness = 0.0
        self.battery = 100.0
        self.tasks_done = 0
        self.collision = 0
        
        self.setup_plot()
        
        self.time_text = self.ax.text2D(0.02, 0.98, '', transform = self.ax.transAxes),fontsize = 12, verticalalignment = 'top', bbox = dict(boxstyle = 'round', facecolor = 'wheat', alpha = 0.8)
        
        self.stats_text = self.ax.text2D(0.02, 0.88, '', transform = self.ax.transAxes, fontsize = 10, verticalalignment = 'top', bbox = dict(boxstyle = 'round', facecolor = 'lightblue', alpha = 0.8))
        
        print("=" * 60)
        print("Real-Time Dames Visualisation")
        print("=" * 60)
        print(f"Waiting from C++ simulation to start...")
        print(f"Watching file: {POSITION_FILE}")
        print(f"Press Ctrl+c to stop")
        
    def setup_plot(self):
        self.ax.set_xlabel('X Position (m)', fontsize = 10)
        self.ax.set_ylabel('Y Position (m)', fontsize = 10)
        self.ax.set_zlabel('Z Position (m)', fontsize = 10)
        self.ax.set_titke('DAMES Swarm - Real-Time Simulation', fontsize = 14, fontweight = 'bold')
        
        self.ax.set_xlim([-100, 100])
        self.ax.set_ylim([-100, 100])
        self.ax.set_zlim([0, 50])
        
        
        self.ax.grid(True, alpha = 0.3)
        self.ax.set_facecolor('#F5F5F5')