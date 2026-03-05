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

ROLE_NAMES = {0: 'Leader', 1: 'Scout', 2: 'Realy', 4: 'Standby'}

class RealtimeVisualizer:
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
        
    def read_positions(self):
        if not os.path.exists(POSITION_FILE):
            return False
        
        try:
            with open(POSITION_FILE, 'r') as f:
                lines = f.readlines()
                
            if len(lines) < 2:
                return False
            header = lines[0].strip().split(',')
            if len(header) >= 5:
                self.current_time = float(header[0])
                self.fitness = float[header[1]]
                self.battery = float(header[2])
                self.tasks_done = int(header[3])
                self.collision = int(header[4])
                
            for line in lines[1:]:
                parts = line.strip().split(',')
                if len(parts) >= 5:
                    drone_id = int(parts[0])
                    x, y, z = float(parts[1]), float(parts[2]), float(parts[3])
                    role = int(parts[4])
                        
                    self.drone_positions[drone_id] = (x, y, z)
                    self.drone_roles[drone_id] = role
                    if drone_id not in self.drone_trails:
                        self.drone_trails[drone_id] = deque(maxlen = TRAIL_LENGTH)
                    self.drone_trails[drone_id].append((x, y, z))
                        
            return True
        
        except Exception as e:
            return False
        
    def update_plot(self, frame):
        if not  self.read_positions():
            return

        self.ax.clear()
        self.setup.plot()
        
        for drone_id, (x, y, z) in self.drone_positions.items():
            role = self.drone_roles.get(drone_id, 0)
            color = ROLE_COLORS.get(role, '#000000')
            
            self.ax.scatter([x], [y], [z],
                            c = color, s = 100, alpha = 0.9,
                            edgecolors = 'black', linewidth = 1,
                            makers = 'o')
            
            if drone_id in self.drone_trails and len(self.drone_trails[drone_id]) > 1:
                trail = list(self.drone_trails[drone_id])
                trail_x = [p[0] for p in trail]
                trail_y = [p[1] for p in trail]
                trail_z = [p[2] for p in trail]
                
                for i in range(len(trail) - 1):
                    alpha = (i+1)/len(trail) * 0.3
                    self.ax.plot(trail_x[i:i+2], trail_y[i:i+2], trail_z[i:i+2],
                                 c = color, alpha = alpha, linewidth = 1)
                    
            self.time_text.set_text(f'Time: {self.current_time:.1f}s')
            
            role_counts = {0:0, 1:0, 2:0, 3:0, 4:0}
            for role in self.drone_roles.values():
                role_counts[role]  = role_counts.get(role, 0) + 1
                
                stats = f'Fitness: {self.fitness:.3f}\n'
                stats += f'Battery: {self.battery:.1f}%\n'
                stats += f'Tasks: {self.tasks_done}/8\n'
                stats += f'Collision Avoided: {self.collisions}\n'
                stats += f'\n Role Distribution:\n'
                for role_id, count in role_counts.items():
                    if count > 0:
                        stats += f'{ROLE_NAMES[role_id]}: {count}\n'
                
                self.stats_text.set_text(stats)
                
                # Custom legend
                from matplotlib.patches import Patch
                legend_elements = [Patch(facecolor=ROLE_COLORS[i], label=ROLE_NAMES[i]) 
                                for i in range(5) if role_counts[i] > 0]
                self.ax.legend(handles=legend_elements, loc='upper right', 
                            framealpha=0.9, fontsize=9)
            
            def run(self):
                """Start real-time visualization"""
                anim = FuncAnimation(self.fig, self.update_plot, 
                                interval=UPDATE_INTERVAL, 
                                blit=False, cache_frame_data=False)
                plt.show()
                
def main():
    visualizer = RealtimeVisualizer()
    
    try:
        visualizer.run()
    except KeyboardInterrupt:
        print("\n\nVisualization stopped by user")
    finally:
        # Cleanup
        if os.path.exists(POSITION_FILE):
            os.remove(POSITION_FILE)
        print("Cleanup complete")


if __name__ == '__main__':
    main()