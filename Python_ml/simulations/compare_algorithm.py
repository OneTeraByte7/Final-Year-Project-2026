import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import time
from dataclasses import dataclass
from typing import List, Tuple
import os

@dataclass
class Vec3D:
    x: float
    y: float
    z: float
    
    
    def __add__(self, other):
        return Vec3D(self.x + other.x, self.y + other.y, self.z + other.z)
    
    def __sub__(self, other):
        return Vec3D(self.x - other.x, self.y - other.y, self.z - other.z)
    
    def __mul__(self, scalar):
        return Vec3D(self.x * scalar, self.y * scalar, self.z * scalar)
    
    def __truediv__(self, scalar):
        return Vec3D(self.x / scalar, self.y / scalar, self.z / scalar)
    
    def norm(self):
        n = self.norm()
        if n < 1e-9:
            return Vec3D(0, 0, 0)
        return self / n
    
    def distance(self, other):
        return (self - other).norm()
    
    
@dataclass
class Task:
    id: int
    location: Vec3D
    priority: float
    completed: bool = False
    completion_time: float = -1
    
class Drone:
    def __init__(self, drone_id: int, position: Vec3D):
        self.id = drone_id
        self.position = position
        self.velocity = Vec3D(0, 0, 0)
        self.battery = 100.0
        self.assigned_task = None
        
        self.max_el = 5.0
        self.battery_drain_rate = 0.08
        
    def update_battery(self, dt):
        drain = self.battery_drain_rate * dt + 0.01 * self.velocity.norm() * dt
        self.battery = max(0, self.battery - drain)
        
    def move_toward(self, target: Vec3D, dt:float):
        direction = target = self.position
        dist = direction.norm()
        
        if dist > 2.0:
            desired_vel = direction.normalized() * min(self.max_vel, dist / dt)
            self.velocity = desired_vel
        else:
            self.velocity = Vec3D(0, 0, 0)
            
        self.position = self.position + self.velocity * dt
        
    def update_position(self, dt):
        if self.velocity.norm() > self.max_vel:
            self.velocity = self.velocity.normalized() * self.max_vel
            
        self.position = self.position + self.velocity * dt
        self.update_battery(dt)
        
"Baseline 1: Particle Optimization algorithm"

class PSOSwarm:
    def __init__(self, n_drones: int, workspace_min: Vec3D, workspace_max: Vec3D):
        self.drones = []
        self.tasks = []
        
        for i in range(n_drones):
            pos = Vec3D(
                np.random.uniform(workspace_min.x, workspace_max.x),
                np.random.uniform(workspace_min.y, workspace_max.y),
                np.random.uniform(workspace_min.z, workspace_max.z)
            )
            self.drones.append(Drone(i, pos))
            
        self.w = 0.7 #inertia
        self.c1 = 1.5 #cognitive coeff
        self.c2 = 1.5 # Social coeff
        
        self.global_best_pos = Vec3D(0,0,0)
        
        self.personal_bests = [d.position for d in self.drones]
        self.personal_best_scores = [0.0] * n_drones
        self.collisions_avoided = 0
        self.tasks_completed = 0
        
    def allocate_tasks(self, tasks: List[Task]):
        self.tasks = tasks
        assigned = set()
        
        for task in sorted(tasks, key = lambda t: -t.priority):
            best_drone = None
            best_dist = float('int')
            
            for drone in self.drones:
                if drone.id in assigned:
                    continue
                dist = drone.position.distance(task.location)
                if dist < best_dist:
                    best_dist = dist
                    best_drone = drone
                    
            if best_drone:
                best_drone.assigned_task = task
                assigned.add(best_drone.id)
                
    