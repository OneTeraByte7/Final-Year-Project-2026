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
    