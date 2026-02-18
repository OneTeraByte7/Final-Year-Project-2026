import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from typing import List, Tuple

class TrajectoryPredictor(nn.Module):
    """
    Novel: LSTM-based trajectory predictor for improved collision avoidance
    Predicts future drone positions based on historical state
    """
    def __init__(self, input_size, hidden_size = 64, num_layers = 2, output_size = 3):
        super(TrajectoryPredictor, self).__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first = True)
        
        self.fc1 = nn.Linear(hidden_size, 32)
        self.fc2 = nn.Linear(32, output_size)
        
        self.relu = nn.ReLu()
        self.dropout = nn.Dropout(0.2)
        
    def forward(self, x, hidden = None):
        
        lastm_out, hidden = self.lstm(x, hidden)