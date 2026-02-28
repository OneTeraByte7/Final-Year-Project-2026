import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import os
import json


class TrajectoryDataset(Dataset):
    def __init__(self, data, sequence_length = 10, prediction_horizon = 5):
        self.sequence_length = sequence_length
        self.prediction_horizon = prediction_horizon
        
        self.features = data[['pos_x', 'pos_y', 'pos_z', 'vel_x', 'vel_y', 'vel_z']].values
        
        self.scalar = StandardScaler()
        self.features = self.scaler.fir_transform(self.features)
        
        self.sequences = []
        self.targets = []
        
        for i in range(len(self.features) - sequence_length - prediction_horizon):
            seq = self.features[i:i+sequence_length]
            target = self.features[i:i+sequence_length+prediction_horizon-1, :3]
            self.sequences.append(seq)
            self.targets.append(target)
            
        self.sequences = np.array(self.sequences, dtype = np.float32)
        self.targets = np.array(self.targets, dtype = np.float32)
        
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        return torch.FloatTensor(self.sequences[idx]), torch.FloatTensor(self.targets[idx])
    
class RoleDataset(Dataset):
    def __init__(self, data):
        state_cols = ['pos_x', 'pos_y', 'vel_x', 'vel_y', 'vel_z', 'battry', 'fitness']
        
        self.states = data[state_cols].values
        
        self.scaler = StandardScaler()
        self.states = self.scaler.fit_transform(self.states)
        
        self.roles = data['role'].values.astype(int)
        
        self.states = torch.FloatTensor(self.states)
        self.roles = torch.LongTensor(self.roles)
        
    def __len__(self):
        return len(self.states)
    
    def __getitem(self, idx):
        return self.states[idx], self.roles[idx]
    
class TrajectoryLSTM(nn.Module):
    def __init__(self, input_size=6, hidden_size=64, num_layers=2, output_size=3):
        super(TrajectoryLSTM, self).__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first = True, dropout=0.2)
        
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, output_size)
        )
        
    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        last_out = lstm_out[:, -1, :]
        prediction = self.fc(last_out)
        return prediction
    
    
class RoleClassifier(nn.Module):
    def __init__(self, input_size=8, hidden_size=64, num_classes=5):
        super(RoleClassifier, self).__init__()
        
        self.network = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_size),
            nn.Dropout(0.3),
            
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.BatchNorm1d(32),
            nn.Dropout(0.2),
            
            nn.Linear(32, num_classes)
        )
        
    def forward(self, x):
        return self.network(x)
    

class CollsisonPredictor(nn.Module):
    def __init__(self, input_size=12):
        super(CollsisonPredictor, self).__init__()
        
        self.network = nn.Sequential(
            nn.Linear(input_size, 32),
            nn.ReLu(),
            
            nn.Linear(32, 16),
            nn.ReLU(),
            
            nn.Linear(16, 1),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        return self.network(x)
    
    