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
        
        self.scaler = StandardScaler()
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
    
    
def train_trajectory_predictor(data_path, epochs=30, batch_size=64):
    
    print("="*60)
    print("Training Trajectory Predictor")
    print("="*60)
    
    df = pd.read_csv(data_path)
    print(f"Loaded {len(df)} data points")
    
    dataset = TrajectoryDataset(df)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size]
    )
    
    train_loader = DataLoader(train_dataset, batch_size = batch_size, shuffle = True)
    val_loader = DataLoader(val_dataset, batch_size = batch_size)
    
    model = TrajectoryLSTM()
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr = 0.001)
    
    train_losses = []
    val_losses = []
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0
        for sequences, targets in train_loader:
            optimizer.zero_grad()
            predictions = model(sequences)
            loss = criterion(predictions, targets)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            
        train_loss /= len(train_loader)
        train_losses.append(train_loss)
        
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for sequences, targets in val_loader:
                predictions = model(sequences)
                loss = criterion(predictions, targets)
                val_loss += loss.item()
                
        val_loss /= len(val_loader)
        val_losses.append(val_loss)
        
        if(epoch + 1) % 5 == 0:
            print(f"Epoch [{epoch+1}/{epochs}]"
                  f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
            
    print(f"\n Training complete! Final Val Loss: {val_losses[-1]:.4f}")
    
    return model, train_losses, val_losses, dataset.scaler