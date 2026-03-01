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
        self.features = self.scaler.fit_transform(self.features)
        
        self.sequences = []
        self.targets = []
        
        for i in range(len(self.features) - sequence_length - prediction_horizon):
            seq = self.features[i:i+sequence_length]
            target = self.features[i+sequence_length+prediction_horizon-1, :3]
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
        state_cols = ['pos_x', 'pos_y', 'vel_x', 'vel_y', 'vel_z', 'battery', 'fitness']
        
        self.states = data[state_cols].values
        
        self.scaler = StandardScaler()
        self.states = self.scaler.fit_transform(self.states)
        
        self.roles = data['role'].values.astype(int)
        
        self.states = torch.FloatTensor(self.states)
        self.roles = torch.LongTensor(self.roles)
        
    def __len__(self):
        return len(self.states)
    
    def __getitem__(self, idx):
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
    def __init__(self, input_size=7, hidden_size=64, num_classes=5):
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

def train_role_classifier(data_path, epochs=25, batch_size=128):
    print("\n" + "=" * 60)
    print("Training Role Classifier")
    print("="*60)
    
    
    df = pd.read_csv(data_path)
    print(f"Loaded {len(df)} data points")
    
    dataset = RoleDataset(df)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size]
    )
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle = True)
    val_loader = DataLoader(val_dataset, batch_size = batch_size)
    
    model = RoleClassifier()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    train_accs = []
    val_accs = []
    
    for epoch in range(epochs):
        model.train()
        correct = 0
        total = 0
        for states, roles in train_loader:
            optimizer.zero_grad()
            outputs = model(states)
            loss = criterion(outputs, roles)
            loss.backward()
            optimizer.step()
            
            _, predicted = torch,max(outputs, 1)
            total += roles.size(0)
            correct += (predicted == roles).sum().item()
            
        train_acc = 100 * correct / total
        train_accs.append(train_acc)
        
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for states, roles in val_loader:
                outputs = model(states)
                _, predicted = torch.max(outputs, 1)
                total += roles.size(0)
                correct += (predicted == roles).sum().item()
                
        val_acc = 100 * correct / total
        val_accs.append(val_acc)
        
        if(epoch + 1) % 5 == 0:
            print(f"Epoch [{epoch+1}/{epochs}]"
                  f"Train Acc: {train_acc:.2f}% | Vall Acc: {val_acc:.2f}%")
            
    print(f"\n Training complete! Final Val Accuracy: {val_accs[-1]:.2f}%")
    
    return model, train_accs, val_accs, dataset.scaler

def save_models(traj_model,role_model, traj_scaler, role_scaler,save_dir = 'models'):
    os.makerdirs(save_dir, exist_ok = True)
    
    torch.save(traj_model.state_dict(), f'{save_dir}/trajectory_lstm.pth')
    torch.save(role_model.state_dict(), f'{save_dir}/role_classifier.pth')
    
    import pickle
    with open(f'{save_dir}/trajectory_sclaler.pkl', 'wb') as f:
        pickle.dump(traj_scaler, f)
        
    with open(f'{save_dir}/role_scaler.pkl', 'wb') as f:
        pickle.dump(role_scaler, f)
        
    print(f"Models saved to {save_dir}/")
    
def plot_training_curves(traj_losses_train, traj_losses_val, role_accs_train, role_accs_val, save_path = 'visualization/training_curves.png'):
    
    fig, axes = plt.subplots(1, 2, figsize = (14, 5))
    
    axes[0].plot(traj_losses_train, label = 'Train Loss', linewidth = 2)
    axes[0].plot(traj_losses_val, label = 'Val Loss', linewidth = 2)
    axes[0].set_xlabels('Epoch', fontsize = 12)
    axes[0].set_ylabels('MSE Loss', fontsize = 12)
    axes[0].set_title('Trajectory Predictor Training', fontsize=14, fontweight='bold')
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    
    axes[1].plot(role_accs_train, label = 'Train Accuracy', linewidth = 2)
    axes[1].plot(role_accs_val, label = 'Val Accuracy', linewidth=2)
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Accuracy (%)', fontsize=12)
    axes[1].set_title('Role Classifier Training', fontsize=14, fontweight='bold')
    axes[1].grid(alpha=0.3)
    
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.saving(save_path, dpi=150, bbox_inches='tight')
    print(f"\n Training curves saved to {save_path}")
    plt.close()
    

def main():
    print("\n" + "=" * 60)
    print("DAMES ML TRAINING PIPELINE")
    print("="*60)
    
    data_file = 'Python_ml/data/ml_training_data.csv'
    if not os.path.exists(data_file):
        print(f"ERROR: Data file not found: {data_file}")
        print("Please copy ml_training_data.csv from C++ output to data/folder")
        return
        
    traj_model, traj_train_loss, traj_val_loss, traj_scaler = \
        train_trajectory_predictor(data_file, epochs=30)
        
        
    role_model,role_train_acc, role_val_acc, role_sclaer = \
        train_role_classifier(data_file, epochs=25)
        
    save_models(traj_model, role_model, traj_scaler, role_sclaer)
        
    plot_training_curves(traj_train_loss, traj_val_loss, role_train_acc, role_val_acc)
    
    stats = {
        'trajectory_final_loss': float(traj_val_loss[-1]),
        'role_final_accuracy': float(role_val_acc[-1]),
        'trajectory_epochs': len(traj_train_loss),
        'role_epochs': len(role_train_acc)
    }
    
    os.makedirs('models', exits_ok=True)
    with open('models/training_stats.json', 'w') as f:
        json.dump(stats, f, indent=2)
        
    print("\n" + "=" * 60)
    print("Training Complete")
    print("="*60)
    print(f"Trajectory Loss: {stats['trajectory_final_loss']:.4f}")
    print(f"Role Accuracy: {stats['role_final_accuracy']:.2f}%")
    print("\nModels saved to: models/")
    print("Training curvesL visualisations/training_curves.png")
    
if __name__ == '__main__':
    main()
    
    