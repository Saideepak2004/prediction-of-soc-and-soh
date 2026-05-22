import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MinMaxScaler
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings('ignore')

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

def load_data(csv_path):
    df = pd.read_csv(csv_path)
    capacity = df['Capacity'].iloc[0]
    return df, capacity

def compute_coulomb_counting_soc(df, capacity):
    soc_all = []
    for cycle_id, group in df.groupby('Cycle'):
        group = group.sort_values('Time').reset_index(drop=True)
        t = group['Time'].values
        curr = group['Current'].values
        soc = [1.0]
        for i in range(1, len(t)):
            dt_step = t[i] - t[i - 1]
            dsoc = (np.abs(curr[i]) * dt_step) / (capacity * 3600)
            soc.append(soc[-1] - dsoc)
        soc_all.extend(soc)
    df['SOC_CC'] = np.clip(soc_all, 0, 1)
    return df

class SeqDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y)
    def __len__(self):
        return len(self.y)
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

def create_sequences(df, seq_len=20):
    features = ['Voltage', 'Current', 'Temperature']
    scaler_X = MinMaxScaler()
    scaler_y = MinMaxScaler()
    all_X = df[features].values
    all_y = df[['SOC_CC']].values
    scaler_X.fit(all_X)
    scaler_y.fit(all_y)
    X_scaled = scaler_X.transform(all_X)
    y_scaled = scaler_y.transform(all_y).flatten()
    
    sequences_X, sequences_y, cycle_ids = [], [], []
    for cycle_id, group in df.groupby('Cycle'):
        idx = group.index.values
        xs = X_scaled[idx]
        ys = y_scaled[idx]
        for i in range(len(xs) - seq_len):
            sequences_X.append(xs[i:i + seq_len])
            sequences_y.append(ys[i + seq_len])
            cycle_ids.append(cycle_id)
            
    return (np.array(sequences_X), np.array(sequences_y), np.array(cycle_ids), scaler_X, scaler_y)

# ---------------- Models ----------------

class BatteryLSTM(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=2):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=0.0)
        self.fc = nn.Sequential(nn.Linear(hidden_size, 32), nn.ReLU(), nn.Linear(32, 1))
    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out.squeeze(-1)

class BatteryGRU(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=2):
        super().__init__()
        self.gru = nn.GRU(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Sequential(nn.Linear(hidden_size, 32), nn.ReLU(), nn.Linear(32, 1))
    def forward(self, x):
        out, _ = self.gru(x)
        out = self.fc(out[:, -1, :])
        return out.squeeze(-1)

class BatteryRNN(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=2):
        super().__init__()
        self.rnn = nn.RNN(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Sequential(nn.Linear(hidden_size, 32), nn.ReLU(), nn.Linear(32, 1))
    def forward(self, x):
        out, _ = self.rnn(x)
        out = self.fc(out[:, -1, :])
        return out.squeeze(-1)

# ---------------- Training & Evaluation ----------------

def train_model(model, train_loader, val_loader, epochs=30, lr=0.001, model_name="Model"):
    print(f"\nTraining {model_name}...")
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=15, factor=0.5)
    criterion = nn.MSELoss()
    best_val = float('inf')
    best_state = None
    
    for epoch in range(epochs):
        model.train()
        for xb, yb in train_loader:
            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            optimizer.step()
            
        model.eval()
        v_loss = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                pred = model(xb)
                v_loss += criterion(pred, yb).item() * len(yb)
        v_loss /= len(val_loader.dataset)
        scheduler.step(v_loss)
        
        if v_loss < best_val:
            best_val = v_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            
    model.load_state_dict(best_state)
    print(f"{model_name} Training complete. Best Val Loss: {best_val:.6f}")
    return model

def main():
    csv_path = 'battery_full_data1.csv'
    print(f"Loading data from {csv_path}...")
    df, capacity = load_data(csv_path)
    df = compute_coulomb_counting_soc(df, capacity)
    
    SEQ_LEN = 20
    EPOCHS = 150
    BATCH_SIZE = 64
    
    n_cycles = df['Cycle'].nunique()
    train_cycles = int(n_cycles * 0.8)
    print(f"Creating sequences... (Train: {train_cycles} cycles, Test: {n_cycles - train_cycles} cycles)")
    
    X, y, cids, scaler_X, scaler_y = create_sequences(df, SEQ_LEN)
    
    train_mask = cids <= train_cycles
    test_mask = cids > train_cycles
    
    train_dl = DataLoader(SeqDataset(X[train_mask], y[train_mask]), batch_size=BATCH_SIZE, shuffle=True)
    test_dl = DataLoader(SeqDataset(X[test_mask], y[test_mask]), batch_size=BATCH_SIZE)
    
    # Initialize Models
    lstm = BatteryLSTM(3, 128, 2)
    gru = BatteryGRU(3, 128, 2)
    rnn = BatteryRNN(3, 128, 2)
    
    # Train Models
    lstm = train_model(lstm, train_dl, test_dl, epochs=EPOCHS, model_name="LSTM")
    gru = train_model(gru, train_dl, test_dl, epochs=EPOCHS, model_name="GRU")
    rnn = train_model(rnn, train_dl, test_dl, epochs=EPOCHS, model_name="RNN")
    
    # Predict
    def predict(model):
        model.eval()
        preds = []
        with torch.no_grad():
            for xb, _ in test_dl:
                preds.append(model(xb).numpy())
        return scaler_y.inverse_transform(np.concatenate(preds).reshape(-1, 1)).flatten()
        
    print("\nGenerating predictions on Test set...")
    pred_lstm = predict(lstm)
    pred_gru = predict(gru)
    pred_rnn = predict(rnn)
    true_soc = scaler_y.inverse_transform(y[test_mask].reshape(-1, 1)).flatten()
    
    # Metrics (Evaluation Matrix)
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    
    def evaluate_model(true, pred):
        mae = mean_absolute_error(true, pred)
        mse = mean_squared_error(true, pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(true, pred)
        max_err = np.max(np.abs(true - pred))
        return [mae, mse, rmse, r2, max_err]

    metrics_rnn = evaluate_model(true_soc, pred_rnn)
    metrics_gru = evaluate_model(true_soc, pred_gru)
    metrics_lstm = evaluate_model(true_soc, pred_lstm)
    
    metrics_df = pd.DataFrame(
        [metrics_rnn, metrics_gru, metrics_lstm],
        columns=['MAE', 'MSE', 'RMSE', 'R2 Score', 'Max Error'],
        index=['RNN', 'GRU', 'LSTM']
    )
    
    print("\n================ Evaluation Matrix ================")
    print(metrics_df.to_string(float_format=lambda x: f"{x:.5f}"))
    print("===================================================")
    
    matrix_path = 'evaluation_matrix.csv'
    metrics_df.to_csv(matrix_path)
    print(f"Saved evaluation matrix to {matrix_path}")
    
    # Plot Comparison
    fig, axes = plt.subplots(3, 1, figsize=(15, 12), sharex=True)
    n_plot = min(2000, len(true_soc))
    
    # RNN Subplot
    axes[0].plot(true_soc[:n_plot], 'k-', label='True SOC', linewidth=2)
    axes[0].plot(pred_rnn[:n_plot], 'g-.', label='RNN Predicted', alpha=0.8)
    axes[0].set_title("RNN vs True SOC", fontsize=14)
    axes[0].set_ylabel("SOC")
    axes[0].legend(loc="upper right")
    axes[0].grid(True, linestyle='--', alpha=0.6)
    
    # GRU Subplot
    axes[1].plot(true_soc[:n_plot], 'k-', label='True SOC', linewidth=2)
    axes[1].plot(pred_gru[:n_plot], 'b--', label='GRU Predicted', alpha=0.8)
    axes[1].set_title("GRU vs True SOC", fontsize=14)
    axes[1].set_ylabel("SOC")
    axes[1].legend(loc="upper right")
    axes[1].grid(True, linestyle='--', alpha=0.6)
    
    # LSTM Subplot
    axes[2].plot(true_soc[:n_plot], 'k-', label='True SOC', linewidth=2)
    axes[2].plot(pred_lstm[:n_plot], 'r:', label='LSTM Predicted', alpha=0.8, linewidth=2)
    axes[2].set_title("LSTM vs True SOC", fontsize=14)
    axes[2].set_xlabel("Test Sample Index", fontsize=12)
    axes[2].set_ylabel("SOC")
    axes[2].legend(loc="upper right")
    axes[2].grid(True, linestyle='--', alpha=0.6)
    
    plt.tight_layout()
    plot_path = 'rnn_gru_lstm_comparison.png'
    plt.savefig(plot_path, dpi=150)
    print(f"\nSaved comparison plot to {plot_path}")
    
    # Error Plot
    plt.figure(figsize=(15, 5))
    plt.plot((true_soc[:n_plot] - pred_rnn[:n_plot])*100, 'g', alpha=0.5, label='RNN Error (%)')
    plt.plot((true_soc[:n_plot] - pred_gru[:n_plot])*100, 'b', alpha=0.5, label='GRU Error (%)')
    plt.plot((true_soc[:n_plot] - pred_lstm[:n_plot])*100, 'r', alpha=0.7, label='LSTM Error (%)')
    plt.axhline(0, color='k', linestyle='--')
    plt.title("Estimation Errors (%)")
    plt.xlabel("Test Sample Index")
    plt.ylabel("Error (%)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    error_plot_path = 'rnn_gru_lstm_error.png'
    plt.savefig(error_plot_path, dpi=150)
    print(f"Saved error plot to {error_plot_path}")

if __name__ == '__main__':
    main()
