"""
Battery SOC Comparison: Coulomb Counting vs LSTM vs Standalone UKF
=================================================================
- Coulomb Counting: Ground truth SOC (integration of current)
- LSTM: Trained on Coulomb counting SOC labels
- UKF: Independent physics-based estimator (voltage measurement + equivalent circuit model)

All three are compared independently.
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MinMaxScaler
from scipy.interpolate import interp1d
from scipy.signal import savgol_filter
from filterpy.kalman import UnscentedKalmanFilter, MerweScaledSigmaPoints
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# Reproducibility
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

# ============================================================
# 1. DATA LOADING & COULOMB COUNTING (GROUND TRUTH)
# ============================================================

def load_data(csv_path):
    df = pd.read_csv(csv_path)
    print(f"Loaded {csv_path}: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    print(f"Current range: {df['Current'].min():.4f} to {df['Current'].max():.4f}")
    print(f"Voltage range: {df['Voltage'].min():.4f} to {df['Voltage'].max():.4f}")
    print(f"Cycles: {df['Cycle'].nunique()}")

    capacity = df['Capacity'].iloc[0]
    print(f"Capacity: {capacity:.4f} Ah")
    return df, capacity


def compute_coulomb_counting_soc(df, capacity):
    """Compute SOC per cycle using Coulomb counting (ground truth)."""
    soc_all = []
    for cycle_id, group in df.groupby('Cycle'):
        group = group.sort_values('Time').reset_index(drop=True)
        t = group['Time'].values
        curr = group['Current'].values

        # SOC starts at 1.0 (fully charged) each cycle
        soc = [1.0]
        for i in range(1, len(t)):
            dt_step = t[i] - t[i - 1]
            # Use |current| since current is negative during discharge
            dsoc = (np.abs(curr[i]) * dt_step) / (capacity * 3600)
            soc.append(soc[-1] - dsoc)

        soc_all.extend(soc)

    soc_all = np.clip(soc_all, 0, 1)
    df['SOC_CC'] = soc_all
    print(f"Coulomb Counting SOC range: {min(soc_all):.4f} - {max(soc_all):.4f}")
    return df


# ============================================================
# 2. STANDALONE UKF (Physics-Based, uses Voltage measurement)
# ============================================================

def build_ocv_curve(df):
    """Build OCV-SOC lookup curve from data."""
    voltage_all = df['Voltage'].values
    soc_all = df['SOC_CC'].values

    df_ocv = pd.DataFrame({'SOC': np.round(soc_all, 3), 'OCV': voltage_all})
    df_ocv = df_ocv.groupby('SOC')['OCV'].mean().reset_index().sort_values('SOC')
    df_ocv = df_ocv.dropna()

    ocv_raw = df_ocv['OCV'].values
    soc_pts = df_ocv['SOC'].values

    # Smooth for plotting
    win = min(51, len(ocv_raw) // 2 * 2 - 1)
    ocv_smooth = savgol_filter(ocv_raw, window_length=win, polyorder=3)

    # Interpolation function (raw for accuracy)
    ocv_func = interp1d(soc_pts, ocv_raw, kind='linear',
                        bounds_error=False,
                        fill_value=(ocv_raw[0], ocv_raw[-1]))

    print(f"OCV-SOC curve: {len(df_ocv)} points, SOC range [{soc_pts.min():.4f}, {soc_pts.max():.4f}]")
    return ocv_func, soc_pts, ocv_raw, ocv_smooth


def run_standalone_ukf(df, capacity, ocv_func):
    """
    Run standalone UKF per cycle.
    State: [SOC, V_rc]
    Measurement: Terminal voltage
    This is independent of Coulomb counting SOC — it only uses
    the Coulomb counting EQUATION inside the process model.
    """
    # Battery equivalent circuit parameters
    R0 = 0.05   # internal resistance (ohms)
    R1 = 0.02   # RC pair resistance
    C1 = 1000   # RC pair capacitance

    def fx(x, dt_step, I=0.0):
        soc, vrc = x
        # Coulomb counting equation (process model)
        soc = soc - (np.abs(I) * dt_step) / (capacity * 3600)
        soc = np.clip(soc, 0.0, 1.0)
        # RC pair dynamics
        tau = R1 * C1
        exp_term = np.exp(-dt_step / tau)
        vrc = vrc * exp_term + np.abs(I) * R1 * (1 - exp_term)
        return np.array([soc, vrc])

    def hx(x, I=0.0):
        soc, vrc = x
        soc_clamped = np.clip(soc, 0.0, 1.0)
        v_ocv = float(ocv_func(soc_clamped))
        if not np.isfinite(v_ocv):
            v_ocv = 3.5
        # Terminal voltage = OCV - |I|*R0 - Vrc
        return np.array([v_ocv - np.abs(I) * R0 - vrc])

    soc_ukf_all = []

    for cycle_id, group in df.groupby('Cycle'):
        group = group.sort_values('Time').reset_index(drop=True)
        t = group['Time'].values
        v = group['Voltage'].values
        curr = group['Current'].values

        # Initialize UKF for this cycle
        points = MerweScaledSigmaPoints(n=2, alpha=0.1, beta=2., kappa=0)
        ukf = UnscentedKalmanFilter(dim_x=2, dim_z=1,
                                    fx=fx, hx=hx,
                                    dt=18.0, points=points)

        ukf.x = np.array([1.0, 0.0])   # start fully charged
        ukf.P = np.diag([0.01, 0.001])
        ukf.Q = np.diag([1e-5, 1e-5])  # process noise
        ukf.R = np.array([[0.01]])      # measurement noise

        cycle_soc = []
        for k in range(len(v)):
            I_k = curr[k]
            V_k = v[k]

            if k == 0:
                dt_step = t[1] - t[0] if len(t) > 1 else 18.0
            else:
                dt_step = t[k] - t[k - 1]

            ukf.predict(dt=dt_step, I=I_k)
            ukf.update(np.array([V_k]), I=I_k)
            cycle_soc.append(np.clip(ukf.x[0], 0.0, 1.0))

        soc_ukf_all.extend(cycle_soc)

    return np.array(soc_ukf_all)


# ============================================================
# 3. LSTM MODEL (Data-Driven, trained on Coulomb Counting SOC)
# ============================================================

class SeqDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y)
    def __len__(self):
        return len(self.y)
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class BatteryLSTM(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers,
                            batch_first=True,
                            dropout=dropout if num_layers > 1 else 0.0)
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out.squeeze(-1)


def create_sequences(df, seq_len=20):
    """Create input sequences for LSTM training."""
    features = ['Voltage', 'Current', 'Temperature']
    scaler_X = MinMaxScaler()
    scaler_y = MinMaxScaler()

    all_X = df[features].values
    all_y = df[['SOC_CC']].values  # trained on Coulomb counting SOC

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

    return (np.array(sequences_X), np.array(sequences_y),
            np.array(cycle_ids), scaler_X, scaler_y)


def train_lstm(model, train_loader, val_loader, epochs=100, lr=0.001, patience=15):
    """Train LSTM with early stopping."""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=8, factor=0.5)
    criterion = nn.MSELoss()

    best_val = float('inf')
    best_state = None
    patience_counter = 0
    train_losses, val_losses = [], []

    for epoch in range(epochs):
        model.train()
        t_loss = 0
        for xb, yb in train_loader:
            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            t_loss += loss.item() * len(yb)
        t_loss /= len(train_loader.dataset)
        train_losses.append(t_loss)

        model.eval()
        v_loss = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                pred = model(xb)
                v_loss += criterion(pred, yb).item() * len(yb)
        v_loss /= len(val_loader.dataset)
        val_losses.append(v_loss)
        scheduler.step(v_loss)

        if v_loss < best_val:
            best_val = v_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1

        if (epoch + 1) % 20 == 0:
            print(f"  Epoch {epoch+1}/{epochs}  Train: {t_loss:.6f}  Val: {v_loss:.6f}")

        if patience_counter >= patience:
            print(f"  Early stopping at epoch {epoch+1}")
            break

    model.load_state_dict(best_state)
    return train_losses, val_losses


# ============================================================
# 4. METRICS
# ============================================================

def calc_metrics(true, pred, label=""):
    rmse = np.sqrt(np.mean((true - pred) ** 2))
    mae = np.mean(np.abs(true - pred))
    ss_res = np.sum((true - pred) ** 2)
    ss_tot = np.sum((true - np.mean(true)) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0
    mape = np.mean(np.abs((true - pred) / (true + 1e-8))) * 100
    print(f"  {label:30s}  RMSE={rmse:.6f}  MAE={mae:.6f}  R²={r2:.4f}  MAPE={mape:.2f}%")
    return rmse, mae, r2, mape


# ============================================================
# 5. MAIN — Compare All Three Methods
# ============================================================

def main():
    csv_path = 'battery_full_data1.csv'
    SEQ_LEN = 20
    EPOCHS = 100
    BATCH_SIZE = 64

    print("=" * 65)
    print("  SOC Comparison: Coulomb Counting vs LSTM vs Standalone UKF")
    print("=" * 65)

    # --- Step 1: Load data & compute Coulomb counting SOC ---
    print("\n[STEP 1] Loading data & computing Coulomb counting SOC...")
    df, capacity = load_data(csv_path)
    df = compute_coulomb_counting_soc(df, capacity)

    n_cycles = df['Cycle'].nunique()
    train_cycles = int(n_cycles * 0.8)
    test_cycles_start = train_cycles + 1
    print(f"\nTrain: cycles 1-{train_cycles} | Test: cycles {test_cycles_start}-{n_cycles}")

    # --- Step 2: Run standalone UKF ---
    print("\n[STEP 2] Building OCV curve & running standalone UKF...")
    ocv_func, soc_pts, ocv_raw, ocv_smooth = build_ocv_curve(df)
    soc_ukf = run_standalone_ukf(df, capacity, ocv_func)
    df['SOC_UKF'] = soc_ukf
    print(f"UKF SOC range: {soc_ukf.min():.4f} - {soc_ukf.max():.4f}")

    # --- Step 3: Train LSTM ---
    print("\n[STEP 3] Creating sequences & training LSTM...")
    X, y, cids, scaler_X, scaler_y = create_sequences(df, SEQ_LEN)

    train_mask = cids <= train_cycles
    test_mask = cids > train_cycles

    train_ds = SeqDataset(X[train_mask], y[train_mask])
    test_ds = SeqDataset(X[test_mask], y[test_mask])
    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    test_dl = DataLoader(test_ds, batch_size=BATCH_SIZE)

    print(f"Train sequences: {train_mask.sum()}, Test sequences: {test_mask.sum()}")

    model = BatteryLSTM(input_size=3, hidden_size=64, num_layers=2)
    print(f"LSTM params: {sum(p.numel() for p in model.parameters()):,}")

    train_losses, val_losses = train_lstm(model, train_dl, test_dl, epochs=EPOCHS)

    # --- Step 4: Get LSTM predictions on test set ---
    print("\n[STEP 4] Getting LSTM predictions on test set...")
    model.eval()
    preds_scaled, true_scaled = [], []
    with torch.no_grad():
        for xb, yb in test_dl:
            preds_scaled.append(model(xb).numpy())
            true_scaled.append(yb.numpy())

    preds_scaled = np.concatenate(preds_scaled)
    true_scaled = np.concatenate(true_scaled)

    soc_lstm_test = scaler_y.inverse_transform(preds_scaled.reshape(-1, 1)).flatten()
    soc_cc_test = scaler_y.inverse_transform(true_scaled.reshape(-1, 1)).flatten()

    # --- Step 5: Extract UKF SOC for the same test samples ---
    print("\n[STEP 5] Aligning UKF SOC with test samples...")
    test_df = df[df['Cycle'] > train_cycles].copy()
    soc_ukf_test_list = []
    for cycle_id, group in test_df.groupby('Cycle'):
        group = group.sort_values('Time').reset_index(drop=True)
        # Skip first SEQ_LEN samples (same as LSTM sequencing)
        ukf_vals = group['SOC_UKF'].values[SEQ_LEN:]
        soc_ukf_test_list.append(ukf_vals)

    soc_ukf_test = np.concatenate(soc_ukf_test_list)

    # Ensure all arrays are same length
    min_len = min(len(soc_cc_test), len(soc_lstm_test), len(soc_ukf_test))
    soc_cc_test = soc_cc_test[:min_len]
    soc_lstm_test = soc_lstm_test[:min_len]
    soc_ukf_test = soc_ukf_test[:min_len]

    print(f"Test samples aligned: {min_len}")

    # --- Step 6: Metrics ---
    print("\n" + "=" * 65)
    print("  METRICS ON TEST SET (vs Coulomb Counting Ground Truth)")
    print("=" * 65)
    rmse_lstm, mae_lstm, r2_lstm, mape_lstm = calc_metrics(soc_cc_test, soc_lstm_test, "LSTM")
    rmse_ukf, mae_ukf, r2_ukf, mape_ukf = calc_metrics(soc_cc_test, soc_ukf_test, "Standalone UKF")

    print("\n" + "="*56)
    print("                 EVALUATION MATRIX")
    print("="*56)
    print(f"{'Metric':<10} | {'LSTM':<18} | {'Standalone UKF':<18}")
    print("-" * 56)
    print(f"{'RMSE':<10} | {rmse_lstm:<18.4f} | {rmse_ukf:<18.4f}")
    print(f"{'MAE':<10} | {mae_lstm:<18.4f} | {mae_ukf:<18.4f}")
    print(f"{'R-squared':<10} | {r2_lstm:<18.4f} | {r2_ukf:<18.4f}")
    print(f"{'MAPE (%)':<10} | {mape_lstm:<18.4f} | {mape_ukf:<18.4f}")
    print("="*56 + "\n")

    # --- Step 7: Plots ---
    print("\n[STEP 7] Generating comparison plots...")

    fig, axes = plt.subplots(3, 2, figsize=(18, 16))
    fig.suptitle('SOC Estimation Comparison: Coulomb Counting vs LSTM vs Standalone UKF',
                 fontsize=15, fontweight='bold', y=0.98)

    # --- Plot 1: Full test set comparison ---
    ax = axes[0, 0]
    n_show = min(2000, min_len)
    ax.plot(soc_cc_test[:n_show], 'b-', alpha=0.8, linewidth=1.2, label='Coulomb Counting (Ground Truth)')
    ax.plot(soc_lstm_test[:n_show], 'r--', alpha=0.7, linewidth=1, label='LSTM')
    ax.plot(soc_ukf_test[:n_show], 'g-.', alpha=0.7, linewidth=1, label='Standalone UKF')
    ax.set_title('SOC Comparison (Test Cycles)', fontsize=12)
    ax.set_xlabel('Sample Index')
    ax.set_ylabel('SOC')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # --- Plot 2: Zoomed into one cycle ---
    ax = axes[0, 1]
    # Get first test cycle length
    first_test_cycle = sorted(test_df['Cycle'].unique())[0]
    first_cycle_len = len(test_df[test_df['Cycle'] == first_test_cycle]) - SEQ_LEN
    n_zoom = min(first_cycle_len, min_len)
    ax.plot(soc_cc_test[:n_zoom], 'b-', linewidth=2, label='Coulomb Counting')
    ax.plot(soc_lstm_test[:n_zoom], 'r--', linewidth=1.5, label='LSTM')
    ax.plot(soc_ukf_test[:n_zoom], 'g-.', linewidth=1.5, label='Standalone UKF')
    ax.set_title(f'SOC Comparison (Cycle {first_test_cycle} — Zoomed)', fontsize=12)
    ax.set_xlabel('Sample Index')
    ax.set_ylabel('SOC')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # --- Plot 3: Error over time (LSTM) ---
    ax = axes[1, 0]
    err_lstm = soc_cc_test - soc_lstm_test
    err_ukf = soc_cc_test - soc_ukf_test
    ax.plot(err_lstm[:n_show], 'r-', alpha=0.6, linewidth=0.8, label=f'LSTM Error (MAE={mae_lstm:.4f})')
    ax.axhline(y=0, color='k', linestyle='-', linewidth=0.5)
    ax.fill_between(range(n_show), err_lstm[:n_show], alpha=0.2, color='red')
    ax.set_title('LSTM Prediction Error Over Time', fontsize=12)
    ax.set_xlabel('Sample Index')
    ax.set_ylabel('Error (True - Predicted)')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # --- Plot 4: Error over time (UKF) ---
    ax = axes[1, 1]
    ax.plot(err_ukf[:n_show], 'g-', alpha=0.6, linewidth=0.8, label=f'UKF Error (MAE={mae_ukf:.4f})')
    ax.axhline(y=0, color='k', linestyle='-', linewidth=0.5)
    ax.fill_between(range(n_show), err_ukf[:n_show], alpha=0.2, color='green')
    ax.set_title('Standalone UKF Prediction Error Over Time', fontsize=12)
    ax.set_xlabel('Sample Index')
    ax.set_ylabel('Error (True - Predicted)')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # --- Plot 5: Error distribution comparison ---
    ax = axes[2, 0]
    ax.hist(err_lstm, bins=60, alpha=0.5, color='red', label=f'LSTM (RMSE={rmse_lstm:.4f})', density=True)
    ax.hist(err_ukf, bins=60, alpha=0.5, color='green', label=f'UKF (RMSE={rmse_ukf:.4f})', density=True)
    ax.axvline(x=0, color='k', linestyle='--', linewidth=1)
    ax.set_title('Error Distribution: LSTM vs UKF', fontsize=12)
    ax.set_xlabel('Error')
    ax.set_ylabel('Density')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # --- Plot 6: Metrics bar chart ---
    ax = axes[2, 1]
    metrics_labels = ['RMSE', 'MAE', 'R²']
    lstm_vals = [rmse_lstm, mae_lstm, r2_lstm]
    ukf_vals = [rmse_ukf, mae_ukf, r2_ukf]
    x_pos = np.arange(len(metrics_labels))
    width = 0.35
    bars1 = ax.bar(x_pos - width/2, lstm_vals, width, color='red', alpha=0.7, label='LSTM')
    bars2 = ax.bar(x_pos + width/2, ukf_vals, width, color='green', alpha=0.7, label='Standalone UKF')
    ax.set_xticks(x_pos)
    ax.set_xticklabels(metrics_labels, fontsize=11)
    ax.set_title('Metrics Comparison: LSTM vs UKF', fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis='y')

    # Add value labels on bars
    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height(),
                f'{bar.get_height():.4f}', ha='center', va='bottom', fontsize=8)
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height(),
                f'{bar.get_height():.4f}', ha='center', va='bottom', fontsize=8)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plot_path = 'lstm_vs_ukf_comparison.png'
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    print(f"Saved plot: {plot_path}")
    plt.close()

    # --- Step 8: Export to Excel ---
    print("\n[STEP 8] Exporting results to Excel...")
    results = pd.DataFrame({
        'True_SOC_CoulombCounting': soc_cc_test,
        'LSTM_SOC': soc_lstm_test,
        'UKF_SOC': soc_ukf_test,
        'Error_LSTM': err_lstm,
        'Error_UKF': err_ukf,
        'AbsError_LSTM': np.abs(err_lstm),
        'AbsError_UKF': np.abs(err_ukf)
    })

    metrics_summary = pd.DataFrame({
        'Method': ['LSTM', 'Standalone UKF'],
        'RMSE': [rmse_lstm, rmse_ukf],
        'MAE': [mae_lstm, mae_ukf],
        'R²': [r2_lstm, r2_ukf],
        'MAPE (%)': [mape_lstm, mape_ukf]
    })

    excel_path = 'lstm_vs_ukf_comparison.xlsx'
    with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
        results.to_excel(writer, sheet_name='Predictions', index=False)
        metrics_summary.to_excel(writer, sheet_name='Metrics_Summary', index=False)
    print(f"Saved results: {excel_path}")

    # --- Final Summary ---
    print("\n" + "=" * 65)
    print("  FINAL SUMMARY")
    print("=" * 65)
    print(f"\n  {'Method':<25s} {'RMSE':>10s} {'MAE':>10s} {'R²':>10s} {'MAPE':>10s}")
    print(f"  {'-'*65}")
    print(f"  {'LSTM':<25s} {rmse_lstm:>10.6f} {mae_lstm:>10.6f} {r2_lstm:>10.4f} {mape_lstm:>9.2f}%")
    print(f"  {'Standalone UKF':<25s} {rmse_ukf:>10.6f} {mae_ukf:>10.6f} {r2_ukf:>10.4f} {mape_ukf:>9.2f}%")
    print(f"\n  Winner: ", end="")
    if rmse_lstm < rmse_ukf:
        print("LSTM has lower RMSE ✓")
    elif rmse_ukf < rmse_lstm:
        print("Standalone UKF has lower RMSE ✓")
    else:
        print("Tie!")

    print("\nDone!")


if __name__ == '__main__':
    main()
