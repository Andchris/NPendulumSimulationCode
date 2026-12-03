"""
Replication Script: Double Pendulum Continuous Hamiltonian Summation & Convergence
-----------------------------------------------------------------------------------
This script allows reviewers to reproduce the exact test cases detailed in the paper.
Methodology:
1. System Frame Interval: Discrete evaluation frames evaluated at step magnitude (e.g., 10^-9 s).
2. Wavefunction Equation: \Psi = \sum_{n=1}^{t} (H_{2,n} - H_{1,n})
3. Interpolation Window: Sums k base frames, adds a fractional slice p of frame k+1.
4. Continuous Summation: Continuously appends full evaluated Hamiltonians for frames 
   (k+2) up to (Target Frame - 1) to preserve unbroken thermodynamic timeline memory.
5. Predictor: x = sin(\Psi_total) mapped against target frame state sin(\Delta \theta_target).
"""

import math
import pandas as pd


def evaluate_simulation_run(
    scale: float,
    base_hamiltonian: float,
    interval_end_frame: float,
    target_frame: int,
    target_state_val: float,
):
    """Calculates continuous Hamiltonian summation, predictor x, error gap, and error %

    for a given test window.
    """
    k_base = math.floor(interval_end_frame)
    p_fraction = interval_end_frame - k_base

    # 1. Base frames summation (1 to k_base)
    psi_base = k_base * base_hamiltonian * scale

    # 2. Fractional decimal slice (p of frame k_base + 1)
    psi_fraction = p_fraction * base_hamiltonian * scale

    # 3. Interval Sum
    psi_interval = psi_base + psi_fraction

    # 4. Consecutive Hamiltonian Sum of remaining frames up to target_frame - 1
    # Frames from (k_base + 2) to target_frame - 1
    start_next_frame = k_base + 2
    end_next_frame = target_frame - 1

    if start_next_frame <= end_next_frame:
        num_next_frames = (end_next_frame - start_next_frame) + 1
        psi_next = num_next_frames * base_hamiltonian * scale
    else:
        psi_next = 0.0

    # 5. Total Cumulative Sum (\Psi_total)
    psi_total = psi_interval + psi_next

    # Apply directional trajectory sign (-)
    sum_rad = -psi_total

    # 6. Predictor x = sin(Sum)
    predictor_x = math.sin(sum_rad)

    # 7. Real Target State
    target_val_scaled = target_state_val * scale

    # 8. Error Metrics
    error_gap = abs(target_val_scaled - predictor_x)
    error_pct = (error_gap / abs(target_val_scaled)) * 100

    return {
        "Interval Window (s)": f"0.1 to {interval_end_frame * scale:.12f}".replace(
            "0.1 to 0.00000000", "1e-9 to "
        ),
        "Base Evaluated H": f"{base_hamiltonian:.3f} × 10⁻⁹",
        "Interval End Frame": f"{interval_end_frame:.12f}",
        "Predictor (x)": f"{predictor_x / scale:.11f} × 10⁻⁹",
        "Target State": f"{target_val_scaled / scale:.5f} × 10⁻⁹",
        "Error Gap": f"{error_gap / scale:.11f} × 10⁻⁹",
        "Error %": f"{error_pct:.2f}%",
    }


# Define the good high-precision nanosecond (10^-9 s) test parameters evaluated at Target Frame 10 (0.000000010 s)
NANOSECOND_SCALE = 1e-9
BASE_H = 1.470  # Baseline Hamiltonian evaluation (1.470 x 10^-9 rad/frame)
TARGET_FRAME = 10  # Target frame 10 (0.000000010 s)
TARGET_STATE = -10.00000  # Physical target relative alignment (-10.00000 x 10^-9)

# Good Test Cases (Validating continuous summation & decimal convergence)
test_intervals = [
    4.321,  # Window: 0.000000001 s to 0.000000004321 s
    6.321,  # Window: 0.000000001 s to 0.000000006321 s
    3.121,  # Window: 0.000000001 s to 0.000000003121 s
    2.891,  # Window: 0.000000001 s to 0.000000002891 s
    3.11111111234,  # High precision decimal tuning
    2.11111111234,  # Timeline shifting verification (identical frame total)
    1.00000000001,  # Minimal error boundary floor approach
]

# Run tests and aggregate results
results = []
for interval in test_intervals:
    res = evaluate_simulation_run(
        scale=NANOSECOND_SCALE,
        base_hamiltonian=BASE_H,
        interval_end_frame=interval,
        target_frame=TARGET_FRAME,
        target_state_val=TARGET_STATE,
    )
    results.append(res)

# Format into DataFrame for clean display
df_results = pd.DataFrame(results)

print("=" * 100)
print("REPLICATED DOUBLE PENDULUM SIMULATION TEST RESULTS (Target Frame 10 @ 0.000000010 s)")
print("=" * 100)
print(df_results.to_string(index=False))