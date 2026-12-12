#choose the best parameters for efficient model training
import random
import torch
import math
from main import Predictor


def tune_hyperparameters(starting_conditions, t_max: float = 5.0, trials: int = 20, steps_per_trial: int = 500):
    candidates_lr = [1e-3, 3e-4, 5e-4, 1e-4] #learning rates
    candidates_bs = [32, 64, 128, 256, 512] #candidate batch sizes
    candidates_ic_w = [5.0, 10.0, 20.0, 50.0] #weights for the initial condition

    g, l, theta_0, omega_0 = starting_conditions

    best_score = float("inf")
    best_cfg = None

    for _ in range(trials):
        lr = random.choice(candidates_lr)
        bs = random.choice(candidates_bs)
        ic_w = random.choice(candidates_ic_w)

        model = Predictor(g=g, l=l, theta_0=theta_0, omega_0=omega_0, weight=ic_w, n_zero=bs//16, training_steps=steps_per_trial, learning_rate=lr)

        for _ in range(steps_per_trial):
            model.train_loop(batch_size=bs, t_max=t_max)

        # Evaluate on a fixed validation batch (including t=0)
        torch.manual_seed(42)
        val_t = torch.linspace(0.0, t_max, 128, dtype=torch.float32).unsqueeze(-1).requires_grad_(True)
        val_pred = model(val_t)
        val_loss = model.calculate_loss(val_t, val_pred).item()

        print(f"Trial lr={lr}, bs={bs}, ic_w={ic_w} -> val_loss={val_loss:.6f}")
        if val_loss < best_score:
            best_score = val_loss
            best_cfg = {"lr": lr, "batch_size": bs, "ic_weight": ic_w}

    print(f"Best config: {best_cfg} (val_loss={best_score:.6f})")
    return best_cfg

if __name__ == "__main__":
    T_MAX = 5
    trials = 20
    device = torch.device("cpu")
    starting_conditions = [
        # Baseline (current reference: g=9.81, L=1m, theta0=pi/2, omega0=0)
        (9.81, 1.0, math.pi / 2, 0.0),

        # Small-angle near-linear regime
        (9.81, 1.0, 0.25, 0.0),
        (9.81, 1.0, -0.40, 0.5),

        # Large-angle nonlinear swings
        (9.81, 1.0, 2.0, 0.0),
        (9.81, 1.0, -2.2, -0.8),

        # Non-zero initial push (higher energy / faster angular speed at t=0)
        (9.81, 1.0, 0.0, 2.5),
        (9.81, 1.0, math.pi / 3, -1.8),

        # Different pendulum lengths (changes natural period 2*pi*sqrt(L/g))
        (9.81, 0.4, math.pi / 2, 0.0),  # shorter -> faster oscillation
        (9.81, 2.5, math.pi / 2, 0.0),  # longer -> slower oscillation

        # Different gravity (e.g., Moon ~1.62 m/s^2, Mars ~3.72 m/s^2)
        (1.62, 1.0, math.pi / 2, 0.0),
        (3.72, 1.0, 1.2, 0.6),
    ]
    for condition in starting_conditions:
        g, l, theta_0, omega_0 = condition
        print(f"testing the models for gravity {g}, length {l}, theta_0={theta_0}, omega_0={omega_0}")
        tune_hyperparameters(condition, T_MAX, trials, steps_per_trial=500)

