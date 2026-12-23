import math
import os
import time
import numpy as np
import torch
from network import Predictor
from verifier import reference_trajectory


if __name__ == "__main__":
    g = 9.81
    l = 1.0
    theta_0 = math.pi / 2
    omega_0 = -math.pi / 4

    weight = 5.0
    n_zero = 4
    eta_min = 1e-6
    learning_rate = 0.006
    t_max = 5.0
    batch_size = 128
    model_file = "./models/model1.pt"

    device = torch.device("cpu")
    predictor = Predictor(
        g=g,
        l=l,
        theta_0=theta_0,
        omega_0=omega_0,
        weight=weight,
        n_zero=n_zero,
        training_steps=4000,
        eta_min=eta_min,
        learning_rate=learning_rate,
        t_max=t_max,
    ).to(device)

    mode = input("Select mode (train / test / verify): ").strip().lower()
    start = time.perf_counter()

    if mode == "test":
        if not os.path.exists(model_file):
            raise FileNotFoundError(f"No saved model found at {model_file}")
        predictor.load_state_dict(torch.load(model_file, map_location=device, weights_only=True))
        predictor.eval()
        runs = int(input("How many runs do you want to run? "))
        for _ in range(runs):
            predictor.test_loop(batch_size=batch_size, t_max=t_max)
        print(f"total time: {time.perf_counter() - start:.2f}s")

    elif mode == "verify":
        if not os.path.exists(model_file):
            raise FileNotFoundError(f"No saved model found at {model_file}")
        predictor.load_state_dict(torch.load(model_file, map_location=device, weights_only=True))
        predictor.eval()

        t_grid = np.linspace(0.0, t_max, 200, dtype=np.float32)
        theta_true, _ = reference_trajectory(
            t_grid,
            predictor.gravity,
            predictor.length,
            predictor.initial_position,
            predictor.initial_velocity,
        )
        t_in = torch.from_numpy(t_grid).unsqueeze(-1).requires_grad_(True)
        theta_pred = predictor(t_in)
        theta_np = theta_pred.detach().numpy().squeeze(-1)

        mse_theta = np.mean((theta_np - theta_true) ** 2)
        max_err_theta = np.max(np.abs(theta_np - theta_true))
        for idx in [0, len(t_grid) // 4, len(t_grid) // 2, 3 * len(t_grid) // 4, -1]:
            err = theta_np[idx] - theta_true[idx]
            print(f"t={t_grid[idx]:.2f}s | pred={theta_np[idx]:+.3f} | true={theta_true[idx]:+.3f} | err={err:+.3f}")
        print(f"Angle MSE: {mse_theta:.6e} | Max abs error (rad): {max_err_theta:.6f}")
        print(f"total time: {time.perf_counter() - start:.2f}s")

    else:
        runs = int(input("How many runs do you want to run? "))
        if input("Load saved model? (y/n): ").strip().lower() == "y" and os.path.exists(model_file):
            predictor.load_state_dict(torch.load(model_file, map_location=device, weights_only=True))
        try:
            for i in range(runs):
                predictor.train_loop(batch_size=batch_size, t_max=t_max)
                if i % 20 == 19:
                    predictor.test_loop(batch_size=batch_size, t_max=t_max)
                    print(f"lr={predictor.optimizer.param_groups[0]['lr']:.6g}")
        finally:
            out_dir = os.path.dirname(model_file) or "."
            os.makedirs(out_dir, exist_ok=True)
            torch.save(predictor.state_dict(), model_file)
            print(f"total time: {time.perf_counter() - start:.2f}s")