import json
import math
import os
import random
import time
import torch
from network import Predictor


def tune_hyperparameters(
    starting_conditions: list[tuple[float, float, float, float]],
    t_max: float = 5.0,
    trials: int = 10,
    steps_per_trial: int = 1500,
    save_address: str = "./documentation/tuner_output.json",
) -> None:
    """Run random hyperparameter search and append best results per condition."""
    candidates_lr = [5e-4]
    candidates_bs = [128]
    candidates_ic_w = [5.0, 7.0, 10.0]

    torch.manual_seed(42)
    random.seed(42)

    for condition in starting_conditions:
        abs_start = start = time.perf_counter()
        g, l, theta_0, omega_0 = condition
        print(f"tuning g={g}, l={l}, theta_0={theta_0}, omega_0={omega_0}")

        best_score = float("inf")
        best_cfg = None
        val_t = torch.linspace(0.0, t_max, 128, dtype=torch.float32).unsqueeze(-1).requires_grad_(True)

        for _ in range(trials):
            lr = random.choice(candidates_lr)
            bs = random.choice(candidates_bs)
            ic_w = random.choice(candidates_ic_w)

            model = Predictor(
                g=g,
                l=l,
                theta_0=theta_0,
                omega_0=omega_0,
                weight=ic_w,
                n_zero=max(1, bs // 16),
                training_steps=steps_per_trial,
                learning_rate=lr,
                t_max=t_max,
            )

            for _ in range(steps_per_trial):
                model.train_loop(batch_size=bs, t_max=t_max)

            model.eval()
            val_pred = model(val_t)
            model.compute_derivatives(val_t, val_pred)
            init_loss = model.initial_loss(val_t, val_pred)
            inc_loss = model.incremental_loss(val_t, val_pred)
            val_loss = (init_loss + inc_loss).item()
            end = time.perf_counter()

            print(
                f"trial lr={lr}, bs={bs}, ic_w={ic_w} -> "
                f"init_loss={init_loss.item():.6f}, val_loss={val_loss:.6f}, elapsed={end - start:.2f}s"
            )

            if val_loss < best_score:
                best_score = val_loss
                best_cfg = {
                    "lr": lr,
                    "batch_size": bs,
                    "ic_weight": ic_w,
                    "time_required": end - start,
                }
                record = {
                    "gravity": g,
                    "length": l,
                    "theta_0": theta_0,
                    "omega_0": omega_0,
                    "best_cfg": best_cfg,
                    "score": best_score,
                }

                out_dir = os.path.dirname(save_address) or "."
                os.makedirs(out_dir, exist_ok=True)

                existing = []
                if os.path.exists(save_address):
                    with open(save_address, "r", encoding="utf-8") as f:
                        content = f.read().strip()
                        if content:
                            existing = json.loads(content)

                existing.append(record)
                with open(save_address, "w", encoding="utf-8") as f:
                    json.dump(existing, f, indent=4)

            start = end

        final_end = time.perf_counter()
        print(
            f"best config: {best_cfg} (val_loss={best_score:.6f}), "
            f"total elapsed={final_end - abs_start:.2f}s"
        )


if __name__ == "__main__":
    t_max = 5.0
    trials = 8
    output_path = "./documentation/tuner_output.json"
    conditions = [
        (9.81, 1.0, math.pi / 2, 0.0),
        (9.81, 1.0, 2.0, 0.0),
        (9.81, 1.0, 0.0, 2.5),
    ]
    tune_hyperparameters(conditions, t_max=t_max, trials=trials, steps_per_trial=4000, save_address=output_path)