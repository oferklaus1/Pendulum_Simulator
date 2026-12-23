import argparse
import json
import math
import os
import sys
import time
import torch
from network import Predictor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="On-demand PINN pendulum background worker")
    parser.add_argument("--gravity", type=float, default=9.81)
    parser.add_argument("--length", type=float, default=1.0)
    parser.add_argument("--theta0", type=float, default=math.pi / 2)
    parser.add_argument("--omega0", type=float, default=0.0)
    parser.add_argument("--t-max", type=float, default=5.0)
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--ic-weight", type=float, default=5.0)
    parser.add_argument("--samples", type=int, default=250)
    parser.add_argument("--threads", type=int, default=0, help="0 leaves PyTorch default")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=str, required=True, help="Output JSON path")
    return parser.parse_args()


def write_json_atomic(path: str, payload: dict) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    tmp_path = f"{path}.{os.getpid()}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp_path, path)


def main() -> int:
    args = parse_args()
    start_time = time.perf_counter()

    if args.threads > 0:
        torch.set_num_threads(args.threads)

    torch.manual_seed(args.seed)
    device = torch.device("cpu")

    model = Predictor(
        g=args.gravity,
        l=args.length,
        theta_0=args.theta0,
        omega_0=args.omega0,
        weight=args.ic_weight,
        n_zero=max(1, args.batch_size // 16),
        training_steps=args.steps,
        learning_rate=args.lr,
        t_max=args.t_max,
    ).to(device)

    log_every = max(1, args.steps // 10)
    for step in range(args.steps):
        model.train_loop(batch_size=args.batch_size, t_max=args.t_max)
        if (step + 1) % log_every == 0 or step == 0:
            print(f"step {step + 1}/{args.steps}", flush=True)

    model.eval()
    times = torch.linspace(0.0, args.t_max, args.samples, dtype=torch.float32, device=device).unsqueeze(-1)
    with torch.no_grad():
        theta_pred = model(times).squeeze(-1).cpu().tolist()

    elapsed_sec = time.perf_counter() - start_time
    result = {
        "status": "ok",
        "elapsed_sec": elapsed_sec,
        "params": {
            "gravity": args.gravity,
            "length": args.length,
            "theta0": args.theta0,
            "omega0": args.omega0,
            "t_max": args.t_max,
            "steps": args.steps,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "ic_weight": args.ic_weight,
        },
        "t": times.squeeze(-1).cpu().tolist(),
        "theta": theta_pred,
    }

    write_json_atomic(args.output, result)
    print(json.dumps({"status": "ok", "elapsed_sec": elapsed_sec, "output": args.output}))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(json.dumps({"status": "error", "message": str(exc)}), file=sys.stderr)
        sys.exit(1)