import math
import torch
from torch import nn


class Predictor(nn.Module):
    """Physics-Informed Neural Network for the ideal pendulum ODE."""

    def __init__(
        self,
        g: float = 9.81,
        l: float = 1.0,
        theta_0: float = math.pi / 2,
        omega_0: float = 0.0,
        weight: float = 20.0,
        n_zero: int = 8,
        training_steps: int = 4000,
        eta_min: float = 1e-4,
        learning_rate: float = 1e-3,
        t_max: float = 5.0,
    ):
        super().__init__()
        self.flatten = nn.Flatten()
        # Tanh is used so second-order autograd derivatives remain non-zero.
        self.linear_tanh_stack = nn.Sequential(
            nn.Linear(1, 512),
            nn.Tanh(),
            nn.Linear(512, 512),
            nn.Tanh(),
            nn.Linear(512, 1),
        )
        self.learning_rate = learning_rate
        self.optimizer = torch.optim.Adam(self.parameters(), lr=self.learning_rate)
        self.gravity = g
        self.length = l
        self.initial_position = theta_0
        self.initial_velocity = omega_0
        self.ic_weight = weight
        self.n_zero = n_zero
        self.t_max = t_max
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=training_steps,
            eta_min=eta_min,
        )
        self.velocity_tensor = None
        self.acceleration_tensor = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.flatten(x)
        tau = x / self.t_max
        return self.linear_tanh_stack(tau)

    def compute_derivatives(self, time_tensor: torch.Tensor, prediction_tensor: torch.Tensor) -> None:
        self.velocity_tensor = torch.autograd.grad(
            prediction_tensor,
            time_tensor,
            grad_outputs=torch.ones_like(prediction_tensor),
            create_graph=True,
            retain_graph=True,
        )[0]
        self.acceleration_tensor = torch.autograd.grad(
            self.velocity_tensor,
            time_tensor,
            grad_outputs=torch.ones_like(self.velocity_tensor),
            create_graph=True,
            retain_graph=True,
        )[0]

    def calculate_loss(self, time_tensor: torch.Tensor, prediction_tensor: torch.Tensor) -> torch.Tensor:
        self.compute_derivatives(time_tensor=time_tensor, prediction_tensor=prediction_tensor)
        loss = self.ic_weight * self.initial_loss(time_tensor, prediction_tensor) + self.incremental_loss(
            time_tensor, prediction_tensor
        )
        self.velocity_tensor = None
        self.acceleration_tensor = None
        return loss

    def initial_loss(self, time_tensor: torch.Tensor, prediction_tensor: torch.Tensor) -> torch.Tensor:
        ic_mask = time_tensor.detach().squeeze(-1) == 0.0
        if not torch.any(ic_mask):
            return torch.tensor(0.0, device=prediction_tensor.device, dtype=prediction_tensor.dtype)
        theta_ic = prediction_tensor[ic_mask].squeeze(-1)
        omega_ic = self.velocity_tensor[ic_mask].squeeze(-1)
        return (theta_ic - self.initial_position).mean() ** 2 + (omega_ic - self.initial_velocity).mean() ** 2

    def incremental_loss(self, time_tensor: torch.Tensor, prediction_tensor: torch.Tensor) -> torch.Tensor:
        residual = self.acceleration_tensor + (self.gravity / self.length) * torch.sin(prediction_tensor)
        loss = (residual**2).mean()
        self.velocity_tensor = None
        self.acceleration_tensor = None
        return loss

    def _create_time_batch(self, batch_size: int, t_max: float) -> torch.Tensor:
        raw_t = torch.rand((batch_size, 1), dtype=torch.float32) * t_max
        zero_count = min(self.n_zero, batch_size)
        if zero_count > 0:
            zero_indices = torch.randperm(batch_size)[:zero_count]
            raw_t[zero_indices, 0] = 0.0
        return raw_t.requires_grad_(True)

    def train_loop(self, batch_size: int = 64, t_max: float | None = None) -> None:
        self.train()
        horizon: float = self.t_max if t_max is None else t_max
        t_batch = self._create_time_batch(batch_size, horizon)
        prediction = self.forward(t_batch)
        loss = self.calculate_loss(t_batch, prediction)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        self.scheduler.step()

    def test_loop(self, batch_size: int = 64, t_max: float | None = None) -> None:
        self.eval()
        horizon: float = self.t_max if t_max is None else t_max
        t_batch = self._create_time_batch(batch_size, horizon)
        prediction = self.forward(t_batch)
        loss = self.calculate_loss(t_batch, prediction)
        print(f"test batch loss: {loss.item():.6f}")