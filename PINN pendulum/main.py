import math
import os
import torch
from torch import nn
from verifier import reference_trajectory

import numpy as np


#for starters: build a model that calculates the speed compared to the time
#pivot next to maximizing the weight for the initial condition error and for the error over time
class Predictor(nn.Module):


    def __init__(self,  g=9.81, l=1, theta_0=math.pi/2, omega_0=0, weight=20.0, n_zero=8, training_steps=4000, eta_min=1e-4, learning_rate=0.001):
        super().__init__()
        self.flatten = nn.Flatten()
        self.linear_relu_stack = nn.Sequential(
            nn.Linear(1, 512),
            nn.Tanh(), #I used Tanh as it has a second derivative
            nn.Linear(512, 512),
            nn.Tanh(),
            nn.Linear(512, 1)
        )
        self.learning_rate = learning_rate
        self.optimizer = torch.optim.Adam(self.parameters(), lr=self.learning_rate)
        self.gravity= g
        self.length= l # length in meters
        self.initial_position = theta_0 # initial angle in radians
        self.initial_velocity = omega_0
        self.ic_weight=weight
        self.n_zero=n_zero
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        self.optimizer,
        T_max=training_steps,   # total training steps in this schedule
        eta_min=eta_min, # minimum learning rate at the end of T_max
    )

    def forward(self, x):
        x = self.flatten(x)
        logits = self.linear_relu_stack(x)
        return logits





    def calculate_loss(self, time_tensor, prediction_tensor):
        ic_mask = time_tensor.detach().squeeze(-1) == 0.0
        velocity_tensor =torch.autograd.grad(prediction_tensor,time_tensor, grad_outputs=torch.ones_like(prediction_tensor), create_graph=True, retain_graph=True)[0]
        acceleration_tensor = torch.autograd.grad(velocity_tensor, time_tensor,grad_outputs=torch.ones_like(velocity_tensor), create_graph=True, retain_graph=True    )[0]
        initial_loss =(prediction_tensor[ic_mask].squeeze(-1)-self.initial_position).mean()**2+(velocity_tensor[ic_mask]-self.initial_velocity).mean()**2
        incremental_loss=((acceleration_tensor + (self.gravity / self.length) * torch.sin(prediction_tensor)) ** 2).mean()
        #print(f"initial loss is {initial_loss}")
        #print(f"incremental loss is {incremental_loss}")
        return self.ic_weight*initial_loss + incremental_loss

    def _create_time_batch(self, batch_size: int, t_max: float):
        raw_t = torch.rand((batch_size, 1), dtype=torch.float32) * t_max
        zero_indices = torch.randperm(batch_size)[:self.n_zero]
        raw_t[zero_indices, 0] = 0.0
        return raw_t.requires_grad_(True)

    def train_loop(self, batch_size=64, t_max=3):
        self.train()
        t_batch =self._create_time_batch(batch_size, t_max)
        prediction=self.forward(t_batch)
        loss=self.calculate_loss(t_batch, prediction)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        self.scheduler.step()


    def test_loop(self, batch_size=64, t_max=3):
        self.eval()
        t_batch = self._create_time_batch(batch_size, t_max)
        prediction=self.forward(t_batch)
        loss=self.calculate_loss(t_batch, prediction)
        print(f"the loss for the tested batch is {loss}")



# Press the green button in the gutter to run the script.
if __name__ == '__main__':
    BATCH_SIZE = 256
    T_MAX=5
    device=torch.device("cpu")
    predictor = Predictor()
    MODEL_FILE="./models/model1.pt"
    print("how many runs do you want to run?")
    runs=int(input())
    mode = input("Select mode (train / test / verify / tune): ").strip().lower()
    if mode == "test":
        if not os.path.exists(MODEL_FILE):
            raise FileNotFoundError(f"No saved model found at {MODEL_FILE}")
        state_dict = torch.load(MODEL_FILE, map_location=device, weights_only=True)
        predictor.load_state_dict(state_dict)
        predictor.eval()
        for _ in range(runs):
            predictor.test_loop(BATCH_SIZE, t_max=T_MAX)
    elif mode == "verify":
        if not os.path.exists(MODEL_FILE):
            raise FileNotFoundError(f"No saved model found at {MODEL_FILE}")
        state_dict = torch.load(MODEL_FILE, map_location=device, weights_only=True)
        predictor.load_state_dict(state_dict)
        predictor.eval()
        t_grid = np.linspace(0.0, T_MAX, 200, dtype=np.float32)
        theta_true, omega_true = reference_trajectory(
            t_grid, predictor.gravity, predictor.length, predictor.initial_position, predictor.initial_velocity
        )
        t_in = torch.from_numpy(t_grid).unsqueeze(-1).requires_grad_(True)
        theta_pred = predictor(t_in)
        omega_pred = torch.autograd.grad(
            theta_pred, t_in, grad_outputs=torch.ones_like(theta_pred), create_graph=False
        )[0].detach().numpy().squeeze(-1)

        theta_np = theta_pred.detach().numpy().squeeze(-1)
        mse_theta = np.mean((theta_np - theta_true) ** 2)
        max_err_theta = np.max(np.abs(theta_np - theta_true))
        for idx in [0, len(t_grid) // 4, len(t_grid) // 2, 3 * len(t_grid) // 4, -1]:
            err = theta_np[idx] - theta_true[idx]
            print(f"t={t_grid[idx]:.2f}s | pred={theta_np[idx]:+.3f} | true={theta_true[idx]:+.3f} | err={err:+.3f}")
        print(f"Angle MSE: {mse_theta:.6e} | Max abs error (rad): {max_err_theta:.6f}")


    else:

        if input("Do you want to load a saved model? (y/n): ").strip().lower() == "y" and os.path.exists(MODEL_FILE):
            state_dict = torch.load(MODEL_FILE, map_location=device, weights_only=True)
            predictor.load_state_dict(state_dict)
        try:
            for i in range(runs):
                predictor.train_loop(BATCH_SIZE, t_max=T_MAX)
                if i % 20 == 19:
                    predictor.test_loop(BATCH_SIZE, t_max=T_MAX)
                    print(predictor.optimizer.param_groups[0]["lr"])
        finally:
            os.makedirs(os.path.dirname(MODEL_FILE), exist_ok=True)
            torch.save(predictor.state_dict(), MODEL_FILE)
