import numpy as np
from scipy.integrate import solve_ivp


def reference_trajectory(
    t_eval: np.ndarray,
    g: float,
    L: float,
    theta0: float,
    omega0: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute a high-order numerical reference trajectory for the ideal pendulum."""

    def rhs(_t: float, y: list[float]) -> list[float]:
        theta, omega = y
        return [omega, -(g / L) * np.sin(theta)]

    sol = solve_ivp(
        rhs,
        t_span=(float(t_eval[0]), float(t_eval[-1])),
        y0=[theta0, omega0],
        t_eval=t_eval,
        method="DOP853",
        rtol=1e-9,
        atol=1e-11,
    )
    return sol.y[0], sol.y[1]