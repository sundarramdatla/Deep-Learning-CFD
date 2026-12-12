# Physics-Informed Neural Networks for Computational Fluid Dynamics 

By Sundarram Datla

## 1. What is a PINN?

A physics-informed neural network (PINN) approximates the solution to a differential equation by penalizing violations of the governing equation and its initial and boundary conditions during training. In CFD, a PINN can approximate a velocity field from sampled space-time points without constructing a finite-element or finite-volume mesh. The same training objective can incorporate sparse measurements, which is useful for inverse problems such as estimating viscosity from velocity data. Training cost, accuracy, and conservation still matter when comparing PINNs with FEM or FVM, especially around sharp gradients.

[PINN framework](https://doi.org/10.1016/j.jcp.2018.10.045) · [Comparison with FEM](https://doi.org/10.1093/imamat/hxae011)

## 2. How it works: 1D viscous Burgers equation

My Burgers PINN takes position and time as inputs and predicts velocity $u(x,t)$. The equation $u_t + u u_x = \nu u_{xx}$ models how nonlinear advection steepens a velocity front while viscosity smooths it. I used TensorFlow automatic differentiation to compute the derivatives, then trained the network to minimize the squared equation residual and the errors in the initial and boundary conditions. An exact traveling-wave solution supplied those conditions and served as the benchmark for the predicted velocity.

## 3. Network setup and accuracy

The Burgers model used three hidden layers with 50 tanh units each and one scalar output. I trained it with Adam for 5,000 epochs using 2,000 interior collocation points, 100 initial-condition points, and 200 boundary points. Against the exact solution at 20,000 space-time points, it achieved an **RMSE of 6.24 × 10⁻⁴** and an **MAE of 5.19 × 10⁻⁴**. My companion models achieved **0.9213 °C RMSE** for Newton cooling and **2.20 × 10⁻⁴ RMSE** for 1D Poisson against their analytical solutions.

## 4. What's next?

I plan to test the Burgers PINN at lower viscosities, where the velocity front becomes sharper. I’ll compare uniform sampling with sampling concentrated near the front and measure the error both in that region and across the full domain. I’ll also benchmark against a finite-volume solver on the same problem to compare accuracy and total runtime, including network training.
