# Problem Setup
We want to solve a p-poisson equation

$$
-\nabla \cdot \left( |\nabla u|^{p-2} \nabla u \right) = 1
$$

# Implementation
First, create a function for the pde that want to be solved. The function consist the argument for input points and prediction. For example:
```python
def pde_residual(coords, u_pred_pde):
    """
    Compute the residual of the 2D p-Laplacian Poisson equation

        −∇·( |∇u|^(p-2) ∇u ) = 1

    Args:
        coords (torch.Tensor): shape (N,2) input points (x,y), requires_grad=True
        u_pred_pde (torch.Tensor): shape (N,1) model's predicted u at coords

    Returns:
        torch.Tensor: PDE residual r(x,y) = −∇·( |∇u|^(p-2) ∇u ) - 1
    """
    p_exp = 2.0  # p-Laplacian exponent
    # 1) Compute gradient ∇u = (∂u/∂x, ∂u/∂y)
    u_grad = autograd.grad(
        outputs=u_pred_pde,
        inputs=coords,
        grad_outputs=torch.ones_like(u_pred_pde).to(device),
        retain_graph=True,
        create_graph=True
    )[0]
    u_grad_x = u_grad[:, 0]
    u_grad_y = u_grad[:, 1]

    # 2) Compute |∇u|^(p−2)
    grad_norm_power = (u_grad_x**2 + u_grad_y**2)**((p_exp - 2) / 2)

    # 3) Form flux q = |∇u|^(p−2) ∇u
    flux_x = grad_norm_power * u_grad_x
    flux_y = grad_norm_power * u_grad_y

    # 4) Compute divergence ∇·q = ∂q_x/∂x + ∂q_y/∂y
    div_q_x = autograd.grad(
        outputs=flux_x,
        inputs=coords,
        grad_outputs=torch.ones_like(flux_x).to(device),
        retain_graph=True,
        create_graph=True
    )[0][:, 0]
    div_q_y = autograd.grad(
        outputs=flux_y,
        inputs=coords,
        grad_outputs=torch.ones_like(flux_y).to(device),
        retain_graph=True,
        create_graph=True
    )[0][:, 1]

    p_laplacian = div_q_x + div_q_y

    # 5) PDE residual: −∇·( |∇u|^(p−2) ∇u ) − 1
    return -p_laplacian - 1
```

Second, set the device want to be used as follows
```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
```

Third, instantiate the PINN model as follows
```python
model = PINN(
    pde_residual=pde_residual,
    input_dim=2,
    hidden_dim=50,
    output_dim=1,
    num_hidden_layers=4,
    device=device,
    # dtype=torch.double,
    Nd=50,  # number of boundary points
    Nc=1000,  # number of collocation points
    optimizer_type="adam",
    lr=1e-4,
)
)
```
The default model use `torch.float32`. If double precision is preferred, change `dtype` to `torch.double`

Then, execute the training
```python
loss_values, elapsed_time = model.execute_training_loop(
    loss_threshold=1e-4, bc_weight=10)
```

The flow of the program will be better in the future. Please pull request if you want to contribute :)

