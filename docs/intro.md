# Welcome to ASC-ODE's documentation!


ASC-ODE is a C++ library for solving ordinary differential equations (ODEs).
The equation is defined by the right hand side function.
ASC-ODE provides various time-steppers which may be used for odes with right hand sides
given by a function object.

A small demo for solving a mass-spring model as first order ODE

$$
\begin{aligned}
y_0' &= y_1 \\
y_1' &= -\frac{k}{m} y_0
\end{aligned}
$$

is here:

```cpp
double tend = 4*std::numbers::pi;
int steps = 100;
double tau = tend/steps;

Vector<> y = { 1, 0 };  // initial conditions
std::shared_ptr<NonlinearFunction> rhs = std::make_shared<MassSpring>(mass, stiffness);
  
ExplicitEuler stepper(rhs);

std::cout << 0.0 << "  " << y(0) << " " << y(1) << std::endl;
for (int i = 0; i < steps; i++)
  {
     stepper.doStep(tau, y);
     std::cout << (i+1) * tau << "  " << y(0) << " " << y(1) << std::endl;
  }
```

The result of this simulation in phase space is shown here:

```{image} pictures/massspring_phase.png
:width: 50%
:align: center
```




## Installation

install XXX-odesolver via git-clone:

    git clone https://github.com/my-github-clone/my-ode-solver.git


To configure and build some tests do

    cd my-ode-solver
    git submodule update --init
    mkdir build
    cd build
    cmake ..
    make
    

## Available time-stepping methods

All time-stepping schemes inherit from `TimeStepper` (`src/timestepper.hpp`) and advance the autonomous system $y'(t) = f(y(t))$ from $y_n$ to $y_{n+1}$ with step size $\tau$ via `doStep(tau, y)`:

### Explicit Euler (`ExplicitEuler`)

$$
y_{n+1} = y_n + \tau f(y_n)
$$

First-order explicit method ($\mathcal{O}(\tau)$). Uses the forward slope at $y_n$ (one evaluation of $f$ per step, no nonlinear solve). Simple and fast per step, but only conditionally stable and introduces artificial energy growth on undamped oscillatory problems.

### Improved Euler (`ImprovedEuler`)

$$
\tilde{y} = y_n + \frac{\tau}{2} f(y_n), \qquad y_{n+1} = y_n + \tau f(\tilde{y})
$$

Second-order explicit midpoint method ($\mathcal{O}(\tau^2)$). Predicts the midpoint state $\tilde{y}$ with a half Euler step and advances a full step using the midpoint slope, requiring two explicit evaluations of $f$ per step (conditionally stable).

### Implicit Euler (`ImplicitEuler`)

$$
y_{n+1} - y_n - \tau f(y_{n+1}) = 0
$$

First-order implicit (Backward Euler) method ($\mathcal{O}(\tau)$). Solves the implicit residual equation at every step using `NewtonSolver`. Unconditionally A-stable (and L-stable), making it robust for stiff ODEs, though it introduces numerical damping on oscillatory systems.

### Crank-Nicolson (`CrankNicolson`)

$$
y_{n+1} - y_n - \frac{\tau}{2}\bigl(f(y_n) + f(y_{n+1})\bigr) = 0
$$

Second-order implicit trapezoidal method ($\mathcal{O}(\tau^2)$). Averages the slopes at $t_n$ and $t_{n+1}$ and solves for $y_{n+1}$ with `NewtonSolver`. Combines second-order accuracy with unconditional A-stability and exact mechanical energy conservation on linear conservative oscillators.

## Automatic differentiation

`AutoDiff`, defined in `src/autodiff.hpp`, stores a value and its derivatives with respect to the inputs. `AutoDiff<2>` tracks two inputs. Use `Variable<0>` for the first input and `Variable<1>` for the second.

The class supports `+`, `-`, `*`, and `/` between `AutoDiff` values, along with `sin`, `cos`, `exp`, and `log`. Use `.value()` to read the result and `.deriv()[i]` to read its derivative with respect to input `i`.

### Run the AutoDiff demo

With CMake already configured in `build/`, run these commands from the project root:

```bash
cmake --build build --target demo_autodiff
./build/demo_autodiff
```

The demo prints its results in the terminal. For example, dividing `x = 1` by `y = 2` gives:

```text
quotient = Value: 0.5, Deriv: [0.5, -0.25]
```

The derivative entries are with respect to `x` and `y`, in that order.

## Legendre polynomials

`LegendrePolynomials`, defined in `src/legendre.hpp`, evaluates the polynomials from degree zero through a chosen degree at a point `x`.

The `demo_legendre` program evaluates degrees 0 through 5 at 201 equally spaced points from −1 to 1. It uses `AutoDiff` to calculate their first derivatives.

### Run the demo and plot the results

With CMake already configured in `build/` and NumPy and Matplotlib installed, run these commands from the project root:

```bash
cmake --build build --target demo_legendre
./build/demo_legendre > build/legendre.txt
python3 demos/plot_legendre.py build/legendre.txt
```

Each row in `build/legendre.txt` contains `x`, the six polynomial values, and the six first derivatives. The plotting script saves the figure to `docs/pictures/legendre.png`. The upper graph shows the values, and the lower graph shows the derivatives.

![Legendre polynomial values and first derivatives for degrees 0 through 5](pictures/legendre.png)



## Runge–Kutta methods

### Comparison on the mass–spring system

We compare the methods on the undamped oscillator with unit mass and
stiffness, starting from displacement 1 and velocity 0. At the final time
$T=4\pi$, the exact state is $(1,0)$. The table reports the Euclidean
error in the final state and the ratio of final to initial mechanical energy.

| Method | Steps | Final-state error | Energy ratio |
|---|---:|---:|---:|
| Gauss–Legendre (2 stages) | 50 | 6.9375e-05 | 1.0000 |
| Gauss–Legendre (2 stages) | 100 | 4.3482e-06 | 1.0000 |
| Radau IIA (2 stages) | 50 | 2.7537e-03 | 0.99451 |
| Radau IIA (2 stages) | 100 | 3.4587e-04 | 0.99931 |

Halving the step size reduced the final-state error by a factor of 15.95
for Gauss–Legendre and 7.96 for Radau IIA. Gauss–Legendre preserved the
oscillator energy to the displayed precision. Radau IIA introduced slight
damping, which decreased with the step size.

To reproduce the comparison, run these commands from the project root:

```bash
cmake --build build --target test_ode
./build/test_ode
```

### Verification of the Butcher tableaux

We used `computeABfromC` to reconstruct the stage matrix $A$ and the
weight vector $b$ from the nodes $c$. For each tableau, we compared every
coefficient with its tabulated value and recorded the largest absolute
difference.

| Method | Stages | Max. absolute error in A | Max. absolute error in b |
|---|---:|---:|---:|
| Gauss–Legendre | 2 | 1.110e-16 | 1.110e-16 |
| Radau IIA | 2 | 1.110e-16 | 1.110e-16 |
| Gauss–Legendre | 3 | 1.110e-16 | 2.220e-16 |
| Radau IIA | 3 | 1.388e-16 | 1.388e-16 |

All four reconstructed tableaux agree with the reference coefficients
to double-precision roundoff.

### Convergence under step refinement

We integrated the unit mass–spring oscillator to $T=2\pi$, where the exact
state is $(1,0)$. We doubled the number of steps from $N=16$ to $N=4096$.
For each pair of successive runs, we computed the observed order from the
Euclidean error in the final state:

$$
e_N = \|y_N-y(T)\|_2, \qquad
p_{\mathrm{obs}} = \log_2(e_N/e_{2N}).
$$

| Method | Stages | Step counts | Error at N | Error at 2N | Observed order | Expected order |
|---|---:|---|---:|---:|---:|---:|
| Gauss–Legendre | 1 | 64 → 128 | 5.0393e-03 | 1.2612e-03 | 2.00 | 2 |
| Gauss–Legendre | 2 | 64 → 128 | 8.1021e-07 | 5.0660e-08 | 4.00 | 4 |
| Gauss–Legendre | 3 | 64 → 128 | 5.5791e-11 | 8.7243e-13 | 6.00 | 6 |
| Radau IIA | 1 | 2048 → 4096 | 9.5920e-03 | 4.8075e-03 | 1.00 | 1 |
| Radau IIA | 2 | 64 → 128 | 8.2511e-05 | 1.0320e-05 | 3.00 | 3 |
| Radau IIA | 3 | 64 → 128 | 7.9553e-09 | 2.4868e-10 | 5.00 | 5 |

The measured orders agree with $2s$ for Gauss–Legendre and $2s-1$ for
Radau IIA, where $s$ is the number of stages.

For the three-stage methods, the final-state error reached the order of
$10^{-15}$ on fine grids. For example, refining from 1024 to 2048 steps
increased the Gauss–Legendre error from 1.9531e-15 to 5.8834e-15,
giving an observed order of -1.59. Radau IIA showed a similar increase
from 2048 to 4096 steps. At this scale, floating-point roundoff can
dominate the discretization error, so further refinement no longer
produces a consistent error reduction.