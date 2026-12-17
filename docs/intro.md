# Welcome to ASC-ODE's documentation!


ASC-ODE is a C++ library for solving ordinary differential equations (ODEs).
The equation is defined by the right hand side function.
ASC-ODE provides various time-steppers which may be used for odes with right hand sides
given by a function object.

The project includes Euler, Crank–Nicolson, and Runge–Kutta methods,
tools for automatic differentiation and Legendre polynomials, and a
solver that adjusts its step size automatically. The demos compare
methods on a spring and an RC circuit, plot polynomials and their
derivatives, and simulate pendulums, a satellite orbit, and a chemical
reaction. The mechanical examples use generalized-$\alpha$ to simulate
systems with springs or distance constraints and test the Störmer–Verlet
stability limit on an elastic chain.

A small demo for solving a mass-spring model as first order ODE
$$
\begin{aligned}
y_0^\prime & = y_1 \\
y_1^\prime & = -\frac{k}{m} y_0
\end{aligned}
$$
is here:

```cpp
double tend = 4*std::numbers::pi;
int steps = 100;
double tau = tend/steps;
const double mass = 1.0;
const double stiffness = 1.0;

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

![Mass-Spring Phase Space](pictures/massspring_phase.png)

The dashed circle shows the exact motion. The blue Explicit Euler curve
spirals outward, so the simulated swings get larger over time.

## Installation

To get a fresh copy of the project, run:

```bash
git clone --recurse-submodules https://github.com/PhamToanDoMath/ASC-ODE-team11.git
cd ASC-ODE-team11
```

The build requires CMake 3.20 or newer, a C++20 compiler, and Python 3
with development headers. From the project root on macOS or Linux,
set up the Python environment and configure CMake:

```bash
python3 -m venv build/.venv
source build/.venv/bin/activate
python -m pip install pybind11 numpy matplotlib
cmake -S . -B build -DPython_EXECUTABLE="$VIRTUAL_ENV/bin/python"
```

If you open a new terminal later, run `source build/.venv/bin/activate`
from the project root before running the plotting scripts.

## Available time-stepping methods

The methods below inherit from `TimeStepper` (`src/timestepper.hpp`).
They use `doStep(tau, y)` to advance the autonomous first-order system
$y'(t) = f(y(t))$ from $y_n$ to $y_{n+1}$ by a step of size $\tau$.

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

First-order implicit (Backward Euler) method ($\mathcal{O}(\tau)$). Solves the implicit residual equation at every step using `NewtonSolver`. It is A-stable and L-stable, making it robust for stiff ODEs, though it introduces numerical damping on oscillatory systems.

### Crank-Nicolson (`CrankNicolson`)

$$
y_{n+1} - y_n - \frac{\tau}{2}\bigl(f(y_n) + f(y_{n+1})\bigr) = 0
$$

Second-order implicit trapezoidal method ($\mathcal{O}(\tau^2)$). Averages the slopes at $t_n$ and $t_{n+1}$ and solves for $y_{n+1}$ with `NewtonSolver`. It is A-stable and preserves the mechanical energy of the undamped linear spring used in the demo.

## Exercise 17.2.2 — Run the spring comparison

The `test_ode` demo compares time-stepping methods on a weight attached
to a spring. The weight starts at position 1 with zero velocity. The
demo prints the error at the end of each run and compares the final
energy with the starting energy.

With CMake configured and the Python environment active, run these
commands from the project root:

```bash
cmake --build build --target test_ode
cd build
./test_ode --compare
python3 ../demos/compare_methods.py
```

The `--compare` option saves the simulation data in `build/`. The
plotting script reads those files and writes the figures below to
`docs/pictures/`.

To try a different step size, find `configs` in `main()` in
`demos/test_ode.cpp`. Add `200` to the `step_counts` list for the `4pi`
case, then rebuild and rerun `test_ode`. The new run ends at the same
time as the 100-step run but uses steps half as long. Its results
appear in the terminal table. The plots below use a fixed selection
of runs.

**Position over time.** Both panels simulate the same length of time.
The 400-step run uses smaller steps than the 100-step run, and the
curves follow the dashed exact solution more closely. At $T=4\pi$ with
100 steps, the final-state error is about $1.19$ for Explicit Euler and
$0.0331$ for Improved Euler.

![Spring position over time with 100 and 400 steps](pictures/comparison_time_evolution.png)

**Velocity versus position.** The exact motion follows a circle.
Explicit Euler spirals outward as the simulated swings grow, while
Implicit Euler spirals inward as the swings shrink. Crank–Nicolson
keeps the curve on the circle for this spring.

![Spring phase plots for different methods and step sizes](pictures/comparison_phase_portraits.png)

**Energy and final error.** The left panel shows whether each method
preserves the spring’s energy over 20 cycles ($T=40\pi$). The right panel shows
how the final-state error decreases as the step size gets smaller.
Keeping the correct energy still leaves room for error in where the
spring is along its cycle at the final time.

![Mechanical energy over time and final error versus step size](pictures/comparison_energy_and_error.png)

## Exercise 17.4.1 — Spring convergence and circuit stability

### Convergence over one spring period

With $m=k=1$ and initial state $(1,0)$, the exact solution is
$y(t)=(\cos t,-\sin t)$. At $T=2\pi$ the spring returns to its starting
state. For each of the nine step counts $N=2^4,\ldots,2^{12}$, we measured
$e_N=\|y_N-y(T)\|_2$ with $\tau=T/N$. The observed order is
$p=\log_2(e_N/e_{2N})$. The spring comparison commands above write these
measurements to `build/convergence_2pi.csv` and regenerate this figure.

![Final-state error versus step size on logarithmic axes for four methods over one spring period](pictures/convergence_2pi.png)

| Method | Error at 2048 steps | Error at 4096 steps | Observed order |
|---|---:|---:|---:|
| Explicit Euler | 9.6849e-3 | 4.8308e-3 | 1.00 |
| Implicit Euler | 9.5920e-3 | 4.8075e-3 | 1.00 |
| Improved Euler | 9.8566e-6 | 2.4642e-6 | 2.00 |
| Crank–Nicolson | 4.9283e-6 | 1.2321e-6 | 2.00 |

For the spring modes $\lambda=\pm i$, Explicit Euler amplifies the
oscillation at every step and Implicit Euler damps it. Crank–Nicolson has
unit amplification magnitude and preserves energy, but its phase error
still produces a nonzero final-state error. Halving the step approximately
halves the error for both Euler methods of order one and reduces it by a
factor of four for Improved Euler and Crank–Nicolson.

### Running the convergence tests

The Catch2 tests check that each observed order is within $0.1$ of its
theoretical value. They cover the four spring methods above, explicit RK2
and RK4, Gauss–Legendre and Radau IIA with one to three stages, and both
weight vectors of Bogacki–Shampine 3(2). The higher-order methods use
step counts for which the error is still above floating-point roundoff.
With Catch2 version 3 installed, run from the project root:

```bash
cmake -S . -B build -DASC_ODE_BUILD_TESTS=ON
cmake --build build --target ode_tests
ctest --test-dir build --output-on-failure
```

### RC circuit and stiffness

For a series resistor and capacitor, Kirchhoff’s voltage law gives
$U_0=RI+U_C$. Substituting $I=C\,dU_C/dt$ and $U_0(t)=\cos(100\pi t)$
gives $RC\,U_C'+U_C=\cos(100\pi t)$. To use the autonomous time-steppers
we store voltage and time in the state $y=(u,s)$:

$$
u'=\frac{\cos(100\pi s)-u}{RC},\qquad s'=1,\qquad (u(0),s(0))=(0,0).
$$

We integrated one source period, $T=0.02$ s. The table gives the final
capacitor voltage in volts. With $a=100\pi RC$, the analytical reference
at one period is $u(T)=(1-e^{-T/(RC)})/(1+a^2)$.

| $R$ (Ω) | $C$ (F) | $N$ | Step (ms) | Explicit Euler | Implicit Euler | Crank–Nicolson | Exact |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 80 | 0.25 | −2.27526e-6 | 2.67487e-6 | 2.00421e-7 | 2.00627e-07 |
| 1 | 1 | 200 | 0.10 | −7.89530e-7 | 1.19052e-6 | 2.00594e-7 | 2.00627e-07 |
| 100 | 1e-6 | 80 | 0.25 | −1.22295e14 | 0.997788 | 0.999013 | 0.999014 |
| 100 | 1e-6 | 200 | 0.10 | 0.999507 | 0.998523 | 0.999014 | 0.999014 |

The decaying circuit mode has $\lambda=-1/(RC)$. For $z=\tau\lambda$,
the three amplification factors are $g_{\rm EE}=1+z$,
$g_{\rm IE}=1/(1-z)$ and $g_{\rm CN}=(1+z/2)/(1-z/2)$.
For $R=C=1$, both steps have $|z|\ll 1$. For $R=100$ Ω and
$C=10^{-6}$ F, the transient decays on a time scale of $0.1$ ms while the
source period is $20$ ms. This is the stiff case. With 80 steps,
$z=-2.5$ and Explicit Euler multiplies a perturbation by $-1.5$ each
step, explaining the alternating growth. With 200 steps, $z=-1$ and
Explicit Euler is stable. Both implicit methods stay stable for either
step size. At $z=-2.5$, Implicit Euler damps the transient by a factor
of $2/7$ per step, while Crank–Nicolson gives a small alternating
transient with factor $-1/9$.

To reproduce all twelve trajectories from the project root:

```bash
cmake --build build --target demo_rc
./build/demo_rc > build/rc_trajectories.csv
```

## Exercise 18.5 — AutoDiff and Legendre polynomials

### Automatic differentiation

`AutoDiff`, defined in `src/autodiff.hpp`, stores a value and its derivatives with respect to the inputs. `AutoDiff<2>` tracks two inputs. Use `Variable<0>` for the first input and `Variable<1>` for the second.

The class supports `+`, `-`, `*`, and `/` between `AutoDiff` values, along with `sin`, `cos`, `exp`, and `log`. Use `.value()` to read the result and `.deriv()[i]` to read its derivative with respect to input `i`.

#### Run the AutoDiff demo

With CMake already configured in `build/`, run these commands from the project root:

```bash
cmake --build build --target demo_autodiff
./build/demo_autodiff
```

The demo prints its results in the terminal. For the quotient $f(x,y)=x/y$,
the two derivatives are:

$$
\frac{\partial f}{\partial x} = \frac{1}{y}, \qquad
\frac{\partial f}{\partial y} = -\frac{x}{y^2}.
$$

With `x = 1` and `y = 2`, the demo prints:

```text
quotient = Value: 0.5, Deriv: [0.5, -0.25]
```

The derivative entries are with respect to `x` and `y`, in that order.

### Legendre polynomials

`LegendrePolynomials`, defined in `src/legendre.hpp`, evaluates the polynomials from degree zero through a chosen degree at a point `x`.

The first two polynomials are $P_0(x)=1$ and $P_1(x)=x$. Each later
polynomial is calculated from the previous two:

$$
P_n(x)=\frac{(2n-1)xP_{n-1}(x)-(n-1)P_{n-2}(x)}{n},
\qquad n\geq 2.
$$

The `demo_legendre` program evaluates degrees 0 through 5 at 201 equally spaced points from −1 to 1. It uses `AutoDiff` to calculate their first derivatives.

#### Run the demo and plot the results

With CMake already configured in `build/` and NumPy and Matplotlib installed, run these commands from the project root:

```bash
cmake --build build --target demo_legendre
./build/demo_legendre > build/legendre.txt
python3 demos/plot_legendre.py build/legendre.txt
```

Each row in `build/legendre.txt` contains `x`, the six polynomial values, and the six first derivatives. The plotting script saves the figure to `docs/pictures/legendre.png`. The upper graph shows the values, and the lower graph shows the derivatives.

![Legendre polynomial values and first derivatives for degrees 0 through 5](pictures/legendre.png)

## Exercise 18.6 — Nonlinear pendulum

The `demo_pendulum` program tracks the angle $\alpha$ and angular
velocity $\omega$. Their rates of change are:

$$
\alpha' = \omega, \qquad \omega' = -\frac{g}{\ell}\sin(\alpha),
$$

where $g$ is gravitational acceleration and $\ell$ is the pendulum length.
`PendulumAD` defines the two rates once in `T_evaluate`. It calls that
function with `double` to evaluate the rates and with `AutoDiff<2>` to
differentiate them with respect to the angle and angular velocity.
Newton’s method uses those derivatives to find the next state in
Implicit Euler and Crank–Nicolson. The demo checks the derivatives
against hand-derived formulas and numerical estimates.

With CMake already configured in `build/`, run these commands from
the project root:

```bash
cmake --build build --target demo_pendulum
cd build
./demo_pendulum
```

The AutoDiff derivatives agree with the hand-derived formulas at all
four test states. The largest difference from the numerical estimates
is about $1.5 \times 10^{-8}$.

The demo then releases the pendulum from an angle of 2 radians with
zero angular velocity and simulates 10 seconds using 1,000 steps.
The model has no friction, so its exact motion keeps the same energy.
Explicit Euler ends with about 140% of the starting energy, while
Implicit Euler retains about 54%. Improved Euler and Crank–Nicolson
both end close to the starting energy in this run. The Crank–Nicolson
run also writes the time, angle, and angular velocity to
`build/output_pendulum_cn.txt`.

## Exercise 19.5 — Runge–Kutta methods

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

![Final-state error versus step size on logarithmic axes for explicit and implicit Runge–Kutta methods](pictures/comparison_runge_kutta_convergence.png)

The spring comparison commands in Exercise 17.2.2 regenerate this figure.
It shows the final error against the step size on logarithmic axes. An
error proportional to $\tau^p$ gives a line of slope $p$, so steeper lines
show faster error reduction as the step size decreases. Halving $\tau$
reduces the error by about $4$ for RK2, $16$ for RK4, and $64$ for
three-stage Gauss–Legendre while the error follows the expected power law.

| Method | Stages | Step counts | Error at N | Error at 2N | Observed order | Expected order |
|---|---:|---|---:|---:|---:|---:|
| Explicit midpoint ($RK_2$) | 2 | 64 → 128 | 1.0095e-02 | 2.5233e-03 | 2.00 | 2 |
| Classical $RK_4$ | 4 | 64 → 128 | 4.8636e-06 | 3.0400e-07 | 4.00 | 4 |
| Gauss–Legendre | 1 | 64 → 128 | 5.0393e-03 | 1.2612e-03 | 2.00 | 2 |
| Gauss–Legendre | 2 | 64 → 128 | 8.1021e-07 | 5.0660e-08 | 4.00 | 4 |
| Gauss–Legendre | 3 | 64 → 128 | 5.5791e-11 | 8.7243e-13 | 6.00 | 6 |
| Radau IIA | 1 | 2048 → 4096 | 9.5920e-03 | 4.8075e-03 | 1.00 | 1 |
| Radau IIA | 2 | 64 → 128 | 8.2511e-05 | 1.0320e-05 | 3.00 | 3 |
| Radau IIA | 3 | 64 → 128 | 7.9553e-09 | 2.4868e-10 | 5.00 | 5 |

The measured orders agree with theory. For the implicit methods, the expected
orders are $2s$ for Gauss–Legendre and $2s-1$ for Radau IIA, where $s$ is the
number of stages.

For the three-stage methods, the final-state error reached the order of
$10^{-15}$ on fine grids. For example, refining from 1024 to 2048 steps
increased the Gauss–Legendre error from 1.9531e-15 to 5.8834e-15,
giving an observed order of -1.59. Radau IIA showed a similar increase
from 2048 to 4096 steps. At this scale, floating-point roundoff can
dominate the discretization error, so further refinement no longer
produces a consistent error reduction.

### Computing Gauss–Legendre points with Legendre polynomials and AutoDiff

`GaussLegendreAD`, defined in `src/implicitRK.hpp`, computes the $s$-stage
Gauss–Legendre nodes and weights on $[0,1]$ without relying on Numerical
Recipes. For each root $0 \le j < s$ on $[-1,1]$, it starts from the
asymptotic initial guess

$$
\xi_j^{(0)} = \cos\!\left(\pi \frac{j + 3/4}{s + 1/2}\right)
$$

and refines $\xi_j$ by Newton's method, evaluating $P_s(\xi)$ and $P_s'(\xi)$
simultaneously with `LegendrePolynomials` (`src/legendre.hpp`) and
`AutoDiff<1>` (`src/autodiff.hpp`). Mapping to $[0,1]$ via
$c_{s-1-j} = \frac{1+\xi_j}{2}$ and $w_{s-1-j} = \frac{1}{(1-\xi_j^2)[P_s'(\xi_j)]^2}$
yields the nodes and weights in ascending order.

The table compares `GaussLegendreAD` with `GaussLegendre` in a sample run.
The differences are below $4 \times 10^{-15}$ in this run. Their exact
values can vary slightly with floating-point rounding.

| Stages $s$ | Max. absolute error in nodes $c$ | Max. absolute error in weights $w$ |
|---:|---:|---:|
| 1 | 0.000e+00 | 0.000e+00 |
| 2 | 0.000e+00 | 2.220e-16 |
| 3 | 0.000e+00 | 1.499e-15 |
| 4 | 0.000e+00 | 3.136e-15 |
| 5 | 0.000e+00 | 3.691e-15 |

### Explicit Runge–Kutta time-stepper and $RK_4$ verification

`ExplicitRungeKutta`, defined in `src/explicitRK.hpp`, implements general
explicit Runge–Kutta schemes with strictly lower-triangular stage matrices
$A$ and shares the constructor signature

```cpp
ExplicitRungeKutta(std::shared_ptr<NonlinearFunction> rhs,
                   const Matrix<>& a, const Vector<>& b, const Vector<>& c);
```

with `ImplicitRungeKutta`. Both steppers take the same kinds of arguments,
but `ExplicitRungeKutta` requires an explicit tableau.
Because $a_{jl} = 0$ for $l \ge j$, the stage slopes
$k^j = f\bigl(y_n + \tau \sum_{l < j} a_{jl} k^l\bigr)$ are evaluated
sequentially without a Newton solve.

The spring test uses the classical four-stage $RK_4$ tableau (`RK4a`,
`RK4b`, `RK4c`) and the two-stage explicit midpoint tableau (`RK2a`,
`RK2b`, `RK2c`). The plot and table in **Convergence under step refinement**
show measured orders of 4 for classical RK4 and 2 for explicit midpoint.

## Exercise 20.6 — Adaptive step-size control

### Adaptive solver and embedded time-steppers

`EmbeddedTimeStepper`, defined in `src/timestepper.hpp`, estimates the local
error through `doStepWithError(tau, y)`. Its `order()` method returns the
order $p$ of the lower-order approximation $\hat{y}$. The higher-order
approximation $y$ is used to advance the state when a step is accepted.
By default, the error estimate is the Euclidean norm $\|y - \hat{y}\|_2$.
Calling `setScaledError(atol, rtol)` instead uses a scaled root-mean-square
(RMS) norm that accounts for the magnitude of each state component.

$$
e_{\mathrm{scaled}} = \sqrt{\frac{1}{d}\sum_{k=0}^{d-1} \left(\frac{y_k - \hat{y}_k}{\mathrm{atol} + \mathrm{rtol}\,\max(|y_{\mathrm{old},k}|, |y_k|)}\right)^2}.
$$

`PairedTimeStepper` applies two `TimeStepper` instances to the same starting
state. The caller supplies the lower-order `stepper1`, its order $p$, and
the higher-order `stepper2`. `SolveODE_Adaptive` integrates from $t=0$ to
$T$ using an `EmbeddedTimeStepper`. It tries a step of size
$h = \min(\tau, T-t)$ and accepts it when the error estimate satisfies
$e \le \mathrm{tol}$. For a positive, finite estimate, the step-size
controller proposes

$$
\tau_{\mathrm{new}} = h \cdot \mathrm{clamp}\!\left(0.9 \left(\frac{\mathrm{tol}}{e}\right)^{1/(p+1)},\; 0.2,\; 5.0\right).
$$

If $e=0$, the controller uses the maximum growth factor of $5$. If a
finite error exceeds the tolerance, the solver restores the previous
state and uses the proposed smaller step size to retry.

If a step throws an exception, for example when Newton's method fails to
converge, or returns a non-finite error estimate, `SolveODE_Adaptive`
restores the state from before the attempt, records a rejected step,
and halves the attempted step size. The solver retries unless the new
step size is below its minimum, in which case it reports an error.

The pendulum demo pairs `ImplicitEuler` with `CrankNicolson` and starts
at $\alpha_0 = 2.8\text{ rad}$ with an intentionally large initial step
$\tau_0 = 2.5$. In a sample run with $\mathrm{tol} = 10^{-4}$, the
solver rejected four attempts because their error estimates exceeded the
tolerance. It reached $T = 5$ in 1536 accepted steps, with final state
$y(5) = (0.412392, -6.038299)$.

To run all adaptive benchmarks and regenerate the figures below, execute from the project root:

```bash
cmake --build build --target demo_adaptive
cd build && ./demo_adaptive
python3 ../demos/plot_adaptive.py
```

### Embedded `ExplicitRungeKutta` and Bogacki–Shampine 3(2) verification

`ExplicitRungeKutta` (`src/explicitRK.hpp`) inherits from `EmbeddedTimeStepper` and provides an embedded constructor accepting both propagation weights $b$ (order $p+1$) and error-estimation weights $\hat{b}$ (order $p$). Both updates share the same stage evaluations $k^0, \dots, k^{s-1}$.

We implemented the four-stage Bogacki–Shampine 3(2) pair (`BS32a`, `BS32b`, `BS32bhat`, `BS32c`, `BS32order = 2`) and verified the convergence orders of $b$ and $\hat{b}$ independently with constant time-steps on the unit mass–spring oscillator up to $T = 2\pi$:

| Weight vector | Step counts $N$ | Error at $N=64$ | Error at $N=128$ | Error at $N=4096$ | Observed order | Expected order |
|---|---|---:|---:|---:|---:|---:|
| Bogacki–Shampine $b$ | 16 → 4096 | 2.4766e-04 | 3.0964e-05 | 9.4499e-10 | 3.00 | 3 |
| Bogacki–Shampine $\hat{b}$ | 16 → 4096 | 1.2724e-03 | 3.1609e-04 | 3.0802e-07 | 2.00 | 2 |

### Proportionality of end-time error to `tol`

We integrated the unit mass–spring oscillator to $T = 2\pi$ using
`SolveODE_Adaptive` with Bogacki–Shampine 3(2). As `tol` decreases, the
log–log slope approaches $1$ and the ratio of the final error to `tol`
approaches $9.16$. For the smaller tolerances tested, reducing `tol` by a
factor of ten also reduces the final error by about a factor of ten.

| `tol` | End-time error at $T=2\pi$ | `error / tol` | Log-log slope | Accepted steps | Rejected steps |
|---:|---:|---:|---:|---:|---:|
| 1.00e-02 | 6.8575e-02 | 6.86 | — | 10 | 0 |
| 1.00e-03 | 8.4777e-03 | 8.48 | 0.908 | 20 | 1 |
| 1.00e-04 | 8.9337e-04 | 8.93 | 0.977 | 42 | 1 |
| 1.00e-05 | 9.1134e-05 | 9.11 | 0.991 | 90 | 2 |
| 1.00e-06 | 9.1493e-06 | 9.15 | 0.998 | 193 | 2 |
| 1.00e-07 | 9.1536e-07 | 9.15 | 1.000 | 414 | 3 |
| 1.00e-08 | 9.1558e-08 | 9.16 | 1.000 | 892 | 3 |

![End-time error versus tolerance for adaptive Bogacki-Shampine 3(2)](pictures/adaptive_tol_scaling.png)

### Arenstorf orbit ($1\text{ km}$ accuracy) vs. constant-step $RK_4$

We integrated the Arenstorf orbit for one period ($T = 17.0652166$), using
$\mu = 0.012277471$, initial position $x(0) = (0.994, 0)$, and initial
velocity $x'(0) = (0, -2.0015851063790825)$. The exact orbit returns to its
starting point after one period. We measure the final position error as
the distance from the computed endpoint to the starting point, using
$384\,000\text{ km}$ per distance unit. The target is an error of at most
$1\text{ km}$.

| Method | Step setting | Accepted steps | Rejected steps | Position error at $T$ (km) |
|---|---|---:|---:|---:|
| Adaptive Bogacki–Shampine 3(2) | $\mathrm{tol} = 2.5\times 10^{-8}$ | 4,063 | 1 | 0.8671 |
| Classical $RK_4$ (constant step, equal budget) | $N = 4,063$ ($\tau = 4.200\times 10^{-3}$) | 4,063 | 0 | 362,316.46 |
| Classical $RK_4$ (constant step, $\le 1\text{ km}$) | $N = 107,815$ ($\tau = 1.583\times 10^{-4}$) | 107,815 | 0 | 0.9999 |

The adaptive solver uses steps around $2.39\times 10^{-5}$ months near
the initial lunar approach and steps up to $1.017\times 10^{-2}$ months
on the outer loops. The smallest recorded step, $2.251\times 10^{-5}$
months, is the final step to $T$. With the same 4,063-step budget,
constant-step $RK_4$ follows a different trajectory and ends about
$362\,316$ km from the expected final position. In the step-count search,
constant-step $RK_4$ met the 1 km target with **107,815 steps**
(**26.5 times** the adaptive step count).

The orbit plot shows the position after every twelfth step to keep the
dots visible. Blue dots show the adaptive run, and red dots show the
constant-step RK4 run with the same step count. Distance between dots
reflects both step size and how fast the satellite is moving. The second
plot shows the adaptive step size $\tau$ directly as a function of time.

![Arenstorf orbit with adaptive step endpoints in blue and constant-step RK4 endpoints in red](pictures/arenstorf_orbit.png)

The red dots show RK4 with the same 4,063 steps as the adaptive run.
This run misses the 1 km target. The successful RK4 run used 107,815
steps and is reported in the table.

![Adaptive step size tau(t) over time along the Arenstorf orbit](pictures/arenstorf_timestep.png)

### Stiff Oregonator equations on $[0, 300]$

We solved the five-species stiff Oregonator model of the Belousov–Zhabotinsky
reaction on $[0, 300]$, with $k_1 = 1.34$, $k_2 = 1.6\times 10^9$,
$k_3 = 8\times 10^3$, $k_4 = 4\times 10^7$, $k_5 = 1$, and initial
concentrations $c(0) = (0.05, 10^{-4}, 10^{-10}, 0.1, 10^{-4})$. We used
the scaled RMS error norm with $\mathrm{atol} = 10^{-12}$ and
$\mathrm{rtol} = 10^{-6}$, and accepted steps with a scaled error of at
most $1$. The table shows one macOS run. Wall-clock times depend on the
machine and build, and the step statistics can vary slightly with
floating-point rounding.

| Embedded pair | Accepted steps | Rejected steps | Step-size range $[\tau_{\min}, \tau_{\max}]$ | Runtime (s) |
|---|---:|---:|---|---:|
| Implicit Euler + 2-stage Radau IIA | 63,460 | 0 | $[1.000\times 10^{-6},\; 3.002\times 10^{-2}]$ | 0.245 |
| Explicit Bogacki–Shampine 3(2) | 12,640,438 | 237 | $[1.000\times 10^{-6},\; 4.380\times 10^{-2}]$ | 1.627 |

The two methods show closely matching concentration profiles on the
logarithmic plot. The explicit method took **about 199 times as many
accepted steps** as the implicit pair. Even where the concentrations
change slowly, the fast reaction dynamics limit the stable step size of
the explicit method. The L-stable implicit pair can take much larger
steps through those intervals.

![Oregonator chemical concentrations in logarithmic scale over [0, 300]](pictures/oregonator_concentrations.png)

![Adaptive step-size comparison on the stiff Oregonator system](pictures/oregonator_timestep.png)

## Exercise 21.8 — Mechanical systems

The mechanical examples model point masses connected by elastic springs
or fixed-length links. They use these systems to illustrate what different
time-stepping methods do to energy, stability, and distance constraints.
With CMake configured and the Python environment active, run the examples
and regenerate the figures from the project root.

```bash
cmake --build build --target test_mass_spring mass_spring demo_mechsystem
./build/mechsystem/test_mass_spring
cd mechsystem && python3 test_mass_spring.py && python3 test_constraints.py
cd ../build && ./mechsystem/demo_mechsystem
python3 ../mechsystem/plot_mechsystem.py
```

### 21.8.1 Mass–spring systems, distance constraints, and exact derivatives

A spring can stretch or compress. A distance constraint keeps two endpoints
$x_i$ and $x_j$ a prescribed distance $L$ apart by enforcing
$c(x) = \|x_i-x_j\|^2 - L^2 = 0$. The solver introduces one Lagrange
multiplier $\lambda$ per constraint to determine the force needed to
maintain that distance. The state contains the position coordinates and
the constraint multipliers.

`MSS_Function::evaluateDeriv` computes the Jacobian analytically for the
spring and constraint terms. The demo compares it entry by entry with a
finite-difference Jacobian for one 2D and one 3D system.

**Exact vs. numerical Jacobian (`MSS_Function::evaluateDeriv`):**

| Dimension | System | Max. $\lvert\mathbf{J}_{\text{exact}} - \mathbf{J}_{\text{num}}\rvert$ |
|---|---|---:|
| 2D (`dim = 8`) | 1 fix, 3 unequal masses, 2 springs, 2 distance constraints | 1.966e-08 |
| 3D (`dim = 11`) | 1 fix, 3 unequal masses, 2 springs, 2 distance constraints | 5.195e-08 |

**Simulated structures (`SolveODE_Alpha`, $\rho^\infty = 0.8$):**

| Structure | Parameters | Key result |
|---|---|---|
| 5-mass chain | $k = 100\text{ N/m}$, $T = 6\text{ s}$, $1200$ steps | $E \in [-0.0679, 0.0002]\text{ J}$ ($E_{\text{end}} = -0.0343\text{ J}$) |
| Truss crane | $7$ masses, $14$ bars ($k = 5000\text{ N/m}$), $T = 4\text{ s}$, $800$ steps | Tip $y \in [-0.66823, 0.00531]\text{ m}$ |
| Constrained double pendulum | $2$ distance constraints ($L = 1\text{ m}$), $T = 10\text{ s}$, $2000$ steps | $\max \lvert c(x)\rvert = 1.064 \times 10^{-11}$, $E \in [-0.0807, 0.0001]\text{ J}$ |
| 3D spinning top ($\omega_0 = 30\text{ rad/s}$) | $3$ masses, $6$ constraints, $\theta_0 = 20^\circ$, $T = 6\text{ s}$, $3000$ steps | $z_{\text{cm}} \in [0.7956, 0.9397]\text{ m}$, $\max \lvert\Delta L_z\rvert = 3.798 \times 10^{-2}$ ($L_{z,0} = 21.1431$), $\max \lvert c(x)\rvert = 2.052 \times 10^{-14}$ |
| 3D top ($\omega_0 = 0$) | Same geometry, no initial spin | Tips over: $z_{\text{cm,min}} = -1.0000\text{ m}$, $\max \lvert c(x)\rvert = 2.599 \times 10^{-13}$ |

The figure shows snapshots of the elastic chain, deformation and tip
motion of the crane, and the paths of both pendulum masses. The top's
center-of-mass height stays positive in the spinning run and drops
below the pivot in the non-spinning run. The inset shows the horizontal
motion of the spinning top's center of mass.

![Mechanical structures: 5-mass chain, cantilevered crane, constrained double pendulum, and 3D spinning top](pictures/mech_structures.png)

### 21.8.2 Energy conservation, Störmer–Verlet stability, and DAE pendulum

**Pendulum energy over 1000 periods ($\alpha_0 = 1.0\text{ rad}$, $T = 2.139138\text{ s}$, $100$ steps/period, $E_0 = 4.509634\text{ J/kg}$):**

| Method | $E_{\text{end}} / E_0$ | Extreme ratio | $\max \lvert E(t) - E_0\rvert / E_0$ |
|---|---:|---:|---:|
| Explicit Euler | 448.939838 | $E_{\max}/E_0 = 451.548499$ | — |
| Implicit Euler | 2.318e-18 | $E_{\min}/E_0 = 4.239 \times 10^{-23}$ | — |
| Crank–Nicolson | 0.99990014 | — | 1.718e-04 |
| Störmer–Verlet | 0.99935712 | — | 1.036e-03 |

Explicit Euler gains energy over time and Implicit Euler loses it.
Crank–Nicolson and Störmer–Verlet keep the energy close to its initial
value over all 1000 periods in this run. The right panel shows the
relative energy errors of these two methods on a finer scale.

![Nonlinear pendulum energy over 1000 periods across four integrators](pictures/mech_pendulum_energy.png)

**Störmer–Verlet stability limit vs. linearized Jacobian eigenvalues ($k = 100\text{ N/m}$, $m = 1\text{ kg}$):**

| $N$ | $\omega_{\max}$ (from $J$) | Closed-form $\omega_{\max}$ | $\tau_{\max}^{\text{theory}} = 2/\omega_{\max}$ (s) | $\tau_{\max}^{\text{emp}}$ (s) | Rel. diff. |
|---:|---:|---:|---:|---:|---:|
| 1 | 10.00000 | 10.00000 | 0.20000 | 0.20001 | 2.89e-05 |
| 2 | 16.18034 | 16.18034 | 0.12361 | 0.12361 | 2.65e-05 |
| 4 | 18.79385 | 18.79385 | 0.10642 | 0.10642 | 2.42e-05 |
| 8 | 19.65946 | 19.65946 | 0.10173 | 0.10173 | 2.20e-05 |
| 16 | 19.90944 | 19.90944 | 0.10045 | 0.10046 | 1.99e-05 |

The theoretical stability limit is $2/\omega_{\max}$, where
$\omega_{\max}$ is the largest natural frequency of the linearized chain.
To estimate the limit numerically, the demo adds a small displacement to
the equilibrium and runs 500 steps for each trial step size. It classifies
the trial as stable if the final displacement from equilibrium is finite
and has Euclidean norm below $10^{-2}\text{ m}$. The measured limits are
within $3\times 10^{-5}$ relative to the theoretical values for these
chains. The plot shows that the limit decreases as the chain gets longer.

![Störmer–Verlet maximum stable time step versus mass–spring chain length](pictures/mech_verlet_stability.png)

**Pendulum as DAE ($l = 1\text{ m}$, $m = 1\text{ kg}$, $\Delta t = 0.01\text{ s}$, $t \in [0, 10]\text{ s}$):**

| $\rho^\infty$ | Span reached | $\max \lvert c(x)\rvert$ | $\max \lvert\lambda(t) - \lambda_{\text{ref}}(t)\rvert$ |
|---:|---|---:|---:|
| 1.0 | Last converged step at $t = 4.46\text{ s}$ | 1.990e-13 | 4.314e+02 |
| 0.8 | $[0, 10.0]\text{ s}$ | 6.893e-11 | 4.879e-03 |

The reference multiplier $\lambda_{\text{ref}} = 3mgy/(2l^2)$ is the
analytical relation for a pendulum released horizontally from rest,
evaluated at the simulated vertical position $y$ for each run. Its
comparison with the computed multiplier shows that a small constraint
residual can coexist with a large error in the constraint force. For
$\rho^\infty = 1$, the multiplier oscillates and grows before Newton's
method fails. For $\rho^\infty = 0.8$, the solver reaches $10\text{ s}$
and the multiplier stays close to the reference. The upper panel displays
residuals below $10^{-16}$ at that level so they can be shown on a log
scale. The lower panel uses a symmetric logarithmic scale to show the
large excursions while keeping the scale linear near zero.

![DAE pendulum constraint residual and Lagrange multiplier for rho_inf = 1.0 vs 0.8](pictures/mech_dae_pendulum.png)
