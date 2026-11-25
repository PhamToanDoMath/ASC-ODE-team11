# Exercise 17.4.1 Report — Implicit Euler, Crank-Nicolson, and Mass-Spring Comparison

This report covers the first three tasks of **Section 17.4.1 (Coding the Implicit Euler Method)** from *Introduction to Scientific Computing*:
1. Testing the **Implicit Euler** method on the mass-spring system.
2. Implementing the **Crank-Nicolson** method using the function algebra and `NewtonSolver`.
3. Comparing **Explicit Euler**, **Implicit Euler**, and **Crank-Nicolson** (alongside **Improved Euler**) across multiple step sizes $\tau$ and integration horizons $T$.


---

## 1. Quantitative Results Across Methods and Time-Steps

### 1.1 Short/Medium Horizon: $T = 4\pi$ (2 Full Oscillations), Exact $y(T) = (1, 0)$

|Steps $N$ | Step Size $\tau$ | Method | $y_0(T)$ | $y_1(T)$ | State Error $\|y_N - y(T)\|_2$ | Energy Ratio $E(T)/E(0)$ |
| ---: | ---: | :--- | ---: | ---: | ---: | ---: |
| **50** | $2.5133 \times 10^{-1}$ | Explicit Euler | $4.474525$ | $1.166350$ | $3.6651 \times 10^{0}$ | $21.382$ |
| **50** | $2.5133 \times 10^{-1}$ | Implicit Euler | $0.209268$ | $0.054549$ | $7.9261 \times 10^{-1}$ | $0.04677$ |
| **50** | $2.5133 \times 10^{-1}$ | **Crank-Nicolson** | $0.997854$ | $0.065480$ | $6.5515 \times 10^{-2}$ | **$1.0000$** |
| **50** | $2.5133 \times 10^{-1}$ | Improved Euler | $1.016622$ | $-0.132633$ | $1.3367 \times 10^{-1}$ | $1.0511$ |
| **100** | $1.2566 \times 10^{-1}$ | Explicit Euler | $2.184202$ | $0.143329$ | $1.1928 \times 10^{0}$ | $4.7913$ |
| **100** | $1.2566 \times 10^{-1}$ | Implicit Euler | $0.455870$ | $0.029915$ | $5.4495 \times 10^{-1}$ | $0.20871$ |
| **100** | $1.2566 \times 10^{-1}$ | **Crank-Nicolson** | $0.999864$ | $0.016497$ | $1.6497 \times 10^{-2}$ | **$1.0000$** |
| **100** | $1.2566 \times 10^{-1}$ | Improved Euler | $1.002578$ | $-0.033013$ | $3.3113 \times 10^{-2}$ | $1.0063$ |
| **400** | $3.1416 \times 10^{-2}$ | Explicit Euler | $1.218093$ | $0.005033$ | $2.1815 \times 10^{-1}$ | $1.4838$ |
| **400** | $3.1416 \times 10^{-2}$ | Implicit Euler | $0.820942$ | $0.003392$ | $1.7909 \times 10^{-1}$ | $0.67396$ |
| **400** | $3.1416 \times 10^{-2}$ | **Crank-Nicolson** | $0.999999$ | $0.001033$ | $1.0334 \times 10^{-3}$ | **$1.0000$** |
| **400** | $3.1416 \times 10^{-2}$ | Improved Euler | $1.000047$ | $-0.002067$ | $2.0671 \times 10^{-3}$ | $1.0001$ |
| **2000** | $6.2832 \times 10^{-3}$ | Explicit Euler | $1.040267$ | $0.000172$ | $4.0268 \times 10^{-2}$ | $1.0822$ |
| **2000** | $6.2832 \times 10^{-3}$ | Implicit Euler | $0.961291$ | $0.000159$ | $3.8709 \times 10^{-2}$ | $0.92408$ |
| **2000** | $6.2832 \times 10^{-3}$ | **Crank-Nicolson** | $1.000000$ | $0.000041$ | $4.1341 \times 10^{-5}$ | **$1.0000$** |
| **2000** | $6.2832 \times 10^{-3}$ | Improved Euler | $1.000000$ | $-0.000083$ | $8.2683 \times 10^{-5}$ | $1.0000$ |

### 1.2 Long-Time Integration: $T = 40\pi$ (20 Full Oscillations), Exact $y(T) = (1, 0)$

| Steps $N$ | Step Size $\tau$ | Method | $y_0(T)$ | $y_1(T)$ | State Error $\|y_N - y(T)\|_2$ | Energy Ratio $E(T)/E(0)$ |
| ---: | ---: | :--- | ---: | ---: | ---: | ---: |
| **500** | $2.5133 \times 10^{-1}$ | Explicit Euler | $-3.71 \times 10^{6}$ | $2.49 \times 10^{6}$ | $4.4691 \times 10^{6}$ | $1.9972 \times 10^{13}$ |
| **500** | $2.5133 \times 10^{-1}$ | Implicit Euler | $-0.000000$ | $0.000000$ | $1.0000 \times 10^{0}$ | $5.0069 \times 10^{-14}$ |
| **500** | $2.5133 \times 10^{-1}$ | **Crank-Nicolson** | $0.792884$ | $0.609373$ | $6.4361 \times 10^{-1}$ | **$1.0000$** |
| **500** | $2.5133 \times 10^{-1}$ | Improved Euler | $0.346535$ | $-1.235371$ | $1.3976 \times 10^{0}$ | $1.6462$ |
| **2000** | $6.2832 \times 10^{-2}$ | Explicit Euler | $50.723977$ | $8.445005$ | $5.0436 \times 10^{1}$ | $2.6442 \times 10^{3}$ |
| **2000** | $6.2832 \times 10^{-2}$ | Implicit Euler | $0.019183$ | $0.003194$ | $9.8082 \times 10^{-1}$ | $3.7818 \times 10^{-4}$ |
| **2000** | $6.2832 \times 10^{-2}$ | **Crank-Nicolson** | $0.999147$ | $0.041305$ | $4.1314 \times 10^{-2}$ | **$1.0000$** |
| **2000** | $6.2832 \times 10^{-2}$ | Improved Euler | $1.000482$ | $-0.082814$ | $8.2815 \times 10^{-2}$ | $1.0078$ |
| **8000** | $1.5708 \times 10^{-2}$ | Explicit Euler | $2.682597$ | $0.027723$ | $1.6828 \times 10^{0}$ | $7.1971$ |
| **8000** | $1.5708 \times 10^{-2}$ | Implicit Euler | $0.372733$ | $0.003852$ | $6.2728 \times 10^{-1}$ | $0.13894$ |
| **8000** | $1.5708 \times 10^{-2}$ | **Crank-Nicolson** | $0.999997$ | $0.002584$ | $2.5838 \times 10^{-3}$ | **$1.0000$** |
| **8000** | $1.5708 \times 10^{-2}$ | Improved Euler | $1.000048$ | $-0.005168$ | $5.1678 \times 10^{-3}$ | $1.0001$ |

---

## 2. Visual Comparison

### Time Evolution ($T = 4\pi$)
![Time Evolution Comparison](docs/pictures/comparison_time_evolution.png)

### Phase-Space Portraits Across Step Sizes and Horizons
![Phase Portrait Comparison](docs/pictures/comparison_phase_portraits.png)

### Long-Time Energy Drift ($T = 40\pi$) and Convergence Scaling ($T = 4\pi$)
![Energy and Error Comparison](docs/pictures/comparison_energy_and_error.png)

---

## 3. Key Observations & Mathematical Explanation

Because the linear mass-spring system has purely imaginary eigenvalues $\lambda = \pm i\omega$ (with $\omega = \sqrt{k/m} = 1$), each method's behavior is completely governed by its **stability amplification factor** $R(z)$ evaluated at $z = i\tau$:

1. **Artificial Energy Growth in Explicit Euler ($|R(i\tau)| > 1$):**
   - Amplification factor: $R_{\text{EE}}(i\tau) = 1 + i\tau \implies |R_{\text{EE}}(i\tau)|^2 = 1 + \tau^2 > 1$.
   - Every step multiplies mechanical energy by $(1 + \tau^2)$, producing $E_N / E_0 = (1 + \tau^2)^N \approx e^{\tau T}$.
   - In phase space, Explicit Euler **spirals outward**. Over $T = 40\pi$ with $N = 2000$ ($\tau \approx 0.0628$), energy grows by **$2,644\times$** (amplitude $> 51$), and at $N = 500$ it blows up to $2 \times 10^{13}$.

2. **Numerical Damping in Implicit Euler ($|R(i\tau)| < 1$):**
   - Amplification factor: $R_{\text{IE}}(i\tau) = \frac{1}{1 - i\tau} \implies |R_{\text{IE}}(i\tau)|^2 = \frac{1}{1 + \tau^2} < 1$.
   - Every step divides mechanical energy by $(1 + \tau^2)$, giving $E_N / E_0 = (1 + \tau^2)^{-N} \approx e^{-\tau T}$.
   - Implicit Euler is unconditionally stable (never blows up even for large $\tau$), but **spirals inward** toward the origin $(0, 0)$, damping the oscillation almost completely over long times ($E(T)/E(0) = 3.78 \times 10^{-4}$ at $T = 40\pi, N = 2000$).

3. **Exact Energy Conservation in Crank-Nicolson ($|R(i\tau)| = 1$):**
   - Amplification factor:
     $$
     R_{\text{CN}}(i\tau) = \frac{1 + i\tau/2}{1 - i\tau/2}
     \implies
     |R_{\text{CN}}(i\tau)|^2 = \frac{1 + \tau^2/4}{1 + \tau^2/4} = 1 \quad \forall \tau > 0.
     $$
   - Because $R_{\text{CN}}$ maps the imaginary axis onto the unit circle, **Crank-Nicolson preserves the quadratic energy $E(t) = \frac{1}{2}(y_0^2 + y_1^2)$ to machine precision ($E(T)/E(0) = 1.0000$) for every time-step $\tau$**, keeping the phase portrait strictly on the unit circle even after 20 periods.

4. **Order of Accuracy ($\mathcal{O}(\tau)$ vs. $\mathcal{O}(\tau^2)$) and Phase Dispersion:**
   - **First-order ($\mathcal{O}(\tau)$):** Explicit Euler and Implicit Euler reduce their error linearly when $\tau$ is refined: reducing $\tau$ by $5\times$ ($N = 400 \to 2000$ at $T = 4\pi$) shrinks the error by $\approx 5.42\times$ (Explicit) and $\approx 4.63\times$ (Implicit), approaching $5^1 = 5$.
   - **Second-order ($\mathcal{O}(\tau^2)$):** Crank-Nicolson and Improved Euler reduce their error quadratically: reducing $\tau$ by $4\times$ ($N = 100 \to 400$) shrinks Crank-Nicolson's error by **$15.96\times \approx 4^2$**, and reducing $\tau$ by $5\times$ ($N = 400 \to 2000$) shrinks it by **$25.00\times = 5^2$** ($1.0334 \times 10^{-3} \to 4.1341 \times 10^{-5}$).
   - **Pure phase lag in Crank-Nicolson:** Since Crank-Nicolson has zero amplitude error, its entire error on harmonic oscillators comes from phase dispersion: $\arg R_{\text{CN}}(i\tau) = 2\arctan(\tau/2) = \tau - \frac{\tau^3}{12} + \mathcal{O}(\tau^5) < \tau$ (phase lags slightly behind the exact oscillation, visible at coarse $T = 40\pi, N = 500$ where $y(T) = (0.793, 0.609)$ still lies on the unit circle!). By contrast, Improved Euler advances slightly in phase ($\arg R_{\text{ImpE}}(i\tau) \approx \tau + \frac{\tau^3}{6}$, so $y_1(T) < 0$ vs. Crank-Nicolson's $y_1(T) > 0$) and has $2\times$ larger error constant plus a slow fourth-order amplitude drift ($|R_{\text{ImpE}}(i\tau)|^2 = 1 + \frac{\tau^4}{4}$).

---

## 4. Reproducing the Results

From the `build/` directory:

```bash
cmake --build . --target test_ode
./test_ode --compare
python ../demos/compare_methods.py
```
