#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numbers>
#include <string>
#include <vector>

#include "autodiff.hpp"
#include "explicitRK.hpp"
#include "implicitRK.hpp"
#include "nonlinfunc.hpp"
#include "timestepper.hpp"

using namespace ASC_ode;

class MassSpring : public NonlinearFunction
{
private:
  double mass;
  double stiffness;

public:
  MassSpring(double m, double k) : mass(m), stiffness(k) {}

  size_t dimX() const override { return 2; }
  size_t dimF() const override { return 2; }
  
  void evaluate (VectorView<double> x, VectorView<double> f) const override
  {
    f(0) = x(1);
    f(1) = -stiffness/mass*x(0);
  }
  
  void evaluateDeriv (VectorView<double> x, MatrixView<double> df) const override
  {
    df = 0.0;
    df(0,1) = 1;
    df(1,0) = -stiffness/mass;
  }
};

  class PendulumAD : public NonlinearFunction
  {
  private:
    double m_length;
    double m_gravity;

  public:
    PendulumAD(double length, double gravity=9.81)
      : m_length(length), m_gravity(gravity) {}

    size_t dimX() const override { return 2; }
    size_t dimF() const override { return 2; }

    void evaluate(VectorView<double> x, VectorView<double> f) const override
    {
      T_evaluate<double>(x, f);
    }

    void evaluateDeriv(VectorView<double> x, MatrixView<double> df) const override
    {
      Vector<AutoDiff<2>> x_ad(2);
      Vector<AutoDiff<2>> f_ad(2);

      x_ad(0) = Variable<0>(x(0));
      x_ad(1) = Variable<1>(x(1));
      T_evaluate<AutoDiff<2>>(x_ad, f_ad);

      for (size_t i = 0; i < 2; i++)
        for (size_t j = 0; j < 2; j++)
          df(i, j) = f_ad(i).deriv()[j];
    }

    template <typename T>
    void T_evaluate(VectorView<T> x, VectorView<T> f) const
    {
      using std::sin;
      f(0) = x(1);
      f(1) = -m_gravity/m_length*sin(x(0));
    }

    double energy(VectorView<double> y) const
    {
      //specific mechanical energy E = 0.5*(alpha')^2+(g/l)*(1-cos(alpha))
      return 0.5 * y(1) * y(1) + (m_gravity / m_length) * (1.0 - std::cos(y(0)));
    }
  };


class ArenstorfOrbit : public NonlinearFunction
{
  static constexpr double mu = 0.012277471;
  static constexpr double mu_hat = 1.0 - mu;
public:
  size_t dimX() const override { return 4; }
  size_t dimF() const override { return 4; }

  void evaluate(VectorView<double> x, VectorView<double> f) const override
  {
    const double d1x = x(0) + mu;
    const double d2x = x(0) - mu_hat;
    const double y = x(1);

    const double r1_sq = d1x * d1x + y * y;
    const double r2_sq = d2x * d2x + y * y;
    const double N1 = r1_sq * std::sqrt(r1_sq);
    const double N2 = r2_sq * std::sqrt(r2_sq);

    f(0) = x(2);
    f(1) = x(3);
    f(2) = x(0) + 2.0 * x(3) - mu_hat * d1x / N1 - mu * d2x / N2;
    f(3) = x(1) - 2.0 * x(2) - mu_hat * y / N1 - mu * y / N2;
  }

  void evaluateDeriv(VectorView<double> x, MatrixView<double> df) const override
  {
    const double d1x = x(0) + mu;
    const double d2x = x(0) - mu_hat;
    const double y = x(1);

    const double r1_sq = d1x * d1x + y * y;
    const double r2_sq = d2x * d2x + y * y;
    const double N1_5 = r1_sq * r1_sq * std::sqrt(r1_sq);
    const double N2_5 = r2_sq * r2_sq * std::sqrt(r2_sq);

    const double dFx_dx = 1.0 - mu_hat * (y * y - 2.0 * d1x * d1x) / N1_5
                              - mu * (y * y - 2.0 * d2x * d2x) / N2_5;
    const double dFx_dy = 3.0 * mu_hat * d1x * y / N1_5
                        + 3.0 * mu * d2x * y / N2_5;
    const double dFy_dy = 1.0 - mu_hat * (d1x * d1x - 2.0 * y * y) / N1_5
                              - mu * (d2x * d2x - 2.0 * y * y) / N2_5;

    df = 0.0;
    df(0, 2) = 1.0;
    df(1, 3) = 1.0;
    df(2, 0) = dFx_dx;
    df(2, 1) = dFx_dy;
    df(2, 3) = 2.0;
    df(3, 0) = dFx_dy;
    df(3, 1) = dFy_dy;
    df(3, 2) = -2.0;
  }
};

void verifyBogackiShampineOrders()
{
  std::cout << "====================================================================\n";
  std::cout << "     1. CONSTANT-STEP ORDER VERIFICATION OF BOGACKI-SHAMPINE (b & bhat)\n";
  std::cout << "====================================================================\n";

  auto rhs = std::make_shared<MassSpring>(1.0, 1.0);
  ExplicitRungeKutta bs_high(rhs, BS32a, BS32b, BS32c);    // order 3
  ExplicitRungeKutta bs_low(rhs, BS32a, BS32bhat, BS32c);  // order 2

  const double T = 2.0 * std::numbers::pi;

  auto measure = [&](const std::string& label, TimeStepper& stepper) {
    std::cout << "\n--- " << label << " ---\n";
    std::cout << std::left << std::setw(10) << "N"
              << std::setw(15) << "tau"
              << std::setw(16) << "L2 Error"
              << std::setw(10) << "Order p" << "\n";
    std::cout << std::string(51, '-') << "\n";

    double prev_err = 0.0;
    for (int k = 4; k <= 12; ++k)
    {
      const int N = 1 << k;
      const double tau = T / N;
      Vector<> y = { 1.0, 0.0 };
      for (int i = 0; i < N; ++i)
        stepper.doStep(tau, y);

      const double err = std::hypot(y(0) - 1.0, y(1) - 0.0);
      std::cout << std::left << std::setw(10) << N
                << std::scientific << std::setprecision(4)
                << std::setw(15) << tau
                << std::setw(16) << err;
      if (k > 4)
      {
        const double p = std::log2(prev_err / err);
        std::cout << std::fixed << std::setprecision(2) << std::setw(10) << p;
      }
      std::cout << "\n";
      prev_err = err;
    }
  };

  measure("Bogacki-Shampine b (expected p = 3)", bs_high);
  measure("Bogacki-Shampine bhat (expected p = 2)", bs_low);
}

void testNewtonFailureRecovery()
{
  std::cout << "\n====================================================================\n";
  std::cout << "     PAIRED IMPLICIT STEPPER & NEWTON NON-CONVERGENCE RECOVERY\n";
  std::cout << "====================================================================\n";

  // Large amplitude pendulum (alpha_0 = 2.8 rad) with overly aggressive initial tau = 2.5
  // forces NewtonSolver to fail on the initial attempt, triggering rollback & tau-halving.
  auto rhs = std::make_shared<PendulumAD>(1.0, 9.81);
  auto ie = std::make_shared<ImplicitEuler>(rhs);
  auto cn = std::make_shared<CrankNicolson>(rhs);
  PairedTimeStepper paired(rhs, ie, cn, 1);

  Vector<> y = { 2.8, 0.0 };
  const double tend = 5.0;
  const double tau0 = 2.5; // deliberately too large for Newton convergence
  const double tol = 1e-4;

  auto stats = SolveODE_Adaptive(paired, tend, tau0, tol, y);
  std::cout << "Pendulum (ImplicitEuler + CrankNicolson) from tau0 = " << tau0 << ":\n"
            << "  Accepted steps: " << stats.accepted_steps
            << ", Rejected steps (including Newton failures): " << stats.rejected_steps
            << ", Final state y(5) = (" << std::fixed << std::setprecision(6)
            << y(0) << ", " << y(1) << ")\n";
}

void testToleranceScaling()
{
  std::cout << "\n====================================================================\n";
  std::cout << "     3. ADAPTIVE STEP-SIZE CONTROL: END-TIME ERROR VS. TOLERANCE\n";
  std::cout << "====================================================================\n";

  auto rhs = std::make_shared<MassSpring>(1.0, 1.0);
  ExplicitRungeKutta bs32(rhs, BS32a, BS32b, BS32bhat, BS32c, BS32order);

  const double T = 2.0 * std::numbers::pi;
  std::ofstream out("output_adaptive_tol_scaling.txt");
  out << "# tol  end_error  accepted_steps  rejected_steps\n";

  std::cout << std::left << std::setw(14) << "tol"
            << std::setw(16) << "Error at T"
            << std::setw(14) << "err / tol"
            << std::setw(12) << "Slope"
            << std::setw(12) << "Accepted"
            << std::setw(12) << "Rejected" << "\n";
  std::cout << std::string(80, '-') << "\n";

  double prev_tol = 0.0;
  double prev_err = 0.0;

  for (double tol : { 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8 })
  {
    Vector<> y = { 1.0, 0.0 };
    auto stats = SolveODE_Adaptive(bs32, T, 0.5, tol, y);
    const double err = std::hypot(y(0) - 1.0, y(1) - 0.0);

    out << std::scientific << std::setprecision(8)
        << tol << "  " << err << "  "
        << stats.accepted_steps << "  " << stats.rejected_steps << "\n";

    std::cout << std::scientific << std::setprecision(2) << std::left << std::setw(14) << tol
              << std::setprecision(4) << std::setw(16) << err
              << std::setw(14) << (err / tol);

    if (prev_tol > 0.0)
    {
      const double slope = std::log(prev_err / err) / std::log(prev_tol / tol);
      std::cout << std::fixed << std::setprecision(3) << std::setw(12) << slope;
    }
    else
    {
      std::cout << std::setw(12) << "-";
    }

    std::cout << std::setw(12) << stats.accepted_steps
              << std::setw(12) << stats.rejected_steps << "\n";

    prev_tol = tol;
    prev_err = err;
  }
}

void solveArenstorfOrbit()
{
  std::cout << "\n====================================================================\n";
  std::cout << "  4. ARENSTORF ORBIT: ADAPTIVE BS32 VS. CONSTANT-STEP RK4\n";
  std::cout << "====================================================================\n";

  auto rhs = std::make_shared<ArenstorfOrbit>();
  const double T = 17.0652166;
  const double earth_moon_km = 384000.0;
  const double x1_0 = 0.994;
  const double x2_0 = 0.0;
  const double v1_0 = 0.0;
  const double v2_0 = -2.0015851063790825;

  auto posErrorKm = [&](const Vector<>& y) {
    return earth_moon_km * std::hypot(y(0) - x1_0, y(1) - x2_0);
  };

  // --- Adaptive Bogacki-Shampine 3(2) ---
  ExplicitRungeKutta bs32(rhs, BS32a, BS32b, BS32bhat, BS32c, BS32order);
  const double tol = 5e-8; // achieves < 1 km accuracy at t = T
  Vector<> y_adapt = { x1_0, x2_0, v1_0, v2_0 };

  std::ofstream out_adapt("output_arenstorf_adaptive.txt");
  out_adapt << "# t  tau  x1  x2  v1  v2\n";
  double t_prev = 0.0;
  double tau_min = 1e9;
  double tau_max = 0.0;

  auto stats = SolveODE_Adaptive(bs32, T, 1e-4, tol, y_adapt,
    [&](double t, VectorView<double> y) {
      const double dt = t - t_prev;
      if (dt > 0.0)
      {
        tau_min = std::min(tau_min, dt);
        tau_max = std::max(tau_max, dt);
        out_adapt << std::scientific << std::setprecision(12)
                  << t << "  " << dt << "  "
                  << y(0) << "  " << y(1) << "  " << y(2) << "  " << y(3) << "\n";
      }
      t_prev = t;
    });

  const double err_adapt_km = posErrorKm(y_adapt);
  std::cout << "Adaptive Bogacki-Shampine (tol = " << std::scientific << std::setprecision(1) << tol << "):\n"
            << "  Accepted steps: " << stats.accepted_steps
            << ", Rejected steps: " << stats.rejected_steps << "\n"
            << "  Step size range: [" << std::setprecision(3) << tau_min
            << ", " << tau_max << "]\n"
            << "  Position error at T: " << std::fixed << std::setprecision(4)
            << err_adapt_km << " km (target: < 1.0 km)\n";

  // --- Constant-step Classical RK4 comparison ---
  ExplicitRungeKutta rk4(rhs, RK4a, RK4b, RK4c);

  auto evalRK4 = [&](int N, const std::string& filename = "") {
    const double tau = T / N;
    Vector<> y = { x1_0, x2_0, v1_0, v2_0 };
    std::ofstream out;
    if (!filename.empty())
    {
      out.open(filename);
      out << "# t  x1  x2  v1  v2\n";
      out << std::scientific << std::setprecision(12)
          << 0.0 << "  " << y(0) << "  " << y(1) << "  " << y(2) << "  " << y(3) << "\n";
    }
    const int stride = std::max(1, N / 2500);
    for (int i = 0; i < N; ++i)
    {
      rk4.doStep(tau, y);
      if (out.is_open() && ((i + 1) % stride == 0 || i + 1 == N))
      {
        out << std::scientific << std::setprecision(12)
            << (i + 1) * tau << "  " << y(0) << "  " << y(1) << "  " << y(2) << "  " << y(3) << "\n";
      }
    }
    return posErrorKm(y);
  };

  //first evaluate RK4 with the exact same step count as adaptive BS32
  const double err_rk4_equal = evalRK4(stats.accepted_steps, "output_arenstorf_rk4_equal_steps.txt");
  std::cout << "\nConstant-step RK4 with equal step budget (N = " << stats.accepted_steps << "):\n"
            << "  Position error at T: " << std::fixed << std::setprecision(2)
            << err_rk4_equal << " km\n";

  //bracket and bisect to find the minimum constant N needed by RK4 for <= 1 km accuracy
  int n_low = stats.accepted_steps;
  int n_high = n_low * 2;
  while (evalRK4(n_high) > 1.0)
  {
    n_low = n_high;
    n_high *= 2;
  }

  for (int it = 0; it < 14; ++it)
  {
    const int n_mid = n_low + (n_high - n_low) / 2;
    if (evalRK4(n_mid) <= 1.0)
      n_high = n_mid;
    else
      n_low = n_mid;
  }

  const double err_rk4_min = evalRK4(n_high, "output_arenstorf_rk4_1km.txt");
  std::cout << "\nMinimum constant-step RK4 for <= 1.0 km accuracy:\n"
            << "  Required constant steps N_RK4 = " << n_high
            << " (tau = " << std::scientific << std::setprecision(4) << (T / n_high) << ")\n"
            << "  Position error at T: " << std::fixed << std::setprecision(4)
            << err_rk4_min << " km\n"
            << "  Speedup factor (N_RK4 / N_BS32): " << std::setprecision(1)
            << static_cast<double>(n_high) / stats.accepted_steps << "x fewer steps\n";
}

int main()
{
  verifyBogackiShampineOrders();
  testNewtonFailureRecovery();
  testToleranceScaling();
  solveArenstorfOrbit();
  return 0;
}