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

int main()
{
  verifyBogackiShampineOrders();
  testNewtonFailureRecovery();
  testToleranceScaling();
  return 0;
}