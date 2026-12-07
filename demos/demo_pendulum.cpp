#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numbers>
#include <string>
#include <vector>

#include <autodiff.hpp>
#include <nonlinfunc.hpp>
#include <timestepper.hpp>


namespace ASC_ode
{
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
} // namespace ASC_ode

using namespace ASC_ode;

void verifyJacobian(const PendulumAD& pendulum, double length, double gravity)
{
  std::cout << "=== 1. Verification of AutoDiff Jacobian vs Analytic & NumDiff ===\n";

  std::vector<Vector<double>> test_states = {
    { 0.0, 0.0 },
    { 0.5, -1.2 },
    { std::numbers::pi / 3.0, 2.0 },
    { 2.5, 0.7 }
  };

  const double eps = 1e-7;

  for (const auto& x : test_states)
  {
    Matrix<double> df_ad(2, 2);
    pendulum.evaluateDeriv(x, df_ad);

    // Exact analytic Jacobian: [[0, 1], [-(g/l)*cos(x0), 0]]
    Matrix<double> df_exact(2, 2);
    df_exact = 0.0;
    df_exact(0, 1) = 1.0;
    df_exact(1, 0) = -(gravity / length) * std::cos(x(0));

    // Central finite difference Jacobian
    Matrix<double> df_num(2, 2);
    Vector<double> xl(2), xr(2), fl(2), fr(2);
    for (size_t j = 0; j < 2; j++)
    {
      xl = x;
      xr = x;
      xl(j) -= eps;
      xr(j) += eps;
      pendulum.evaluate(xl, fl);
      pendulum.evaluate(xr, fr);
      for (size_t i = 0; i < 2; i++)
        df_num(i, j) = (fr(i) - fl(i)) / (2.0 * eps);
    }

    double err_exact = 0.0;
    double err_num = 0.0;
    for (size_t i = 0; i < 2; i++)
      for (size_t j = 0; j < 2; j++)
      {
        err_exact = std::max(err_exact, std::abs(df_ad(i, j) - df_exact(i, j)));
        err_num   = std::max(err_num,   std::abs(df_ad(i, j) - df_num(i, j)));
      }

    std::cout << std::fixed << std::setprecision(4)
              << "x = (" << x(0) << ", " << x(1) << ")"
              << std::scientific << std::setprecision(3)
              << " | max|J_AD - J_exact| = " << err_exact
              << " | max|J_AD - J_num| = " << err_num << "\n";
  }
}

void runPendulumSimulation(const std::string& name,
                           TimeStepper& stepper,
                           const PendulumAD& pendulum,
                           VectorView<double> y0,
                           double tend,
                           int steps,
                           const std::string& filename = "")
{
  const double tau = tend / steps;
  Vector<double> y(y0);
  const double E0 = pendulum.energy(y);

  std::ofstream outfile;
  if (!filename.empty())
  {
    outfile.open(filename);
    outfile << std::setprecision(12)
            << 0.0 << " " << y(0) << " " << y(1) << "\n";
  }

  for (int i = 0; i < steps; i++)
  {
    stepper.doStep(tau, y);
    if (outfile.is_open())
    {
      outfile << std::setprecision(12)
              << (i + 1) * tau << " " << y(0) << " " << y(1) << "\n";
    }
  }

  const double ET = pendulum.energy(y);
  std::cout << std::left << std::setw(16) << name
            << std::fixed << std::setprecision(6)
            << "alpha(T) = " << std::setw(11) << y(0)
            << "alpha'(T) = " << std::setw(11) << y(1)
            << std::scientific << std::setprecision(3)
            << "E(T)/E(0) = " << (ET / E0) << "\n";
}

int main()
{
  const double length = 1.0;
  const double gravity = 9.81;
  auto pendulum = std::make_shared<PendulumAD>(length, gravity);

  // 1. Verify AutoDiff Jacobian values
  verifyJacobian(*pendulum, length, gravity);

  // 2. Test time-stepping with large-amplitude nonlinear initial condition (alpha_0 = 2.0 rad ~ 115 deg)
  std::cout << "\n=== 2. Time-Stepping Nonlinear Pendulum (T = 10.0, N = 1000) ===\n";
  Vector<double> y0 = { 2.0, 0.0 };
  const double tend = 10.0;
  const int steps = 1000;

  ExplicitEuler ee(pendulum);
  ImplicitEuler ie(pendulum);
  CrankNicolson cn(pendulum);
  ImprovedEuler impe(pendulum);

  runPendulumSimulation("ExplicitEuler", ee,   *pendulum, y0, tend, steps);
  runPendulumSimulation("ImplicitEuler", ie,   *pendulum, y0, tend, steps);
  runPendulumSimulation("ImprovedEuler", impe, *pendulum, y0, tend, steps);
  runPendulumSimulation("CrankNicolson", cn,   *pendulum, y0, tend, steps, "output_pendulum_cn.txt");

  return 0;
}