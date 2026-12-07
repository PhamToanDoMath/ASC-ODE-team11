
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numbers>
#include <string>
#include <vector>
#include <memory>

#include <nonlinfunc.hpp>
#include <timestepper.hpp>
#include <implicitRK.hpp>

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

struct SimResult
{
  std::string method;
  double tend;
  int steps;
  double tau;
  double y0_final;
  double y1_final;
  double l2_error;
  double energy_ratio;
};

SimResult runSimulation(const std::string& name,
                        TimeStepper& stepper,
                        double tend,
                        int steps,
                        const std::string& filename = "")
{
  const double tau = tend / steps;
  Vector<> y = { 1.0, 0.0 }; //initial condition

  std::ofstream outfile;
  if (!filename.empty())
  {
    outfile.open(filename);
    outfile << std::setprecision(12)
            << 0.0 << "  " << y(0) << " " << y(1) << "\n";
  }

  for (int i = 0; i < steps; i++)
  {
    stepper.doStep(tau, y);
    if (outfile.is_open())
    {
      outfile << std::setprecision(12)
              << (i + 1) * tau << "  " << y(0) << " " << y(1) << "\n";
    }
  }

  // Exact solution for m = 1, k = 1, y(0) = (1, 0): y(t) = (cos(t), -sin(t))
  const double exact_y0 = std::cos(tend);
  const double exact_y1 = -std::sin(tend);
  const double err = std::hypot(y(0) - exact_y0, y(1) - exact_y1);
  const double energy0 = 0.5;
  const double energyT = 0.5 * (y(0) * y(0) + y(1) * y(1));

  return { name, tend, steps, tau, y(0), y(1), err, energyT / energy0 };
}

void runOrderMeasurement(std::shared_ptr<NonlinearFunction> rhs)
{
  ExplicitEuler explicitEuler(rhs);
  ImplicitEuler implicitEuler(rhs);
  ImprovedEuler improvedEuler(rhs);
  CrankNicolson crankNicolson(rhs);

  std::vector<std::pair<std::string, TimeStepper*>> methods = {
    {"ExplicitEuler", &explicitEuler},
    {"ImplicitEuler", &implicitEuler},
    {"ImprovedEuler", &improvedEuler},
    {"CrankNicolson", &crankNicolson}
  };

  const double T = 2.0 * std::numbers::pi;

  std::cout << "\n====================================================================\n";
  std::cout << "  MEASUREMENT OF CONVERGENCE ORDER p (T = 2*pi, exact y(T) = (1, 0))\n";
  std::cout << "====================================================================\n";

  for (auto& [name, stepper] : methods)
  {
    std::cout << "\n--- Method: " << name << " ---\n";
    std::cout << std::left << std::setw(8)  << "N"
              << std::setw(14) << "tau"
              << std::setw(16) << "L2 Error"
              << std::setw(12) << "Order p" << "\n";
    std::cout << std::string(50, '-') << "\n";

    double prev_err = 0.0;

    for (int k = 4; k <= 12; ++k)
    {
      const int N = 1 << k; // N = 2^4, 2^5, ..., 2^12
      SimResult res = runSimulation(name, *stepper, T, N);

      std::cout << std::left << std::setw(8) << N
                << std::scientific << std::setprecision(4)
                << std::setw(14) << res.tau
                << std::setw(16) << res.l2_error;

      if (k > 4)
      {
        double p = std::log2(prev_err / res.l2_error);
        std::cout << std::fixed << std::setprecision(2) << std::setw(12) << p;
      }
      std::cout << "\n";

      prev_err = res.l2_error;
    }
  }
}


//main()
#ifndef CATCH_CONFIG_MAIN
int main(int argc, char* argv[])
{
  auto rhs = std::make_shared<MassSpring>(1.0, 1.0);

  ExplicitEuler explicitEuler(rhs);
  ImplicitEuler implicitEuler(rhs);
  CrankNicolson crankNicolson(rhs);
  ImprovedEuler improvedEuler(rhs);

  // 2-stage Gauss-Legendre (tabulated Butcher tableau)
  ImplicitRungeKutta gauss2(rhs, Gauss2a, Gauss2b, Gauss2c);

  // 3-stage Gauss-Legendre (points tabulated, compute a and b)
  auto [Gauss3a, Gauss3b] = computeABfromC(Gauss3c);
  ImplicitRungeKutta gauss3(rhs, Gauss3a, Gauss3b, Gauss3c);

  /*
  // Gauss-Legendre of arbitrary order
  int stages = 5;
  Vector<> c(stages), b1(stages);
  GaussLegendre(c, b1);
  auto [a, b] = computeABfromC(c);
  ImplicitRungeKutta stepper(rhs, a, b, c);

  // Radau IIA of arbitrary order
  int stages = 5;
  Vector<> c(stages), b1(stages);
  GaussRadau(c, b1);
  auto [a, b] = computeABfromC(c);
  ImplicitRungeKutta stepper(rhs, a, b, c);
  */

  runSimulation("Gauss3", gauss3, 4.0 * std::numbers::pi, 100, "output_test_ode.txt");

  bool write_comparison_files = (argc > 1 && std::string(argv[1]) == "--compare");

  struct CaseConfig { double tend; std::string label; std::vector<int> step_counts; };
  std::vector<CaseConfig> configs = {
    { 4.0 * std::numbers::pi,  "4pi",  { 50, 100, 400, 2000 } },
    { 40.0 * std::numbers::pi, "40pi", { 500, 1000, 2000, 8000 } }
  };

  std::cout << std::left << std::setw(16) << "Method"
            << std::setw(8)  << "T"
            << std::setw(8)  << "Steps"
            << std::setw(12) << "tau"
            << std::setw(14) << "y0(T)"
            << std::setw(14) << "y1(T)"
            << std::setw(14) << "L2_Error"
            << std::setw(14) << "E(T)/E(0)" << "\n"
            << std::string(100, '-') << "\n";

  for (const auto& cfg : configs)
  {
    for (int N : cfg.step_counts)
    {
      auto fname = [&](const std::string& m) {
        return write_comparison_files
          ? ("output_" + m + "_T" + cfg.label + "_N" + std::to_string(N) + ".txt")
          : std::string("");
      };

      std::vector<SimResult> results = {
        runSimulation("ExplicitEuler", explicitEuler, cfg.tend, N, fname("ee")),
        runSimulation("ImplicitEuler", implicitEuler, cfg.tend, N, fname("ie")),
        runSimulation("CrankNicolson", crankNicolson, cfg.tend, N, fname("cn")),
        runSimulation("ImprovedEuler", improvedEuler, cfg.tend, N, fname("impe"))
      };

      for (const auto& r : results)
      {
        std::cout << std::left << std::setw(16) << r.method
                  << std::setw(8)  << cfg.label
                  << std::setw(8)  << r.steps
                  << std::scientific << std::setprecision(4)
                  << std::setw(12) << r.tau
                  << std::fixed << std::setprecision(6)
                  << std::setw(14) << r.y0_final
                  << std::setw(14) << r.y1_final
                  << std::scientific << std::setprecision(4)
                  << std::setw(14) << r.l2_error
                  << std::setw(14) << r.energy_ratio << "\n";
      }
      std::cout << std::string(100, '-') << "\n";
    }
  }

  runOrderMeasurement(rhs);

  return 0;
}
#endif

//automatic testing with catch2
#ifdef CATCH_CONFIG_MAIN
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

TEST_CASE("Convergence order verification", "[ode][order]")
{
  auto rhs = std::make_shared<MassSpring>(1.0, 1.0);
  const double T = 2.0 * std::numbers::pi;

  ExplicitEuler ee(rhs);
  ImplicitEuler ie(rhs);
  ImprovedEuler impe(rhs);
  CrankNicolson cn(rhs);

  auto get_order = [&](TimeStepper& stepper, double expected_p) {
    double err1 = runSimulation("test", stepper, T, 256).l2_error;
    double err2 = runSimulation("test", stepper, T, 512).l2_error;
    double p = std::log2(err1 / err2);
    REQUIRE_THAT(p, Catch::Matchers::WithinAbs(expected_p, 0.1));
  };

  SECTION("Explicit Euler Order 1") { get_order(ee, 1.0); }
  SECTION("Implicit Euler Order 1") { get_order(ie, 1.0); }
  SECTION("Improved Euler Order 2") { get_order(impe, 2.0); }
  SECTION("Crank-Nicolson Order 2") { get_order(cn, 2.0); }
}
#endif