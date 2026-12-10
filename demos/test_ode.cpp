
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numbers>
#include <string>
#include <vector>
#include <memory>
#include <algorithm>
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

void runOrderMeasurement(
    std::shared_ptr<NonlinearFunction> rhs,
    const std::vector<std::pair<std::string, TimeStepper*>>& rkMethods,
    std::ostream* csv = nullptr)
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
  if (csv)
    *csv << "method,N,tau,error\n" << std::setprecision(16);
  methods.insert(methods.end(), rkMethods.begin(), rkMethods.end());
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

      if (csv)
        *csv << name << ',' << N << ',' << res.tau << ',' << res.l2_error << '\n';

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

  // Use the tabulated coefficients for the two-stage Gauss-Legendre method.
  ImplicitRungeKutta gauss2(rhs, Gauss2a, Gauss2b, Gauss2c);

  // Construct the two-stage Radau IIA tableau from its collocation nodes.
  Vector<> radau2c = {1.0 / 3.0, 1.0};
  auto [radau2a, radau2b] = computeABfromC(radau2c);
  ImplicitRungeKutta radau2(rhs, radau2a, radau2b, radau2c);

    // Report the largest coefficient errors in a reconstructed Butcher tableau.
  auto checkTableau = [](const std::string& name, const Matrix<>& a,
                         const Vector<>& b, const Matrix<>& referenceA,
                         const Vector<>& referenceB)
  {
    double maxErrorA = 0.0;
    double maxErrorB = 0.0;

    for (size_t i = 0; i < b.size(); ++i)
    {
      maxErrorB = std::max(maxErrorB, std::abs(b(i) - referenceB(i)));
      for (size_t j = 0; j < b.size(); ++j)
        maxErrorA = std::max(maxErrorA, std::abs(a(i, j) - referenceA(i, j)));
    }

    std::cout << name << std::scientific << std::setprecision(3)
              << "  max error in A = " << maxErrorA
              << "  max error in b = " << maxErrorB << '\n';
  };

  auto [computedGauss2a, computedGauss2b] = computeABfromC(Gauss2c);
  checkTableau("Gauss-Legendre 2", computedGauss2a, computedGauss2b,
               Gauss2a, Gauss2b);

  const Matrix<> referenceRadau2a = {{5.0 / 12.0, -1.0 / 12.0},
                                     {3.0 / 4.0,   1.0 / 4.0}};
  const Vector<> referenceRadau2b = {3.0 / 4.0, 1.0 / 4.0};
  checkTableau("Radau IIA 2", radau2a, radau2b,
               referenceRadau2a, referenceRadau2b);
    // Reconstruct the three-stage Gauss-Legendre tableau from its nodes.
  const double sqrt15 = std::sqrt(15.0);
  auto [gauss3a, gauss3b] = computeABfromC(Gauss3c);

  const Matrix<> referenceGauss3a = {
    {5.0 / 36,               2.0 / 9 - sqrt15 / 15, 5.0 / 36 - sqrt15 / 30},
    {5.0 / 36 + sqrt15 / 24, 2.0 / 9,               5.0 / 36 - sqrt15 / 24},
    {5.0 / 36 + sqrt15 / 30, 2.0 / 9 + sqrt15 / 15, 5.0 / 36}
  };
  const Vector<> referenceGauss3b = {5.0 / 18, 4.0 / 9, 5.0 / 18};

  checkTableau("Gauss-Legendre 3", gauss3a, gauss3b,
               referenceGauss3a, referenceGauss3b);

  // Reconstruct the three-stage Radau IIA tableau from its nodes.
  const double sqrt6 = std::sqrt(6.0);
  const Vector<> radau3c = {(4.0 - sqrt6) / 10, (4.0 + sqrt6) / 10, 1.0};
  auto [radau3a, radau3b] = computeABfromC(radau3c);

  const Matrix<> referenceRadau3a = {
    {(88 - 7 * sqrt6) / 360,     (296 - 169 * sqrt6) / 1800, (-2 + 3 * sqrt6) / 225},
    {(296 + 169 * sqrt6) / 1800, (88 + 7 * sqrt6) / 360,     (-2 - 3 * sqrt6) / 225},
    {(16 - sqrt6) / 36,          (16 + sqrt6) / 36,          1.0 / 9}
  };
  const Vector<> referenceRadau3b = {
    (16 - sqrt6) / 36, (16 + sqrt6) / 36, 1.0 / 9
  };

  checkTableau("Radau IIA 3", radau3a, radau3b,
               referenceRadau3a, referenceRadau3b);

  // Verify Gauss-Legendre points & weights computed via LegendrePolynomials + AutoDiff + Newton
  std::cout << "\n=== Verification of GaussLegendreAD (LegendrePolynomials + AutoDiff + Newton) ===\n";
  for (int s = 1; s <= 5; ++s)
  {
    Vector<> c_ref(s), w_ref(s);
    Vector<> c_ad(s), w_ad(s);
    GaussLegendre(c_ref, w_ref);
    GaussLegendreAD(c_ad, w_ad);

    double maxErrC = 0.0;
    double maxErrW = 0.0;
    for (int j = 0; j < s; ++j)
    {
      maxErrC = std::max(maxErrC, std::abs(c_ad(j) - c_ref(j)));
      maxErrW = std::max(maxErrW, std::abs(w_ad(j) - w_ref(j)));
    }
    std::cout << "s = " << s << std::scientific << std::setprecision(3)
              << "  max |c_AD - c_ref| = " << maxErrC
              << "  max |w_AD - w_ref| = " << maxErrW << '\n';
  }
  std::cout << '\n';

  // Classical 4-stage Explicit Runge-Kutta (RK4) and 2-stage Explicit Midpoint (RK2)
  ExplicitRungeKutta rk2(rhs, RK2a, RK2b, RK2c);
  ExplicitRungeKutta rk4(rhs, RK4a, RK4b, RK4c);

  runSimulation("CrankNicolson", crankNicolson, 4.0 * std::numbers::pi, 100, "output_test_ode.txt");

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
        runSimulation("ImprovedEuler", improvedEuler, cfg.tend, N, fname("impe")),
        runSimulation("ExplicitRK4", rk4, cfg.tend, N, fname("rk4")),
        runSimulation("GaussLegendre2", gauss2, cfg.tend, N, fname("gl2")),
        runSimulation("RadauIIA2", radau2, cfg.tend, N, fname("radau2"))
      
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

    // Build the one-stage methods from their collocation nodes.
  const Vector<> gauss1c = {0.5};
  auto [gauss1a, gauss1b] = computeABfromC(gauss1c);
  ImplicitRungeKutta gauss1(rhs, gauss1a, gauss1b, gauss1c);

  const Vector<> radau1c = {1.0};
  auto [radau1a, radau1b] = computeABfromC(radau1c);
  ImplicitRungeKutta radau1(rhs, radau1a, radau1b, radau1c);

  // Reuse the three-stage coefficients verified above.
  ImplicitRungeKutta gauss3(rhs, gauss3a, gauss3b, Gauss3c);
  ImplicitRungeKutta radau3(rhs, radau3a, radau3b, radau3c);

  std::ofstream convergence;
  if (write_comparison_files)
  {
    convergence.exceptions(std::ios::failbit | std::ios::badbit);
    convergence.open("convergence_2pi.csv");
  }
  runOrderMeasurement(rhs, {
    {"ExplicitRK2", &rk2},
    {"ExplicitRK4", &rk4},
    {"GaussLegendre1", &gauss1},
    {"GaussLegendre2", &gauss2},
    {"GaussLegendre3", &gauss3},
    {"RadauIIA1", &radau1},
    {"RadauIIA2", &radau2},
    {"RadauIIA3", &radau3}
  }, write_comparison_files ? &convergence : nullptr);
  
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
  ExplicitRungeKutta rk2(rhs, RK2a, RK2b, RK2c);
  ExplicitRungeKutta rk4(rhs, RK4a, RK4b, RK4c);

  const Vector<> gauss1c = {0.5};
  auto [gauss1a, gauss1b] = computeABfromC(gauss1c);
  ImplicitRungeKutta gauss1(rhs, gauss1a, gauss1b, gauss1c);
  ImplicitRungeKutta gauss2(rhs, Gauss2a, Gauss2b, Gauss2c);
  auto [gauss3a, gauss3b] = computeABfromC(Gauss3c);
  ImplicitRungeKutta gauss3(rhs, gauss3a, gauss3b, Gauss3c);

  const Vector<> radau1c = {1.0};
  auto [radau1a, radau1b] = computeABfromC(radau1c);
  ImplicitRungeKutta radau1(rhs, radau1a, radau1b, radau1c);
  const Vector<> radau2c = {1.0 / 3.0, 1.0};
  auto [radau2a, radau2b] = computeABfromC(radau2c);
  ImplicitRungeKutta radau2(rhs, radau2a, radau2b, radau2c);
  const double sqrt6 = std::sqrt(6.0);
  const Vector<> radau3c = {(4.0 - sqrt6) / 10.0, (4.0 + sqrt6) / 10.0, 1.0};
  auto [radau3a, radau3b] = computeABfromC(radau3c);
  ImplicitRungeKutta radau3(rhs, radau3a, radau3b, radau3c);

  auto get_order = [&](TimeStepper& stepper, double expected_p, int n1 = 256, int n2 = 512) {
    double err1 = runSimulation("test", stepper, T, n1).l2_error;
    double err2 = runSimulation("test", stepper, T, n2).l2_error;
    double p = std::log2(err1 / err2);
    REQUIRE_THAT(p, Catch::Matchers::WithinAbs(expected_p, 0.1));
  };

  SECTION("Explicit Euler Order 1") { get_order(ee, 1.0); }
  SECTION("Implicit Euler Order 1") { get_order(ie, 1.0); }
  SECTION("Improved Euler Order 2") { get_order(impe, 2.0); }
  SECTION("Crank-Nicolson Order 2") { get_order(cn, 2.0); }
  SECTION("Explicit RK2 Order 2")   { get_order(rk2, 2.0); }
  SECTION("Explicit RK4 Order 4")   { get_order(rk4, 4.0, 64, 128); }
  SECTION("Bogacki-Shampine propagation weights have order 3") {
    ExplicitRungeKutta method(rhs, BS32a, BS32b, BS32c);
    get_order(method, 3.0);
  }
  SECTION("Bogacki-Shampine embedded weights have order 2") {
    ExplicitRungeKutta method(rhs, BS32a, BS32bhat, BS32c);
    get_order(method, 2.0);
  }
  SECTION("Gauss-Legendre 1 Order 2") { get_order(gauss1, 2.0); }
  SECTION("Gauss-Legendre 2 Order 4") { get_order(gauss2, 4.0, 64, 128); }
  SECTION("Gauss-Legendre 3 Order 6") { get_order(gauss3, 6.0, 32, 64); }
  SECTION("Radau IIA 1 Order 1")      { get_order(radau1, 1.0, 1024, 2048); }
  SECTION("Radau IIA 2 Order 3")      { get_order(radau2, 3.0, 64, 128); }
  SECTION("Radau IIA 3 Order 5")      { get_order(radau3, 5.0, 32, 64); }
}

TEST_CASE("GaussLegendreAD matches GaussLegendre", "[rk][gauss]")
{
  for (int s = 1; s <= 5; ++s)
  {
    Vector<> c_ref(s), w_ref(s), c_ad(s), w_ad(s);
    GaussLegendre(c_ref, w_ref);
    GaussLegendreAD(c_ad, w_ad);
    for (int j = 0; j < s; ++j)
    {
      REQUIRE_THAT(c_ad(j), Catch::Matchers::WithinAbs(c_ref(j), 1e-13));
      REQUIRE_THAT(w_ad(j), Catch::Matchers::WithinAbs(w_ref(j), 1e-13));
    }
  }
}
#endif