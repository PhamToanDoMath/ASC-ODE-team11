#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numbers>
#include <string>
#include <vector>

#include <nonlinfunc.hpp>
#include <timestepper.hpp>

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

void doImprovedEulerStep(double tau, VectorView<double> y,
                         const NonlinearFunction& rhs)
{
    Vector<> initialSlope(rhs.dimF());
    Vector<> midpoint(rhs.dimX());
    Vector<> midpointSlope(rhs.dimF());

    rhs.evaluate(y, initialSlope);

    midpoint = y;
    midpoint += (0.5 * tau) * initialSlope;

    rhs.evaluate(midpoint, midpointSlope);
    y += tau * midpointSlope;
}

void doCrankNicolsonStep(double tau, VectorView<double> y,
                         std::shared_ptr<NonlinearFunction> rhs)
{
    const double halfTau = 0.5 * tau;

    Vector<> oldSlope(rhs->dimF());
    rhs->evaluate(y, oldSlope);

    Vector<> b(rhs->dimX());
    b = y;
    b += halfTau * oldSlope;

    auto z = std::make_shared<IdentityFunction>(rhs->dimX());
    auto constantB = std::make_shared<ConstantFunction>(b);
    auto equation = z - constantB - halfTau * rhs;

    NewtonSolver(equation, y);
}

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
  Vector<> y = { 1.0, 0.0 };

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

int main(int argc, char* argv[])
{
  auto rhs = std::make_shared<MassSpring>(1.0, 1.0);

  ExplicitEuler explicitEuler(rhs);
  ImplicitEuler implicitEuler(rhs);
  CrankNicolson crankNicolson(rhs);
  ImprovedEuler improvedEuler(rhs);

  // Verify standalone doCrankNicolsonStep + Newton matches CrankNicolson TimeStepper
  {
    Vector<> y_class = { 1.0, 0.0 };
    Vector<> y_func  = { 1.0, 0.0 };
    const double test_tau = (4.0 * std::numbers::pi) / 100.0;
    for (int i = 0; i < 100; i++)
    {
      crankNicolson.doStep(test_tau, y_class);
      doCrankNicolsonStep(test_tau, y_func, rhs);
    }
    const double diff = std::hypot(y_class(0) - y_func(0), y_class(1) - y_func(1));
    if (diff > 1e-14)
    {
      std::cerr << "Mismatch between CrankNicolson class and doCrankNicolsonStep: "
                << diff << std::endl;
      return 1;
    }
  }

  // Default output_test_ode.txt (Crank-Nicolson, T = 4*pi, N = 100) for plotmassspring.py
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

  return 0;
}
