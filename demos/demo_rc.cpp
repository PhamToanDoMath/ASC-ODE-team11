#include <cmath>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numbers>

#include <timestepper.hpp>

using namespace ASC_ode;

class RCCircuit : public NonlinearFunction
{
    double rc;

public:
    RCCircuit(double resistance, double capacitance)
        : rc(resistance * capacitance) {}

    size_t dimX() const override { return 2; }
    size_t dimF() const override { return 2; }

    void evaluate(VectorView<double> y, VectorView<double> f) const override
    {
        const double omega = 100.0 * std::numbers::pi;
        f(0) = (std::cos(omega * y(1)) - y(0)) / rc;
        f(1) = 1.0;
    }

    void evaluateDeriv(VectorView<double> y, MatrixView<double> df) const override
    {
        const double omega = 100.0 * std::numbers::pi;
        df = 0.0;
        df(0, 0) = -1.0 / rc;
        df(0, 1) = -omega * std::sin(omega * y(1)) / rc;
    }
};

void simulate(const char* method, TimeStepper& stepper, double resistance,
              double capacitance, int steps)
{
    const double tau = 0.02 / steps;
    Vector<> y = {0.0, 0.0};  // Capacitor voltage and time
    for (int i = 0; i <= steps; ++i)
    {
        std::cout << method << ',' << resistance << ',' << capacitance << ','
                  << steps << ',' << y(1) << ',' << y(0) << '\n';
        if (i < steps)
            stepper.doStep(tau, y);
    }
}

void compareMethods(double resistance, double capacitance)
{
    auto rhs = std::make_shared<RCCircuit>(resistance, capacitance);
    ExplicitEuler ee(rhs);
    ImplicitEuler ie(rhs);
    CrankNicolson cn(rhs);
    for (int steps : {80, 200})
    {
        simulate("ExplicitEuler", ee, resistance, capacitance, steps);
        simulate("ImplicitEuler", ie, resistance, capacitance, steps);
        simulate("CrankNicolson", cn, resistance, capacitance, steps);
    }
}

int main()
{
    std::cout << std::setprecision(15) << "method,R,C,N,time,voltage\n";
    compareMethods(1.0, 1.0);
    compareMethods(100.0, 1e-6);
}
