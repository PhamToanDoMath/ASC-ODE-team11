#include <iomanip>
#include <iostream>

#include <autodiff.hpp>
#include <legendre.hpp>

int main()
{
  using namespace ASC_ode;
  const int intervals = 200; 

  // Each row contains x, the six polynomial values, and their six slopes
  std::cout << "# x P0 P1 P2 P3 P4 P5 dP0 dP1 dP2 dP3 dP4 dP5\n";
  std::cout << std::setprecision(17);
  for (int i = 0; i <= intervals; ++i)
  {
    double x = -1.0 + 2.0 * i / intervals;
    AutoDiff<1> xWithDerivative = Variable<0>(x);
    auto polynomials = LegendrePolynomials(5, xWithDerivative);

    std::cout << x;
    for (const auto& polynomial : polynomials)
      std::cout << ' ' << polynomial.value();
    for (const auto& polynomial : polynomials)
      std::cout << ' ' << polynomial.deriv()[0];
    std::cout << '\n';
  }
}
