#ifndef ASC_ODE_LEGENDRE_HPP
#define ASC_ODE_LEGENDRE_HPP

#include <cstddef>
#include <vector>

namespace ASC_ode
{
  template <typename T>
  std::vector<T> LegendrePolynomials(std::size_t degree, T x)
  {
    std::vector<T> P(degree + 1);
    P[0] = T(1);
    if (degree == 0)
      return P;

    P[1] = x;
    // Each new polynomial uses the two previous ones.
    for (std::size_t k = 2; k <= degree; ++k)
      P[k] = (T(2 * k - 1) * x * P[k - 1] - T(k - 1) * P[k - 2]) / T(k);

    return P;
  }
}

#endif
