#ifndef EXPLICITRK_HPP
#define EXPLICITRK_HPP

#include <cmath>
#include <stdexcept>

#include "timestepper.hpp"

namespace ASC_ode {
  using namespace nanoblas;

  // Explicit Runge-Kutta method for a strictly lower-triangular Butcher tableau (a, b, c).
  // Uses the exact same constructor signature as ImplicitRungeKutta so both are interchangeable.
  class ExplicitRungeKutta : public TimeStepper
  {
    Matrix<> m_a;
    Vector<> m_b, m_c;
    int m_stages;
    int m_n;
    Vector<> m_k;
    Vector<> m_ytmp;
  public:
    ExplicitRungeKutta(std::shared_ptr<NonlinearFunction> rhs,
                       const Matrix<>& a, const Vector<>& b, const Vector<>& c)
      : TimeStepper(rhs), m_a(a), m_b(b), m_c(c),
        m_stages(c.size()), m_n(rhs->dimX()),
        m_k(m_stages * m_n), m_ytmp(m_n)
    {
      if (a.rows() != static_cast<size_t>(m_stages) ||
          a.cols() != static_cast<size_t>(m_stages) ||
          b.size() != static_cast<size_t>(m_stages))
      {
        throw std::invalid_argument("ExplicitRungeKutta: inconsistent Butcher tableau dimensions");
      }

      for (int j = 0; j < m_stages; ++j)
        for (int l = j; l < m_stages; ++l)
          if (std::abs(m_a(j, l)) > 1e-15)
            throw std::invalid_argument("ExplicitRungeKutta requires a strictly lower-triangular matrix a");
    }

    void doStep(double tau, VectorView<double> y) override
    {
      for (int j = 0; j < m_stages; ++j)
      {
        m_ytmp = y;
        for (int l = 0; l < j; ++l)
          if (m_a(j, l) != 0.0)
            m_ytmp += (tau * m_a(j, l)) * m_k.range(l * m_n, (l + 1) * m_n);

        this->m_rhs->evaluate(m_ytmp, m_k.range(j * m_n, (j + 1) * m_n));
      }

      for (int j = 0; j < m_stages; ++j)
        if (m_b(j) != 0.0)
          y += (tau * m_b(j)) * m_k.range(j * m_n, (j + 1) * m_n);
    }
  };

  // Explicit 2-stage midpoint method (RK2)
  inline Matrix<double> RK2a { { 0.0, 0.0 },
                               { 0.5, 0.0 } };
  inline Vector<> RK2b { 0.0, 1.0 };
  inline Vector<> RK2c { 0.0, 0.5 };

  // Classical 4-stage Runge-Kutta method (RK4)
  inline Matrix<double> RK4a { { 0.0, 0.0, 0.0, 0.0 },
                               { 0.5, 0.0, 0.0, 0.0 },
                               { 0.0, 0.5, 0.0, 0.0 },
                               { 0.0, 0.0, 1.0, 0.0 } };
  inline Vector<> RK4b { 1.0 / 6.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 6.0 };
  inline Vector<> RK4c { 0.0, 0.5, 0.5, 1.0 };

} // namespace ASC_ode

#endif // EXPLICITRK_HPP
