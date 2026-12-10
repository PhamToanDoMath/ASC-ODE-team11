#ifndef EXPLICITRK_HPP
#define EXPLICITRK_HPP

#include <cmath>
#include <stdexcept>

#include "timestepper.hpp"

namespace ASC_ode {
  using namespace nanoblas;

  // Explicit Runge-Kutta method for a strictly lower-triangular Butcher tableau (a, b, c).
  // Uses the exact same constructor signature as ImplicitRungeKutta so both are interchangeable.
  class ExplicitRungeKutta : public EmbeddedTimeStepper
  {
    Matrix<> m_a;
    Vector<> m_b, m_bhat, m_c;
    bool m_embedded;
    int m_order;
    int m_stages;
    int m_n;
    Vector<> m_k;
    Vector<> m_ytmp;
    Vector<> m_yold;
    Vector<> m_ylow;

    void validateTableau() const
    {
      if (m_a.rows() != static_cast<size_t>(m_stages) ||
          m_a.cols() != static_cast<size_t>(m_stages) ||
          m_b.size() != static_cast<size_t>(m_stages) ||
          m_bhat.size() != static_cast<size_t>(m_stages))
      {
        throw std::invalid_argument("ExplicitRungeKutta: inconsistent Butcher tableau dimensions");
      }

      for (int j = 0; j < m_stages; ++j)
        for (int l = j; l < m_stages; ++l)
          if (std::abs(m_a(j, l)) > 1e-15)
            throw std::invalid_argument("ExplicitRungeKutta requires a strictly lower-triangular matrix a");
    }

    void computeStages(double tau, VectorView<double> y)
    {
      for (int j = 0; j < m_stages; ++j)
      {
        m_ytmp = y;
        for (int l = 0; l < j; ++l)
          if (m_a(j, l) != 0.0)
            m_ytmp += (tau * m_a(j, l)) * m_k.range(l * m_n, (l + 1) * m_n);

        this->m_rhs->evaluate(m_ytmp, m_k.range(j * m_n, (j + 1) * m_n));
      }
    }

  public:
    //NON-embedded constructor (identical signature to ImplicitRungeKutta)
    ExplicitRungeKutta(std::shared_ptr<NonlinearFunction> rhs,
                       const Matrix<>& a, const Vector<>& b, const Vector<>& c)
      : EmbeddedTimeStepper(rhs), m_a(a), m_b(b), m_bhat(b), m_c(c),
        m_embedded(false), m_order(0),
        m_stages(static_cast<int>(c.size())), m_n(static_cast<int>(rhs->dimX())),
        m_k(m_stages * m_n), m_ytmp(m_n), m_yold(m_n), m_ylow(m_n)
    {
      validateTableau();
    }

    //embedded constructor: b has order p+1 (propagated), bhat has order p (error estimate)
    ExplicitRungeKutta(std::shared_ptr<NonlinearFunction> rhs,
                       const Matrix<>& a, const Vector<>& b, const Vector<>& bhat,
                       const Vector<>& c, int order)
      : EmbeddedTimeStepper(rhs), m_a(a), m_b(b), m_bhat(bhat), m_c(c),
        m_embedded(true), m_order(order),
        m_stages(static_cast<int>(c.size())), m_n(static_cast<int>(rhs->dimX())),
        m_k(m_stages * m_n), m_ytmp(m_n), m_yold(m_n), m_ylow(m_n)
    {
      validateTableau();
    }

    void doStep(double tau, VectorView<double> y) override
    {
      computeStages(tau, y);

      for (int j = 0; j < m_stages; ++j)
        if (m_b(j) != 0.0)
          y += (tau * m_b(j)) * m_k.range(j * m_n, (j + 1) * m_n);
    }

    double doStepWithError(double tau, VectorView<double> y) override
    {
      if (!m_embedded)
        throw std::logic_error("ExplicitRungeKutta: doStepWithError requires embedded weights bhat");
      
      m_yold = y;
      computeStages(tau, y);

      m_ylow = y;
      for (int j = 0; j < m_stages; ++j)
      {
        if (m_b(j) != 0.0)
          y += (tau * m_b(j)) * m_k.range(j * m_n, (j + 1) * m_n);
        if (m_bhat(j) != 0.0)
          m_ylow += (tau * m_bhat(j)) * m_k.range(j * m_n, (j + 1) * m_n);
      }

      return computeErrorNorm(m_yold, y, m_ylow);
    }

    int order() const override
    {
      if (!m_embedded)
        throw std::logic_error("ExplicitRungeKutta: order() requires embedded weights bhat");
      return m_order;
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

  // Bogacki-Shampine 3(2) embedded Runge-Kutta pair (b: order 3, bhat: order 2, FSAL)
  inline Matrix<double> BS32a { { 0.0,       0.0,       0.0,       0.0 },
                                { 0.5,       0.0,       0.0,       0.0 },
                                { 0.0,       0.75,      0.0,       0.0 },
                                { 2.0 / 9.0, 1.0 / 3.0, 4.0 / 9.0, 0.0 } };
  inline Vector<> BS32b    { 2.0 / 9.0,  1.0 / 3.0, 4.0 / 9.0, 0.0 };
  inline Vector<> BS32bhat { 7.0 / 24.0, 0.25,      1.0 / 3.0, 1.0 / 8.0 };
  inline Vector<> BS32c    { 0.0,        0.5,       0.75,      1.0 };
  inline constexpr int BS32order = 2;

} // namespace ASC_ode

#endif // EXPLICITRK_HPP
