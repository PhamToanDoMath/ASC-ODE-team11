#ifndef TIMERSTEPPER_HPP
#define TIMERSTEPPER_HPP

#include <functional>
#include <exception>
#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>

#include "Newton.hpp"


namespace ASC_ode
{

  // base class of all time-stepping methods for y' = rhs(y)
  class TimeStepper
  {
  protected:
    std::shared_ptr<NonlinearFunction> m_rhs;
  public:
    TimeStepper(std::shared_ptr<NonlinearFunction> rhs) : m_rhs(rhs) {}
    virtual ~TimeStepper() = default;
    // advances y by one time-step tau
    virtual void doStep(double tau, VectorView<double> y) = 0;
  };

  // y_{n+1} = y_n + tau f(y_n)
  class ExplicitEuler : public TimeStepper
  {
    Vector<> m_vecf;   // allocated once, not in every step
  public:
    ExplicitEuler(std::shared_ptr<NonlinearFunction> rhs) 
    : TimeStepper(rhs), m_vecf(rhs->dimF()) {}
    void doStep(double tau, VectorView<double> y) override
    {
      this->m_rhs->evaluate(y, m_vecf);
      y += tau * m_vecf;
    }
  };

  // ytilde = y_n + (tau/2) f(y_n),  y_{n+1} = y_n + tau f(ytilde)
  class ImprovedEuler : public TimeStepper
  {
    Vector<> m_vecf;
    Vector<> m_ymid;
  public:
    ImprovedEuler(std::shared_ptr<NonlinearFunction> rhs)
    : TimeStepper(rhs), m_vecf(rhs->dimF()), m_ymid(rhs->dimX()) {}

    void doStep(double tau, VectorView<double> y) override
    {
      this->m_rhs->evaluate(y, m_vecf);
      m_ymid = y;
      m_ymid += (0.5 * tau) * m_vecf;
      this->m_rhs->evaluate(m_ymid, m_vecf);
      y += tau * m_vecf;
    }
  };

  // solves y - y_n - tau f(y) = 0 with Newton's method. The equation is built once
  // by the function algebra, y_n and tau are updated in every step.
  class ImplicitEuler : public TimeStepper
  {
    std::shared_ptr<NonlinearFunction> m_equ;
    std::shared_ptr<Parameter> m_tau;
    std::shared_ptr<ConstantFunction> m_yold;
  public:
    ImplicitEuler(std::shared_ptr<NonlinearFunction> rhs) 
    : TimeStepper(rhs), m_tau(std::make_shared<Parameter>(0.0)) 
    {
      m_yold = std::make_shared<ConstantFunction>(rhs->dimX());
      auto ynew = std::make_shared<IdentityFunction>(rhs->dimX());
      m_equ = ynew - m_yold - m_tau * m_rhs;
    }

    void doStep(double tau, VectorView<double> y) override
    {
      m_yold->set(y);
      m_tau->set(tau);
      NewtonSolver(m_equ, y);
    }
  };

  // solves y - (y_n + (tau/2) f(y_n)) - (tau/2) f(y) = 0 with Newton's method.
  // The equation is built once by the function algebra, and b = y_n + (tau/2) f(y_n)
  // together with half_tau = tau/2 are updated in every step.
  class CrankNicolson : public TimeStepper
  {
    std::shared_ptr<NonlinearFunction> m_equ;
    std::shared_ptr<Parameter> m_half_tau;
    std::shared_ptr<ConstantFunction> m_b;
    Vector<> m_vecf;
    Vector<> m_vecb;
  public:
    CrankNicolson(std::shared_ptr<NonlinearFunction> rhs)
    : TimeStepper(rhs),
      m_half_tau(std::make_shared<Parameter>(0.0)),
      m_b(std::make_shared<ConstantFunction>(rhs->dimX())),
      m_vecf(rhs->dimF()),
      m_vecb(rhs->dimX())
    {
      auto ynew = std::make_shared<IdentityFunction>(rhs->dimX());
      m_equ = ynew - m_b - m_half_tau * m_rhs;
    }

    void doStep(double tau, VectorView<double> y) override
    {
      const double half_tau = 0.5 * tau;
      this->m_rhs->evaluate(y, m_vecf);
      m_vecb = y;
      m_vecb += half_tau * m_vecf;
      m_b->set(m_vecb);
      m_half_tau->set(half_tau);
      NewtonSolver(m_equ, y);
    }
  };

  // base interface for time-steppers capable of estimating local truncation error
  class EmbeddedTimeStepper : public TimeStepper
  {
    double m_atol = 0.0;
    double m_rtol = 0.0;
    bool m_use_scaled_error = false;
  protected:
    double computeErrorNorm(VectorView<double> y_old,
                            VectorView<double> y_high,
                            VectorView<double> y_low) const
    {
      const size_t d = y_high.size();
      if (!m_use_scaled_error)
      {
        double sum_sq = 0.0;
        for (size_t k = 0; k < d; ++k)
        {
          const double diff = y_high(k) - y_low(k);
          sum_sq += diff * diff;
        }
        return std::sqrt(sum_sq);
      }

      double sum_sq = 0.0;
      for (size_t k = 0; k < d; ++k)
      {
        const double sc = m_atol + m_rtol * std::max(std::abs(y_old(k)), std::abs(y_high(k)));
        const double ratio = (y_high(k) - y_low(k)) / sc;
        sum_sq += ratio * ratio;
      }
      return std::sqrt(sum_sq / static_cast<double>(d));
    }
    public:
    using TimeStepper::TimeStepper;

    //enable component-wise scaled RMS error norm (compare against tol = 1.0 in SolveODE_Adaptive)
    void setScaledError(double atol, double rtol)
    {
      if (atol < 0.0 || rtol < 0.0 || (atol == 0.0 && rtol == 0.0))
        throw std::invalid_argument("EmbeddedTimeStepper: invalid atol/rtol");
      m_atol = atol;
      m_rtol = rtol;
      m_use_scaled_error = true;
    }

    void disableScaledError()
    {
      m_use_scaled_error = false;
    }

    //advances y by tau using the higher-order approximation and returns the estimated local error
    virtual double doStepWithError(double tau, VectorView<double> y) = 0;

    //order p of the lower-order approximation used for the error estimate (local error ~ O(tau^(p+1)))
    virtual int order() const = 0;

    //allows any EmbeddedTimeStepper to be used seamlessly where a standard TimeStepper is expected
    void doStep(double tau, VectorView<double> y) override
    {
      doStepWithError(tau, y);
    }

  };

  //combines two independent TimeStepper objects:
  //   stepper1: lower-order method of order p (used for error estimation)
  //   stepper2: higher-order method (used to advance the solution)
  class PairedTimeStepper : public EmbeddedTimeStepper
  {
    std::shared_ptr<TimeStepper> m_stepper1;
    std::shared_ptr<TimeStepper> m_stepper2;
    int m_order;
    Vector<> m_y1;
    Vector<> m_y2;
  public:
    PairedTimeStepper(std::shared_ptr<NonlinearFunction> rhs,
                      std::shared_ptr<TimeStepper> stepper1,
                      std::shared_ptr<TimeStepper> stepper2,
                      int order)
      : EmbeddedTimeStepper(rhs),
        m_stepper1(std::move(stepper1)),
        m_stepper2(std::move(stepper2)),
        m_order(order),
        m_y1(rhs->dimX()),
        m_y2(rhs->dimX())
    {}

    double doStepWithError(double tau, VectorView<double> y) override
    {
      m_y1 = y;
      m_y2 = y;

      //if NewtonSolver fails in either implicit stepper, an exception propagates out
      //before y is modified, allowing SolveODE_Adaptive to halve tau and retry
      m_stepper1->doStep(tau, m_y1);
      m_stepper2->doStep(tau, m_y2);

      const double err = computeErrorNorm(y, m_y2, m_y1);
      if (!std::isfinite(err))
        throw std::runtime_error("PairedTimeStepper: non-finite error estimate");
      y = m_y2; //advance with the higher-order solution

      return err;
    }

    int order() const override { return m_order; }
  };

  struct AdaptiveStats
  {
    int accepted_steps = 0;
    int rejected_steps = 0;
  };

  //adaptive ODE solver using local error control per step (errest <= tol):
  //tau_new = tau * clamp(fac * (tol / errest)^(1 / (p + 1)), fac_min, fac_max)
  inline AdaptiveStats SolveODE_Adaptive(
      EmbeddedTimeStepper& stepper,
      double tend, double tau, double tol,
      VectorView<double> y,
      std::function<void(double, VectorView<double>)> callback = nullptr)
  {
    if (tend < 0.0 || tau <= 0.0 || tol <= 0.0)
      throw std::invalid_argument("SolveODE_Adaptive: tend, tau, and tol must be positive");

    AdaptiveStats stats;
    double t = 0.0;
    const int p = stepper.order();
    const double fac = 0.9;
    const double fac_min = 0.2;
    const double fac_max = 5.0;
    const double t_eps = 1e-14 * std::max(1.0, tend);

    Vector<> y_old(y.size());

    if (callback)
      callback(t, y);

    while (t < tend - t_eps)
    {
      const double h = std::min(tau, tend - t);
      y_old = y;

      double errest = 0.0;
      try
      {
        errest = stepper.doStepWithError(h, y);
      }
      catch (const std::exception&)
      {
        //non-converging Newton iteration (or numerical failure): restore y and halve tau
        y = y_old;
        tau = 0.5 * h;
        stats.rejected_steps++;
        if (tau < 1e-16 * std::max(1.0, tend))
          throw std::runtime_error("SolveODE_Adaptive: step-size underflow after solver failure");
        continue;
      }

      if (!std::isfinite(errest))
      {
        y = y_old;
        tau = 0.5 * h;
        stats.rejected_steps++;
        if (tau < 1e-16 * std::max(1.0, tend))
          throw std::runtime_error("SolveODE_Adaptive: step-size underflow (non-finite error)");
        continue;
      }

      double scale = (errest > 0.0)
                       ? fac * std::pow(tol / errest, 1.0 / (p + 1))
                       : fac_max;
      scale = std::clamp(scale, fac_min, fac_max);

      if (errest <= tol)
      {
        t += h;
        stats.accepted_steps++;
        if (callback)
          callback(t, y);

        //preserve step-size growth unless this step was truncated to hit tend
        if (h == tau || scale < 1.0)
          tau = h * scale;
      }
      else
      {
        y = y_old;
        tau = h * scale;
        stats.rejected_steps++;
        if (tau < 1e-16 * std::max(1.0, tend))
          throw std::runtime_error("SolveODE_Adaptive: step-size underflow");
      }
    }

    return stats;
  }

}


#endif
