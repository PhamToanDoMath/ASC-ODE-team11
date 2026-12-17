#ifndef MASS_SPRING_HPP
#define MASS_SPRING_HPP

#include <nonlinfunc.hpp>
#include <timestepper.hpp>

using namespace ASC_ode;

#include <vector.hpp>
using namespace nanoblas;


template <int D>
class Mass
{
public:
  double mass;
  Vec<D> pos;
  Vec<D> vel = 0.0;
  Vec<D> acc = 0.0;
};


template <int D>
class Fix
{
public:
  Vec<D> pos;
};


// refers to a fix or a mass, by its type and index
class Connector
{
public:
  enum CONTYPE { FIX=1, MASS=2 };
  CONTYPE type;
  size_t nr;
};

inline std::ostream & operator<< (std::ostream & ost, const Connector & con)
{
  ost << "type = " << int(con.type) << ", nr = " << con.nr;
  return ost;
}

class Spring
{
public:
  double length;  
  double stiffness;
  std::array<Connector,2> connectors;
};

class DistanceConstraint
{
public:
  double length;
  std::array<Connector,2> connectors;
  double lambda = 0.0;
  double dlambda = 0.0;
  double ddlambda = 0.0;
};

template <int D>
class MassSpringSystem
{
  std::vector<Fix<D>> m_fixes;
  std::vector<Mass<D>> m_masses;
  std::vector<Spring> m_springs;
  std::vector<DistanceConstraint> m_constraints;
  Vec<D> m_gravity=0.0;

  Vec<D> connectorPos (const Connector & c) const
  {
    if (c.type == Connector::FIX)
      return m_fixes[c.nr].pos;
    return m_masses[c.nr].pos;
  }

public:
  void setGravity (Vec<D> gravity) { m_gravity = gravity; }
  Vec<D> getGravity() const { return m_gravity; }

  Connector addFix (Fix<D> p)
  {
    m_fixes.push_back(p);
    return { Connector::FIX, m_fixes.size()-1 };
  }

  Connector addMass (Mass<D> m)
  {
    m_masses.push_back (m);
    return { Connector::MASS, m_masses.size()-1 };
  }
  
  size_t addSpring (Spring s) 
  {
    m_springs.push_back (s); 
    return m_springs.size()-1;
  }

  size_t addConstraint (DistanceConstraint c)
  {
    m_constraints.push_back (c);
    return m_constraints.size()-1;
  }

  auto & fixes() { return m_fixes; } 
  const auto & fixes() const { return m_fixes; }
  auto & masses() { return m_masses; } 
  const auto & masses() const { return m_masses; }
  auto & springs() { return m_springs; }
  const auto & springs() const { return m_springs; }
  auto & constraints() { return m_constraints; }
  const auto & constraints() const { return m_constraints; }

  size_t stateDim() const { return D*m_masses.size() + m_constraints.size(); }

  void getState (VectorView<> values, VectorView<> dvalues, VectorView<> ddvalues)
  {
    size_t n_pos = D * m_masses.size();
    auto valmat = values.range(0, n_pos).asMatrix(m_masses.size(), D);
    auto dvalmat = dvalues.range(0, n_pos).asMatrix(m_masses.size(), D);
    auto ddvalmat = ddvalues.range(0, n_pos).asMatrix(m_masses.size(), D);

    for (size_t i = 0; i < m_masses.size(); i++)
      {
        valmat.row(i) = m_masses[i].pos;
        dvalmat.row(i) = m_masses[i].vel;
        ddvalmat.row(i) = m_masses[i].acc;
      }

    if (m_constraints.size() > 0 && values.size() >= stateDim())
      {
        for (size_t k = 0; k < m_constraints.size(); k++)
          {
            values(n_pos + k) = m_constraints[k].lambda;
            dvalues(n_pos + k) = m_constraints[k].dlambda;
            ddvalues(n_pos + k) = m_constraints[k].ddlambda;
          }
      }
  }

  void setState (VectorView<> values, VectorView<> dvalues, VectorView<> ddvalues)
  {
    size_t n_pos = D * m_masses.size();
    auto valmat = values.range(0, n_pos).asMatrix(m_masses.size(), D);
    auto dvalmat = dvalues.range(0, n_pos).asMatrix(m_masses.size(), D);
    auto ddvalmat = ddvalues.range(0, n_pos).asMatrix(m_masses.size(), D);

    for (size_t i = 0; i < m_masses.size(); i++)
      {
        m_masses[i].pos = valmat.row(i);
        m_masses[i].vel = dvalmat.row(i);
        m_masses[i].acc = ddvalmat.row(i);
      }

    if (m_constraints.size() > 0 && values.size() >= stateDim())
      {
        for (size_t k = 0; k < m_constraints.size(); k++)
          {
            m_constraints[k].lambda = values(n_pos + k);
            m_constraints[k].dlambda = dvalues(n_pos + k);
            m_constraints[k].ddlambda = ddvalues(n_pos + k);
          }
      }
  }

  double kineticEnergy() const
  {
    double ekin = 0.0;
    for (const auto & m : m_masses)
      ekin += 0.5 * m.mass * dot(m.vel, m.vel);
    return ekin;
  }

  double potentialEnergy() const
  {
    double epot = 0.0;
    for (const auto & m : m_masses)
      epot -= m.mass * dot(m_gravity, m.pos);
    for (const auto & sp : m_springs)
      {
        Vec<D> p1 = connectorPos(sp.connectors[0]);
        Vec<D> p2 = connectorPos(sp.connectors[1]);
        double ext = norm(p1 - p2) - sp.length;
        epot += 0.5 * sp.stiffness * ext * ext;
      }
    return epot;
  }

  double energy() const { return kineticEnergy() + potentialEnergy(); }

  double maxConstraintViolation() const
  {
    double max_viol = 0.0;
    for (const auto & con : m_constraints)
      {
        Vec<D> p1 = connectorPos(con.connectors[0]);
        Vec<D> p2 = connectorPos(con.connectors[1]);
        Vec<D> diff = p1 - p2;
        double viol = std::abs(dot(diff, diff) - con.length * con.length);
        if (viol > max_viol) max_viol = viol;
      }
    return max_viol;
  }
};

template <int D>
std::ostream & operator<< (std::ostream & ost, const MassSpringSystem<D> & mss)
{
  ost << "fixes:" << std::endl;
  for (auto f : mss.fixes())
    ost << f.pos << std::endl;

  ost << "masses: " << std::endl;
  for (auto m : mss.masses())
    ost << "m = " << m.mass << ", pos = " << m.pos << std::endl;

  ost << "springs: " << std::endl;
  for (auto sp : mss.springs())
    ost << "length = " << sp.length << ", stiffness = " << sp.stiffness
        << ", C1 = " << sp.connectors[0] << ", C2 = " << sp.connectors[1] << std::endl;

  if (!mss.constraints().empty())
    {
      ost << "constraints: " << std::endl;
      for (auto con : mss.constraints())
        ost << "length = " << con.length
            << ", C1 = " << con.connectors[0] << ", C2 = " << con.connectors[1]
            << ", lambda = " << con.lambda << std::endl;
    }
  return ost;
}


// right-hand side for the Newmark/alpha solvers: accelerations M^{-1} F(x, lambda) and constraints c(x)
template <int D>
class MSS_Function : public NonlinearFunction
{
  MassSpringSystem<D> & mss;
public:
  MSS_Function (MassSpringSystem<D> & _mss)
    : mss(_mss) { }

  virtual size_t dimX() const override { return D*mss.masses().size() + mss.constraints().size(); }
  virtual size_t dimF() const override { return D*mss.masses().size() + mss.constraints().size(); }

  virtual void evaluate (VectorView<double> x, VectorView<double> f) const override
  {
    f = 0.0;

    size_t nm = mss.masses().size();
    size_t nc = mss.constraints().size();
    size_t n_pos = D * nm;

    auto xmat = x.range(0, n_pos).asMatrix(nm, D);
    auto fmat = f.range(0, n_pos).asMatrix(nm, D);

    for (size_t i = 0; i < nm; i++)
      fmat.row(i) = mss.masses()[i].mass*mss.getGravity();

    for (Spring spring : mss.springs())
      {
        auto [c1,c2] = spring.connectors;
        Vec<D> p1, p2;
        if (c1.type == Connector::FIX)
          p1 = mss.fixes()[c1.nr].pos;
        else
          p1 = xmat.row(c1.nr);
        if (c2.type == Connector::FIX)
          p2 = mss.fixes()[c2.nr].pos;
        else
          p2 = xmat.row(c2.nr);

        double r = norm(p1-p2);
        double force = spring.stiffness * (r-spring.length);
        Vec<D> dir12 = (1.0/r) * (p2-p1);
        if (c1.type == Connector::MASS)
          fmat.row(c1.nr) += force*dir12;
        if (c2.type == Connector::MASS)
          fmat.row(c2.nr) -= force*dir12;
      }

    for (size_t k = 0; k < nc; k++)
      {
        const auto & con = mss.constraints()[k];
        auto [c1,c2] = con.connectors;
        Vec<D> p1, p2;
        if (c1.type == Connector::FIX)
          p1 = mss.fixes()[c1.nr].pos;
        else
          p1 = xmat.row(c1.nr);
        if (c2.type == Connector::FIX)
          p2 = mss.fixes()[c2.nr].pos;
        else
          p2 = xmat.row(c2.nr);

        Vec<D> diff = p1 - p2;
        double lam = x(n_pos + k);
        if (c1.type == Connector::MASS)
          fmat.row(c1.nr) += (2.0 * lam) * diff;
        if (c2.type == Connector::MASS)
          fmat.row(c2.nr) -= (2.0 * lam) * diff;
        f(n_pos + k) = dot(diff, diff) - con.length * con.length;
      }

    for (size_t i = 0; i < nm; i++)
      fmat.row(i) *= 1.0/mss.masses()[i].mass;
  }
  
  virtual void evaluateDeriv (VectorView<double> x, MatrixView<double> df) const override
  {
    df = 0.0;

    size_t nm = mss.masses().size();
    size_t nc = mss.constraints().size();
    size_t n_pos = D * nm;
    size_t dim = n_pos + nc;

    auto xmat = x.range(0, n_pos).asMatrix(nm, D);

    for (const Spring & spring : mss.springs())
      {
        auto [c1, c2] = spring.connectors;
        Vec<D> p1, p2;
        if (c1.type == Connector::FIX)
          p1 = mss.fixes()[c1.nr].pos;
        else
          p1 = xmat.row(c1.nr);
        if (c2.type == Connector::FIX)
          p2 = mss.fixes()[c2.nr].pos;
        else
          p2 = xmat.row(c2.nr);

        Vec<D> d = p2 - p1;
        double r = norm(d);
        Vec<D> u = (1.0 / r) * d;
        double k = spring.stiffness;
        double L = spring.length;

        double c_diag = k * (1.0 - L / r);
        double c_uu   = k * (L / r);

        for (size_t a = 0; a < D; a++)
          for (size_t b = 0; b < D; b++)
            {
              double ks = (a == b ? c_diag : 0.0) + c_uu * u(a) * u(b);
              if (c1.type == Connector::MASS)
                df(c1.nr * D + a, c1.nr * D + b) -= ks;
              if (c2.type == Connector::MASS)
                df(c2.nr * D + a, c2.nr * D + b) -= ks;
              if (c1.type == Connector::MASS && c2.type == Connector::MASS)
                {
                  df(c1.nr * D + a, c2.nr * D + b) += ks;
                  df(c2.nr * D + a, c1.nr * D + b) += ks;
                }
            }
      }

    for (size_t k = 0; k < nc; k++)
      {
        const auto & con = mss.constraints()[k];
        auto [c1, c2] = con.connectors;
        Vec<D> p1, p2;
        if (c1.type == Connector::FIX)
          p1 = mss.fixes()[c1.nr].pos;
        else
          p1 = xmat.row(c1.nr);
        if (c2.type == Connector::FIX)
          p2 = mss.fixes()[c2.nr].pos;
        else
          p2 = xmat.row(c2.nr);

        Vec<D> diff = p1 - p2;
        size_t idx = n_pos + k;
        double lam = x(idx);

        for (size_t a = 0; a < D; a++)
          {
            if (c1.type == Connector::MASS)
              {
                df(c1.nr * D + a, c1.nr * D + a) += 2.0 * lam;
                df(c1.nr * D + a, idx) += 2.0 * diff(a);
                df(idx, c1.nr * D + a) += 2.0 * diff(a);
              }
            if (c2.type == Connector::MASS)
              {
                df(c2.nr * D + a, c2.nr * D + a) += 2.0 * lam;
                df(c2.nr * D + a, idx) -= 2.0 * diff(a);
                df(idx, c2.nr * D + a) -= 2.0 * diff(a);
              }
            if (c1.type == Connector::MASS && c2.type == Connector::MASS)
              {
                df(c1.nr * D + a, c2.nr * D + a) -= 2.0 * lam;
                df(c2.nr * D + a, c1.nr * D + a) -= 2.0 * lam;
              }
          }
      }

    for (size_t i = 0; i < nm; i++)
      {
        double inv_m = 1.0 / mss.masses()[i].mass;
        for (size_t a = 0; a < D; a++)
          for (size_t col = 0; col < dim; col++)
            df(i * D + a, col) *= inv_m;
      }
  }

  void evaluateDerivNum (VectorView<double> x, MatrixView<double> df, double eps = 1e-8) const
  {
    Vector<> xl(dimX()), xr(dimX()), fl(dimF()), fr(dimF());
    for (size_t i = 0; i < dimX(); i++)
      {
        xl = x;
        xl(i) -= eps;
        xr = x;
        xr(i) += eps;
        evaluate (xl, fl);
        evaluate (xr, fr);
        df.col(i) = 1/(2*eps) * (fr-fl);
      }
  }
  
};

#endif
