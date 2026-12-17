#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <numbers>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "mass_spring.hpp"
#include "Newmark.hpp"
#include <timestepper.hpp>

using namespace ASC_ode;
using namespace nanoblas;

namespace {

// ---------------------------------------------------------------------------
// Check 0: Verify analytical Jacobian against central finite differences
// ---------------------------------------------------------------------------
template <int D>
double checkDerivative(MassSpringSystem<D> & mss, VectorView<double> x_test)
{
  MSS_Function<D> func(mss);
  size_t dim = func.dimX();
  Matrix<double> j_exact(dim, dim);
  Matrix<double> j_num(dim, dim);

  func.evaluateDeriv(x_test, j_exact);
  func.evaluateDerivNum(x_test, j_num, 1e-7);

  double max_err = 0.0;
  for (size_t i = 0; i < dim; i++)
    for (size_t j = 0; j < dim; j++)
      max_err = std::max(max_err, std::abs(j_exact(i, j) - j_num(i, j)));
  return max_err;
}

void runDerivativeVerification()
{
  std::cout << "=== Check 0: Exact vs Numerical Jacobian ===\n";

  // 2D system with fix, unequal masses, springs, and distance constraints
  MassSpringSystem<2> mss2;
  mss2.setGravity({0.0, -9.81});
  auto f2 = mss2.addFix({{0.1, -0.2}});
  auto m2a = mss2.addMass({1.5, {1.2, 0.3}});
  auto m2b = mss2.addMass({2.3, {2.1, -0.7}});
  auto m2c = mss2.addMass({0.8, {1.6, 1.1}});
  mss2.addSpring({1.0, 25.0, {f2, m2a}});
  mss2.addSpring({1.1, 40.0, {m2a, m2b}});
  mss2.addConstraint({1.0, {f2, m2c}});
  mss2.addConstraint({1.2, {m2b, m2c}});

  Vector<> x2 = {1.2, 0.3, 2.1, -0.7, 1.6, 1.1, -3.5, 2.1};
  double err2 = checkDerivative(mss2, x2);

  // 3D system with fix, unequal masses, springs, and distance constraints
  MassSpringSystem<3> mss3;
  mss3.setGravity({0.0, 0.0, -9.81});
  auto f3 = mss3.addFix({{0.0, 0.0, 0.0}});
  auto m3a = mss3.addMass({1.2, {0.9, 0.4, -0.3}});
  auto m3b = mss3.addMass({2.7, {1.8, -0.5, 0.6}});
  auto m3c = mss3.addMass({0.9, {0.4, 1.1, 0.8}});
  mss3.addSpring({1.0, 15.0, {f3, m3a}});
  mss3.addSpring({1.3, 30.0, {m3b, m3c}});
  mss3.addConstraint({1.1, {f3, m3b}});
  mss3.addConstraint({1.4, {m3a, m3c}});

  Vector<> x3 = {0.9, 0.4, -0.3, 1.8, -0.5, 0.6, 0.4, 1.1, 0.8, 4.2, -1.7};
  double err3 = checkDerivative(mss3, x3);

  std::cout << std::scientific << std::setprecision(3)
            << "  2D max |J_exact - J_num| = " << err2 << "\n"
            << "  3D max |J_exact - J_num| = " << err3 << "\n\n";

  if (err2 > 1e-6 || err3 > 1e-6)
    throw std::runtime_error("Exact Jacobian verification failed!");
}

// ---------------------------------------------------------------------------
// Exercise 21.8.1(a): 5-mass elastic chain (extended double pendulum)
// ---------------------------------------------------------------------------
void runChainExperiment()
{
  std::cout << "=== 21.8.1(a): 5-Mass Elastic Chain ===\n";
  const int N = 5;
  MassSpringSystem<2> mss;
  mss.setGravity({0.0, -9.81});

  Connector prev = mss.addFix({{0.0, 0.0}});
  for (int i = 1; i <= N; i++)
    {
      auto m = mss.addMass({1.0, {double(i), 0.0}});
      mss.addSpring({1.0, 100.0, {prev, m}});
      prev = m;
    }

  const size_t dim = mss.stateDim();
  Vector<> x(dim), dx(dim), ddx(dim);
  mss.getState(x, dx, ddx);

  auto func = std::make_shared<MSS_Function<2>>(mss);
  auto mass = std::make_shared<Projector>(dim, 0, 2 * N);

  std::ofstream out("output_mech_chain.txt");
  out << std::setprecision(12);
  auto write_row = [&](double t) {
    out << t;
    for (int i = 0; i < N; i++)
      out << " " << mss.masses()[i].pos(0) << " " << mss.masses()[i].pos(1);
    out << " " << mss.energy() << "\n";
  };
  write_row(0.0);

  const double e0 = mss.energy();
  double e_min = e0, e_max = e0;

  const double tend = 6.0;
  const int steps = 1200;
  SolveODE_Alpha(tend, steps, 0.8, x, dx, ddx, func, mass,
                 [&](double t, VectorView<double> x_cur) {
                   mss.setState(x_cur, dx, ddx);
                   double e = mss.energy();
                   e_min = std::min(e_min, e);
                   e_max = std::max(e_max, e);
                   write_row(t);
                 });

  std::cout << std::fixed << std::setprecision(4)
            << "  T = " << tend << " s, steps = " << steps
            << ", E0 = " << e0 << " J, E_end = " << mss.energy()
            << " J, range = [" << e_min << ", " << e_max << "]\n\n";
}

// ---------------------------------------------------------------------------
// Exercise 21.8.1(b): 2D cantilevered truss crane
// ---------------------------------------------------------------------------
void runCraneExperiment()
{
  std::cout << "=== 21.8.1(b): Cantilevered Truss Crane ===\n";
  MassSpringSystem<2> mss;
  mss.setGravity({0.0, -9.81});

  auto f0 = mss.addFix({{0.0, 0.0}});
  auto f1 = mss.addFix({{0.0, 1.0}});

  auto b1 = mss.addMass({0.5, {1.0, 0.0}});
  auto t1 = mss.addMass({0.5, {1.0, 1.0}});
  auto b2 = mss.addMass({0.5, {2.0, 0.0}});
  auto t2 = mss.addMass({0.5, {2.0, 1.0}});
  auto b3 = mss.addMass({0.5, {3.0, 0.0}});
  auto t3 = mss.addMass({0.5, {3.0, 1.0}});
  auto b4 = mss.addMass({2.0, {4.0, 0.0}}); // tip load

  auto pos_of = [&](Connector c) -> Vec<2> {
    if (c.type == Connector::FIX) return mss.fixes()[c.nr].pos;
    return mss.masses()[c.nr].pos;
  };
  auto add_beam = [&](Connector c1, Connector c2) {
    double L = norm(pos_of(c1) - pos_of(c2));
    mss.addSpring({L, 5000.0, {c1, c2}});
  };

  // Bottom chord, top chord, verticals, and triangulating diagonals
  add_beam(f0, b1); add_beam(b1, b2); add_beam(b2, b3); add_beam(b3, b4);
  add_beam(f1, t1); add_beam(t1, t2); add_beam(t2, t3);
  add_beam(b1, t1); add_beam(b2, t2); add_beam(b3, t3);
  add_beam(f1, b1); add_beam(t1, b2); add_beam(t2, b3); add_beam(t3, b4);

  std::vector<Vec<2>> init_pos;
  for (const auto & m : mss.masses()) init_pos.push_back(m.pos);

  const size_t dim = mss.stateDim();
  Vector<> x(dim), dx(dim), ddx(dim);
  mss.getState(x, dx, ddx);

  auto func = std::make_shared<MSS_Function<2>>(mss);
  auto mass = std::make_shared<Projector>(dim, 0, dim);

  std::ofstream vib("output_mech_crane_vibration.txt");
  vib << std::setprecision(12);
  vib << 0.0 << " " << mss.masses().back().pos(0) << " "
      << mss.masses().back().pos(1) << " " << mss.energy() << "\n";

  double min_tip_y = 0.0;
  double max_tip_y = 0.0;
  std::vector<Vec<2>> peak_pos = init_pos;

  const double tend = 4.0;
  const int steps = 800;
  SolveODE_Alpha(tend, steps, 0.8, x, dx, ddx, func, mass,
                 [&](double t, VectorView<double> x_cur) {
                   mss.setState(x_cur, dx, ddx);
                   double ty = mss.masses().back().pos(1);
                   if (ty < min_tip_y)
                     {
                       min_tip_y = ty;
                       for (size_t i = 0; i < mss.masses().size(); i++)
                         peak_pos[i] = mss.masses()[i].pos;
                     }
                   max_tip_y = std::max(max_tip_y, ty);
                   vib << t << " " << mss.masses().back().pos(0) << " "
                       << ty << " " << mss.energy() << "\n";
                 });

  // Save undeformed and peak-deflection edges for plotting
  std::ofstream geom("output_mech_crane_geom.txt");
  geom << std::setprecision(12);
  auto get_pos_vec = [&](Connector c, const std::vector<Vec<2>> & mpos) -> Vec<2> {
    if (c.type == Connector::FIX) return mss.fixes()[c.nr].pos;
    return mpos[c.nr];
  };
  for (const auto & sp : mss.springs())
    {
      Vec<2> a0 = get_pos_vec(sp.connectors[0], init_pos);
      Vec<2> b0 = get_pos_vec(sp.connectors[1], init_pos);
      Vec<2> ad = get_pos_vec(sp.connectors[0], peak_pos);
      Vec<2> bd = get_pos_vec(sp.connectors[1], peak_pos);
      geom << a0(0) << " " << a0(1) << " " << b0(0) << " " << b0(1) << " "
           << ad(0) << " " << ad(1) << " " << bd(0) << " " << bd(1) << "\n";
    }

  std::cout << std::fixed << std::setprecision(5)
            << "  7 masses, " << mss.springs().size() << " bars (k=5000 N/m)"
            << ", tip y in [" << min_tip_y << ", " << max_tip_y << "] m\n\n";
}

// ---------------------------------------------------------------------------
// Exercise 21.8.1(c): Constrained double pendulum
// ---------------------------------------------------------------------------
void runConstrainedDoublePendulum()
{
  std::cout << "=== 21.8.1(c): Constrained Double Pendulum ===\n";
  MassSpringSystem<2> mss;
  mss.setGravity({0.0, -9.81});

  auto f0 = mss.addFix({{0.0, 0.0}});
  auto mA = mss.addMass({1.0, {1.0, 0.0}});
  auto mB = mss.addMass({1.0, {2.0, 0.0}});
  mss.addConstraint({1.0, {f0, mA}});
  mss.addConstraint({1.0, {mA, mB}});

  const size_t dim = mss.stateDim(); // 6: 4 pos + 2 lambda
  Vector<> x(dim), dx(dim), ddx(dim);
  mss.getState(x, dx, ddx);

  auto func = std::make_shared<MSS_Function<2>>(mss);
  auto mass = std::make_shared<Projector>(dim, 0, 4);

  std::ofstream out("output_mech_double_pendulum.txt");
  out << std::setprecision(12);
  auto write_row = [&](double t) {
    Vec<2> pA = mss.masses()[0].pos;
    Vec<2> pB = mss.masses()[1].pos;
    double c1 = dot(pA, pA) - 1.0;
    double c2 = dot(pB - pA, pB - pA) - 1.0;
    out << t << " " << pA(0) << " " << pA(1) << " "
        << pB(0) << " " << pB(1) << " "
        << c1 << " " << c2 << " "
        << mss.constraints()[0].lambda << " " << mss.constraints()[1].lambda << " "
        << mss.energy() << "\n";
  };
  write_row(0.0);

  double max_viol = mss.maxConstraintViolation();
  const double e0 = mss.energy();
  double e_min = e0, e_max = e0;

  const double tend = 10.0;
  const int steps = 2000;
  SolveODE_Alpha(tend, steps, 0.8, x, dx, ddx, func, mass,
                 [&](double t, VectorView<double> x_cur) {
                   mss.setState(x_cur, dx, ddx);
                   max_viol = std::max(max_viol, mss.maxConstraintViolation());
                   double e = mss.energy();
                   e_min = std::min(e_min, e);
                   e_max = std::max(e_max, e);
                   write_row(t);
                 });

  std::cout << std::scientific << std::setprecision(3)
            << "  max |c(x)| = " << max_viol
            << std::fixed << std::setprecision(4)
            << ", E range = [" << e_min << ", " << e_max << "] J\n\n";

  if (max_viol > 1e-8)
    throw std::runtime_error("Constrained double pendulum violated constraint tolerance!");
}

// ---------------------------------------------------------------------------
// Exercise 21.8.1(d): 3D Spinning top (Kreisel) with distance constraints
// ---------------------------------------------------------------------------
void simulateTopCase(double omega0, const std::string & filename, const std::string & label,
                     double & out_z_min, double & out_z_end,
                     double & out_lz_drift, double & out_max_viol)
{
  const double g = 9.81;
  const double h = 1.0;
  const double r = 0.5;
  const double theta = 20.0 * std::numbers::pi / 180.0;

  Vec<3> e1 = {std::cos(theta), 0.0, -std::sin(theta)};
  Vec<3> e2 = {0.0, 1.0, 0.0};
  Vec<3> e3 = {std::sin(theta), 0.0, std::cos(theta)};

  auto cross = [](const Vec<3> & a, const Vec<3> & b) -> Vec<3> {
    return {
      a(1) * b(2) - a(2) * b(1),
      a(2) * b(0) - a(0) * b(2),
      a(0) * b(1) - a(1) * b(0)
    };
  };

  MassSpringSystem<3> mss;
  mss.setGravity({0.0, 0.0, -g});
  auto pivot = mss.addFix({{0.0, 0.0, 0.0}});

  Vec<3> omega_vec = omega0 * e3;
  std::vector<Connector> mconn;
  for (int j = 0; j < 3; j++)
    {
      double phi = 2.0 * std::numbers::pi * j / 3.0;
      Vec<3> p = h * e3 + r * (std::cos(phi) * e1 + std::sin(phi) * e2);
      Vec<3> v = cross(omega_vec, p);
      mconn.push_back(mss.addMass({1.0, p, v}));
    }

  const double L_pivot = std::sqrt(r * r + h * h);
  const double L_edge = std::sqrt(3.0) * r;
  for (int j = 0; j < 3; j++)
    mss.addConstraint({L_pivot, {pivot, mconn[j]}});
  for (int j = 0; j < 3; j++)
    mss.addConstraint({L_edge, {mconn[j], mconn[(j + 1) % 3]}});

  const size_t dim = mss.stateDim(); // 9 + 6 = 15
  Vector<> x(dim), dx(dim), ddx(dim);
  mss.getState(x, dx, ddx);

  auto func = std::make_shared<MSS_Function<3>>(mss);
  auto mass = std::make_shared<Projector>(dim, 0, 9);

  auto calc_cm_and_lz = [&]() -> std::pair<Vec<3>, double> {
    Vec<3> cm = 0.0;
    double lz = 0.0;
    for (const auto & m : mss.masses())
      {
        cm = cm + (1.0 / 3.0) * m.pos;
        lz += m.mass * (m.pos(0) * m.vel(1) - m.pos(1) * m.vel(0));
      }
    return {cm, lz};
  };

  std::ofstream out(filename);
  out << std::setprecision(12);
  auto [cm0, lz0] = calc_cm_and_lz();
  out << 0.0 << " " << cm0(0) << " " << cm0(1) << " " << cm0(2) << " "
      << lz0 << " " << mss.maxConstraintViolation() << " " << mss.energy() << "\n";

  out_z_min = cm0(2);
  out_max_viol = mss.maxConstraintViolation();
  double max_lz_diff = 0.0;

  const double tend = 6.0;
  const int steps = 3000;
  SolveODE_Alpha(tend, steps, 0.8, x, dx, ddx, func, mass,
                 [&](double t, VectorView<double> x_cur) {
                   mss.setState(x_cur, dx, ddx);
                   auto [cm, lz] = calc_cm_and_lz();
                   double viol = mss.maxConstraintViolation();
                   out_z_min = std::min(out_z_min, cm(2));
                   out_max_viol = std::max(out_max_viol, viol);
                   max_lz_diff = std::max(max_lz_diff, std::abs(lz - lz0));
                   out << t << " " << cm(0) << " " << cm(1) << " " << cm(2) << " "
                       << lz << " " << viol << " " << mss.energy() << "\n";
                 });

  auto [cm_end, lz_end] = calc_cm_and_lz();
  out_z_end = cm_end(2);
  out_lz_drift = max_lz_diff;

  std::cout << "  " << label << ": z_cm(0)=" << std::fixed << std::setprecision(4) << cm0(2)
            << ", z_cm_min=" << out_z_min << ", z_cm(T)=" << out_z_end
            << ", Lz0=" << lz0 << ", max|dLz|=" << std::scientific << std::setprecision(3) << max_lz_diff
            << ", max|c|=" << out_max_viol << "\n";
}

void runSpinningTopExperiment()
{
  std::cout << "=== 21.8.1(d): 3D Spinning Top (Kreisel) ===\n";
  double zmin1, zend1, dlz1, viol1;
  double zmin2, zend2, dlz2, viol2;
  simulateTopCase(30.0, "output_mech_spinning_top.txt", "Spinning (omega=30)", zmin1, zend1, dlz1, viol1);
  simulateTopCase(0.0,  "output_mech_top_nonspinning.txt", "Non-spinning (omega=0)", zmin2, zend2, dlz2, viol2);
  std::cout << "\n";

  if (viol1 > 1e-8 || viol2 > 1e-8)
    throw std::runtime_error("Spinning top violated constraint tolerance!");
  if (zmin1 < 0.75 || zmin2 > 0.0)
    throw std::runtime_error("Spinning top physical behavior check failed!");
}

// ---------------------------------------------------------------------------
// Exercise 21.8.2(a): Pendulum energy over 1000 periods
// ---------------------------------------------------------------------------
class PendulumFirstOrderRHS : public NonlinearFunction
{
  double m_g_over_l;
public:
  PendulumFirstOrderRHS(double g, double l) : m_g_over_l(g / l) {}
  size_t dimX() const override { return 2; }
  size_t dimF() const override { return 2; }
  void evaluate(VectorView<double> y, VectorView<double> f) const override
  {
    f(0) = y(1);
    f(1) = -m_g_over_l * std::sin(y(0));
  }
  void evaluateDeriv(VectorView<double> y, MatrixView<double> df) const override
  {
    df = 0.0;
    df(0, 1) = 1.0;
    df(1, 0) = -m_g_over_l * std::cos(y(0));
  }
};

class PendulumSecondOrderRHS : public NonlinearFunction
{
  double m_g_over_l;
public:
  PendulumSecondOrderRHS(double g, double l) : m_g_over_l(g / l) {}
  size_t dimX() const override { return 1; }
  size_t dimF() const override { return 1; }
  void evaluate(VectorView<double> x, VectorView<double> f) const override
  {
    f(0) = -m_g_over_l * std::sin(x(0));
  }
  void evaluateDeriv(VectorView<double> x, MatrixView<double> df) const override
  {
    df(0, 0) = -m_g_over_l * std::cos(x(0));
  }
};

double exactPendulumPeriod(double alpha0, double g, double l)
{
  // Complete elliptic integral K(k) via arithmetic-geometric mean, k = sin(alpha0 / 2)
  double k = std::sin(0.5 * alpha0);
  double a = 1.0;
  double b = std::sqrt(1.0 - k * k);
  for (int i = 0; i < 20; i++)
    {
      double an = 0.5 * (a + b);
      double bn = std::sqrt(a * b);
      a = an;
      b = bn;
    }
  double K = 0.5 * std::numbers::pi / a;
  return 4.0 * std::sqrt(l / g) * K;
}

void runPendulumEnergy1000Periods()
{
  std::cout << "=== 21.8.2(a): Pendulum Energy over 1000 Periods ===\n";
  const double g = 9.81;
  const double l = 1.0;
  const double alpha0 = 1.0;
  const double T_period = exactPendulumPeriod(alpha0, g, l);
  const int n_periods = 1000;
  const int steps_per_period = 100;
  const int total_steps = n_periods * steps_per_period;
  const double tend = n_periods * T_period;
  const double dt = tend / total_steps;

  auto energy = [&](double alpha, double omega) {
    return 0.5 * omega * omega + (g / l) * (1.0 - std::cos(alpha));
  };
  const double E0 = energy(alpha0, 0.0);

  auto rhs1 = std::make_shared<PendulumFirstOrderRHS>(g, l);
  auto rhs2 = std::make_shared<PendulumSecondOrderRHS>(g, l);

  ExplicitEuler ee(rhs1);
  ImplicitEuler ie(rhs1);
  CrankNicolson cn(rhs1);
  StormerVerlet sv(rhs2);

  Vector<> y_ee = {alpha0, 0.0};
  Vector<> y_ie = {alpha0, 0.0};
  Vector<> y_cn = {alpha0, 0.0};
  Vector<> x_sv = {alpha0};
  Vector<> v_sv = {0.0};

  struct Stats {
    double e_min, e_max, e_end, max_rel_err;
    bool overflowed = false;
    int overflow_step = -1;
  };
  Stats s_ee{E0, E0, E0, 0.0}, s_ie{E0, E0, E0, 0.0}, s_cn{E0, E0, E0, 0.0}, s_sv{E0, E0, E0, 0.0};

  auto update_stats = [&](Stats & s, double e, int step) {
    if (!std::isfinite(e) || e > 1e6)
      {
        if (!s.overflowed)
          {
            s.overflowed = true;
            s.overflow_step = step;
          }
        return;
      }
    s.e_min = std::min(s.e_min, e);
    s.e_max = std::max(s.e_max, e);
    s.e_end = e;
    s.max_rel_err = std::max(s.max_rel_err, std::abs(e - E0) / E0);
  };

  std::ofstream out("output_mech_pendulum_energy.txt");
  out << std::setprecision(10);
  out << 0.0 << " " << E0 << " " << E0 << " " << E0 << " " << E0 << "\n";

  for (int i = 1; i <= total_steps; i++)
    {
      if (!s_ee.overflowed)
        {
          ee.doStep(dt, y_ee);
          update_stats(s_ee, energy(y_ee(0), y_ee(1)), i);
        }
      ie.doStep(dt, y_ie);
      update_stats(s_ie, energy(y_ie(0), y_ie(1)), i);

      cn.doStep(dt, y_cn);
      update_stats(s_cn, energy(y_cn(0), y_cn(1)), i);

      sv.doStep(dt, x_sv, v_sv);
      update_stats(s_sv, energy(x_sv(0), v_sv(0)), i);

      if (i % 50 == 0)
        {
          double e_ee_out = s_ee.overflowed ? std::numeric_limits<double>::quiet_NaN()
                                            : energy(y_ee(0), y_ee(1));
          out << double(i) / steps_per_period << " "
              << e_ee_out << " "
              << energy(y_ie(0), y_ie(1)) << " "
              << energy(y_cn(0), y_cn(1)) << " "
              << energy(x_sv(0), v_sv(0)) << "\n";
        }
    }

  std::cout << std::fixed << std::setprecision(6)
            << "  T_period = " << T_period << " s, dt = " << dt << " s, E0 = " << E0 << "\n"
            << "  ExplicitEuler:  E_max/E0 = " << s_ee.e_max / E0
            << ", E_end/E0 = " << s_ee.e_end / E0
            << (s_ee.overflowed ? (" (exceeded 1e6 at period " + std::to_string(s_ee.overflow_step / steps_per_period) + ")") : "") << "\n"
            << "  ImplicitEuler:  E_end/E0 = " << std::scientific << std::setprecision(3) << s_ie.e_end / E0
            << ", E_min/E0 = " << s_ie.e_min / E0 << "\n"
            << "  CrankNicolson:  E_end/E0 = " << std::fixed << std::setprecision(8) << s_cn.e_end / E0
            << ", max|E-E0|/E0 = " << std::scientific << std::setprecision(3) << s_cn.max_rel_err << "\n"
            << "  StormerVerlet:  E_end/E0 = " << std::fixed << std::setprecision(8) << s_sv.e_end / E0
            << ", max|E-E0|/E0 = " << std::scientific << std::setprecision(3) << s_sv.max_rel_err << "\n\n";
}

// ---------------------------------------------------------------------------
// Exercise 21.8.2(b): Störmer-Verlet stability limit vs linearized eigenvalues
// ---------------------------------------------------------------------------
void runVerletStabilityExperiment()
{
  std::cout << "=== 21.8.2(b): Störmer-Verlet Stability vs Linearized Eigenvalues ===\n";
  const double k = 100.0;
  const double m = 1.0;

  std::ofstream out("output_mech_verlet_stability.txt");
  out << std::setprecision(10);

  for (int N : {1, 2, 4, 8, 16})
    {
      MassSpringSystem<2> mss;
      mss.setGravity({0.0, 0.0});
      Connector prev = mss.addFix({{0.0, 0.0}});
      for (int j = 1; j <= N; j++)
        {
          auto mj = mss.addMass({m, {double(j), 0.0}});
          mss.addSpring({1.0, k, {prev, mj}});
          prev = mj;
        }

      auto func = std::make_shared<MSS_Function<2>>(mss);
      size_t dim = func->dimX();
      Vector<> x_eq(dim), dx(dim), ddx(dim);
      mss.getState(x_eq, dx, ddx);

      // Compute omega_max^2 = lambda_max(-J) by power iteration on longitudinal components
      Matrix<double> J(dim, dim);
      func->evaluateDeriv(x_eq, J);

      Vector<> v(dim), w(dim);
      v = 0.0;
      for (int j = 0; j < N; j++)
        v(2 * j) = (j % 2 == 0) ? 1.0 : -1.0;
      v *= 1.0 / norm(v);

      double lambda_max = 0.0;
      for (int it = 0; it < 500; it++)
        {
          w = -1.0 * (J * v);
          lambda_max = dot(v, w);
          double nw = norm(w);
          v = (1.0 / nw) * w;
        }
      double omega_max_mat = std::sqrt(lambda_max);
      double omega_max_exact = 2.0 * std::sqrt(k / m) * std::cos(std::numbers::pi / (2.0 * N + 1.0));
      double tau_theory = 2.0 / omega_max_mat;

      auto is_stable = [&](double dt) -> bool {
        Vector<> x(dim), v0(dim);
        x = x_eq;
        v0 = 0.0;
        for (int j = 0; j < N; j++)
          x(2 * j) += ((j % 2 == 0) ? 1.0 : -1.0) * 1e-5;
        const int test_steps = 500;
        SolveODE_Verlet(dt * test_steps, test_steps, x, v0, func);
        double diff = norm(x - x_eq);
        return std::isfinite(diff) && diff < 1e-2;
      };

      double lo = 0.5 * tau_theory;
      double hi = 1.5 * tau_theory;
      for (int it = 0; it < 35; it++)
        {
          double mid = 0.5 * (lo + hi);
          if (is_stable(mid)) lo = mid;
          else hi = mid;
        }
      double tau_emp = 0.5 * (lo + hi);
      double rel_diff = std::abs(tau_emp - tau_theory) / tau_theory;

      std::cout << "  N=" << std::setw(2) << N
                << " | omega_max(J)=" << std::fixed << std::setprecision(5) << omega_max_mat
                << " (closed-form=" << omega_max_exact << ")"
                << " | tau_theory=" << tau_theory
                << " | tau_emp=" << tau_emp
                << " | rel_diff=" << std::scientific << std::setprecision(2) << rel_diff << "\n";

      out << N << " " << omega_max_mat << " " << omega_max_exact << " "
          << tau_theory << " " << tau_emp << " " << rel_diff << "\n";
    }
  std::cout << "\n";
}

// ---------------------------------------------------------------------------
// Exercise 21.8.2(c): Pendulum as DAE with Generalized-alpha (rhoinf = 1 vs 0.8)
// ---------------------------------------------------------------------------
void runDAEPendulumCase(double rhoinf, const std::string & filename, bool require_converge)
{
  const double g = 9.81;
  const double m = 1.0;
  const double l = 1.0;

  MassSpringSystem<2> mss;
  mss.setGravity({0.0, -g});
  auto f0 = mss.addFix({{0.0, 0.0}});
  auto m0 = mss.addMass({m, {l, 0.0}});
  mss.addConstraint({l, {f0, m0}});

  const size_t dim = mss.stateDim(); // 3: x, y, lambda
  Vector<> x(dim), dx(dim), ddx(dim);
  mss.getState(x, dx, ddx);
  // Consistent initial acceleration for mass released from rest at (l, 0)
  ddx(0) = 0.0;
  ddx(1) = -g;
  ddx(2) = 0.0;

  auto func = std::make_shared<MSS_Function<2>>(mss);
  auto mass = std::make_shared<Projector>(dim, 0, 2);

  std::ofstream out(filename);
  out << std::setprecision(12);
  auto write_row = [&](double t) {
    double px = mss.masses()[0].pos(0);
    double py = mss.masses()[0].pos(1);
    double c_val = px * px + py * py - l * l;
    double lam = mss.constraints()[0].lambda;
    double lam_exact = (3.0 * m * g * py) / (2.0 * l * l);
    out << t << " " << px << " " << py << " " << c_val << " " << lam << " " << lam_exact << "\n";
  };
  write_row(0.0);

  double max_c = 0.0;
  double max_lam_err = 0.0;
  double t_last = 0.0;
  bool diverged = false;
  const double tend = 10.0;
  const int steps = 1000;

  try
    {
      SolveODE_Alpha(tend, steps, rhoinf, x, dx, ddx, func, mass,
                     [&](double t, VectorView<double> x_cur) {
                       mss.setState(x_cur, dx, ddx);
                       double py = mss.masses()[0].pos(1);
                       double c_val = mss.maxConstraintViolation();
                       double lam_exact = (3.0 * m * g * py) / (2.0 * l * l);
                       max_c = std::max(max_c, c_val);
                       max_lam_err = std::max(max_lam_err, std::abs(mss.constraints()[0].lambda - lam_exact));
                       t_last = t;
                       write_row(t);
                     });
    }
  catch (const std::exception & e)
    {
      diverged = true;
      std::cout << "  rho_inf = " << std::fixed << std::setprecision(1) << rhoinf
                << ": Newton diverged after t = " << std::setprecision(2) << t_last
                << " s (" << e.what() << ")";
    }
  out.flush();
  out.close();

  if (!diverged)
    {
      std::cout << "  rho_inf = " << std::fixed << std::setprecision(1) << rhoinf
                << ": completed [0, " << std::setprecision(1) << t_last << "] s";
    }
  std::cout << ", max |c(x)| = " << std::scientific << std::setprecision(3) << max_c
            << ", max |lambda - lambda_exact| = " << max_lam_err << "\n";

  if (require_converge && (diverged || max_c >= 1e-10))
    throw std::runtime_error("DAE pendulum failed convergence or constraint check!");
}

void runDAEPendulumExperiment()
{
  std::cout << "=== 21.8.2(c): Pendulum as DAE (Generalized-alpha) ===\n";
  runDAEPendulumCase(1.0, "output_mech_dae_pendulum_rho1.txt", false);
  runDAEPendulumCase(0.8, "output_mech_dae_pendulum_rho08.txt", true);
  std::cout << "\n";
}

} // namespace

int main()
{
  runDerivativeVerification();
  runChainExperiment();
  runCraneExperiment();
  runConstrainedDoublePendulum();
  runSpinningTopExperiment();
  runPendulumEnergy1000Periods();
  runVerletStabilityExperiment();
  runDAEPendulumExperiment();
  return 0;
}
