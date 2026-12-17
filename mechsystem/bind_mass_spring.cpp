#include <sstream>
#include <stdexcept>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl_bind.h>

#include "mass_spring.hpp"
#include "Newmark.hpp"

namespace py = pybind11;

PYBIND11_MAKE_OPAQUE(std::vector<Mass<2>>);
PYBIND11_MAKE_OPAQUE(std::vector<Fix<2>>);
PYBIND11_MAKE_OPAQUE(std::vector<Mass<3>>);
PYBIND11_MAKE_OPAQUE(std::vector<Fix<3>>);
PYBIND11_MAKE_OPAQUE(std::vector<Spring>);
PYBIND11_MAKE_OPAQUE(std::vector<DistanceConstraint>);

namespace {

template <int D>
void bindMassAndFix(py::module_ & m, const char * mass_name, const char * fix_name)
{
  py::class_<Mass<D>>(m, mass_name)
    .def_property("mass",
                  [](Mass<D> & mass) { return mass.mass; },
                  [](Mass<D> & mass, double val) { mass.mass = val; })
    .def_property_readonly("pos",
                           [](Mass<D> & mass) { return mass.pos.data(); })
    .def_property("vel",
                  [](Mass<D> & mass) { return mass.vel.data(); },
                  [](Mass<D> & mass, std::array<double, D> v) {
                    for (size_t i = 0; i < D; i++) mass.vel(i) = v[i];
                  })
    .def_property("acc",
                  [](Mass<D> & mass) { return mass.acc.data(); },
                  [](Mass<D> & mass, std::array<double, D> a) {
                    for (size_t i = 0; i < D; i++) mass.acc(i) = a[i];
                  });

  m.def("Mass", [](double mass, std::array<double, D> p) {
    Vec<D> pos;
    for (size_t i = 0; i < D; i++) pos(i) = p[i];
    return Mass<D>{mass, pos};
  });

  m.def("Mass", [](double mass, std::array<double, D> p, std::array<double, D> v) {
    Vec<D> pos, vel;
    for (size_t i = 0; i < D; i++) {
      pos(i) = p[i];
      vel(i) = v[i];
    }
    return Mass<D>{mass, pos, vel};
  });

  py::class_<Fix<D>>(m, fix_name)
    .def_property_readonly("pos",
                           [](Fix<D> & f) { return f.pos.data(); });

  m.def("Fix", [](std::array<double, D> p) {
    Vec<D> pos;
    for (size_t i = 0; i < D; i++) pos(i) = p[i];
    return Fix<D>{pos};
  });
}

template <int D>
void bindMassSpringSystem(py::module_ & m, const char * name)
{
  py::class_<MassSpringSystem<D>>(m, name)
    .def(py::init<>())
    .def("__str__", [](MassSpringSystem<D> & mss) {
      std::stringstream sstr;
      sstr << mss;
      return sstr.str();
    })
    .def_property("gravity",
                  [](MassSpringSystem<D> & mss) { return mss.getGravity(); },
                  [](MassSpringSystem<D> & mss, std::array<double, D> g) {
                    Vec<D> gv;
                    for (size_t i = 0; i < D; i++) gv(i) = g[i];
                    mss.setGravity(gv);
                  })
    .def("add", [](MassSpringSystem<D> & mss, Mass<D> mass) { return mss.addMass(mass); })
    .def("add", [](MassSpringSystem<D> & mss, Fix<D> f) { return mss.addFix(f); })
    .def("add", [](MassSpringSystem<D> & mss, Spring s) { return mss.addSpring(s); })
    .def("add", [](MassSpringSystem<D> & mss, DistanceConstraint c) { return mss.addConstraint(c); })
    .def_property_readonly("masses", [](MassSpringSystem<D> & mss) -> auto & { return mss.masses(); })
    .def_property_readonly("fixes", [](MassSpringSystem<D> & mss) -> auto & { return mss.fixes(); })
    .def_property_readonly("springs", [](MassSpringSystem<D> & mss) -> auto & { return mss.springs(); })
    .def_property_readonly("constraints", [](MassSpringSystem<D> & mss) -> auto & { return mss.constraints(); })
    .def("__getitem__", [](MassSpringSystem<D> & mss, Connector & c) {
      if (c.type == Connector::FIX) return py::cast(mss.fixes()[c.nr]);
      return py::cast(mss.masses()[c.nr]);
    })
    .def("getState", [](MassSpringSystem<D> & mss) {
      size_t dim = mss.stateDim();
      Vector<> x(dim), dx(dim), ddx(dim);
      mss.getState(x, dx, ddx);
      return std::vector<double>(x);
    })
    .def("simulate", [](MassSpringSystem<D> & mss, double tend, size_t steps, double rhoinf) {
      size_t dim = mss.stateDim();
      Vector<> x(dim), dx(dim), ddx(dim);
      mss.getState(x, dx, ddx);

      auto mss_func = std::make_shared<MSS_Function<D>>(mss);
      auto mass = std::make_shared<Projector>(dim, 0, D * mss.masses().size());

      SolveODE_Alpha(tend, static_cast<int>(steps), rhoinf, x, dx, ddx, mss_func, mass);

      mss.setState(x, dx, ddx);
    }, py::arg("tend"), py::arg("steps"), py::arg("rhoinf") = 0.8)
    .def("simulateVerlet", [](MassSpringSystem<D> & mss, double tend, size_t steps) {
      if (!mss.constraints().empty())
        throw std::runtime_error("simulateVerlet does not support distance constraints");
      size_t dim = D * mss.masses().size();
      Vector<> x(dim), dx(dim), ddx(dim);
      mss.getState(x, dx, ddx);

      auto mss_func = std::make_shared<MSS_Function<D>>(mss);
      SolveODE_Verlet(tend, static_cast<int>(steps), x, dx, mss_func);
      mss_func->evaluate(x, ddx);

      mss.setState(x, dx, ddx);
    }, py::arg("tend"), py::arg("steps"))
    .def("energy", &MassSpringSystem<D>::energy)
    .def("maxConstraintViolation", &MassSpringSystem<D>::maxConstraintViolation);
}

} // namespace

PYBIND11_MODULE(mass_spring, m) {
  m.doc() = "mass-spring-system simulator";

  bindMassAndFix<2>(m, "Mass2d", "Fix2d");
  bindMassAndFix<3>(m, "Mass3d", "Fix3d");

  py::class_<Connector>(m, "Connector");

  py::class_<Spring>(m, "Spring")
    .def(py::init<double, double, std::array<Connector, 2>>())
    .def_readwrite("length", &Spring::length)
    .def_readwrite("stiffness", &Spring::stiffness)
    .def_property_readonly("connectors",
                           [](Spring & s) { return s.connectors; });

  py::class_<DistanceConstraint>(m, "DistanceConstraint")
    .def(py::init<double, std::array<Connector, 2>>(),
         py::arg("length"), py::arg("connectors"))
    .def_readwrite("length", &DistanceConstraint::length)
    .def_property_readonly("connectors",
                           [](DistanceConstraint & c) { return c.connectors; })
    .def_readwrite("lam", &DistanceConstraint::lambda);

  py::bind_vector<std::vector<Mass<2>>>(m, "Masses2d");
  py::bind_vector<std::vector<Fix<2>>>(m, "Fixes2d");
  py::bind_vector<std::vector<Mass<3>>>(m, "Masses3d");
  py::bind_vector<std::vector<Fix<3>>>(m, "Fixes3d");
  py::bind_vector<std::vector<Spring>>(m, "Springs");
  py::bind_vector<std::vector<DistanceConstraint>>(m, "Constraints");

  bindMassSpringSystem<2>(m, "MassSpringSystem2d");
  bindMassSpringSystem<3>(m, "MassSpringSystem3d");
}
