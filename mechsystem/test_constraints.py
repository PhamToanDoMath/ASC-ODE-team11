import math
import sys
sys.path.append('../build/mechsystem')

from mass_spring import *


def test_2d_constrained_pendulum():
    mss = MassSpringSystem2d()
    mss.gravity = (0.0, -9.81)
    f0 = mss.add(Fix((0.0, 0.0)))
    m0 = mss.add(Mass(1.0, (1.0, 0.0), (0.0, 0.0)))
    mss.add(DistanceConstraint(1.0, (f0, m0)))

    mss.simulate(2.0, 200, rhoinf=0.8)
    assert mss.maxConstraintViolation() < 1e-10
    assert abs(mss.energy()) < 1e-2
    assert len(mss.getState()) == 3
    print("2D constrained pendulum OK: viol =", mss.maxConstraintViolation(),
          "lam =", mss.constraints[0].lam)


def test_3d_spinning_top():
    mss = MassSpringSystem3d()
    mss.gravity = (0.0, 0.0, -9.81)
    pivot = mss.add(Fix((0.0, 0.0, 0.0)))

    theta = math.radians(20.0)
    e1 = (math.cos(theta), 0.0, -math.sin(theta))
    e2 = (0.0, 1.0, 0.0)
    e3 = (math.sin(theta), 0.0, math.cos(theta))
    h, r, omega0 = 1.0, 0.5, 30.0

    mconns = []
    for j in range(3):
        phi = 2.0 * math.pi * j / 3.0
        p = tuple(h * e3[k] + r * (math.cos(phi) * e1[k] + math.sin(phi) * e2[k]) for k in range(3))
        wx, wy, wz = (omega0 * e3[k] for k in range(3))
        v = (wy * p[2] - wz * p[1], wz * p[0] - wx * p[2], wx * p[1] - wy * p[0])
        mconns.append(mss.add(Mass(1.0, p, v)))

    L_piv = math.sqrt(r * r + h * h)
    L_edge = math.sqrt(3.0) * r
    for j in range(3):
        mss.add(DistanceConstraint(L_piv, (pivot, mconns[j])))
        mss.add(DistanceConstraint(L_edge, (mconns[j], mconns[(j + 1) % 3])))

    mss.simulate(1.0, 500, rhoinf=0.8)
    z_cm = sum(m.pos[2] for m in mss.masses) / 3.0
    assert mss.maxConstraintViolation() < 1e-10
    assert z_cm > 0.75
    print("3D spinning top OK: z_cm =", z_cm, "viol =", mss.maxConstraintViolation())


def test_verlet_python():
    mss = MassSpringSystem2d()
    mss.gravity = (0.0, 0.0)
    f0 = mss.add(Fix((0.0, 0.0)))
    m0 = mss.add(Mass(1.0, (1.1, 0.0)))
    mss.add(Spring(1.0, 100.0, (f0, m0)))

    e0 = mss.energy()
    mss.simulateVerlet(1.0, 200)
    e1 = mss.energy()
    assert abs(e1 - e0) / e0 < 1e-2
    print("2D Verlet OK: E0 =", e0, "E1 =", e1)


if __name__ == "__main__":
    test_2d_constrained_pendulum()
    test_3d_spinning_top()
    test_verlet_python()
    print("All Python constraint & Verlet checks passed.")
