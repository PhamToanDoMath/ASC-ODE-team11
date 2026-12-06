#include <iostream>
#include <autodiff.hpp>


using namespace ASC_ode;


template <typename T>
T func1 (T x, T y)
{
  return x * sin(y);
}



int main()
{
  double x = 1, y = 2;
  AutoDiff<2> adx = Variable<0>(x);
  AutoDiff<2> ady = Variable<1>(y);

  std::cout << "adx = " << adx << std::endl;
  std::cout << "ady = " << ady << std::endl;

  AutoDiff<2> sum = adx + ady;
  std::cout << "sum = " << sum << std::endl;

  AutoDiff<2> diff = adx - ady;
  std::cout << "diff = " << diff << std::endl;

  AutoDiff<2> prod = adx * ady;
  std::cout << "prod = " << prod << std::endl;

  AutoDiff<2> quotient = adx / ady;
  std::cout << "quotient = " << quotient << std::endl;

    AutoDiff<2> cosResult = cos(ady);
  std::cout << "cos(ady) = " << cosResult << std::endl;

  AutoDiff<2> expResult = exp(ady);
  std::cout << "exp(ady) = " << expResult << std::endl;

  AutoDiff<2> logResult = log(ady);
  std::cout << "log(ady) = " << logResult << std::endl;

  std::cout << "func1(adx, ady) = " << func1(adx, ady) << std::endl;

  double eps = 1e-8;
  std::cout << "numdiff df/dx = " << (func1(x + eps, y) - func1(x-eps, y)) / (2*eps) << std::endl;
  std::cout << "numdiff df/dy = " << (func1(x, y + eps) - func1(x, y-eps)) / (2*eps) << std::endl;


  {
    // we can do second derivatives:
    AutoDiff<1, AutoDiff<1>> addx{Variable<0>(2)};
    std::cout << "addx = " << addx << std::endl;
    // func = x*x
    // func' = 2*x
    // func'' = 2
    std::cout << "addx*addx = " << addx * addx << std::endl;

    // sin(addx) needs cos for AutoDiff, which is an exercise:
    // std::cout << "sin(addx) = " << sin(addx) << std::endl;
  }
  return 0;
}