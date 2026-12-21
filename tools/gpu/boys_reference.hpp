#pragma once
#include <array>
#include <cmath>

namespace mathurgy::qualification {

inline std::array<double,17> boys_quadrature(double t,unsigned order=16) {
    constexpr unsigned panels=4096;
    std::array<double,17> sum{};
    for (unsigned i=0;i<=panels;++i) {
        const double u=double(i)/panels, u2=u*u;
        double term=std::exp(-t*u2)*double(i==0 || i==panels?1:i%2?4:2);
        for (unsigned m=0;m<=order;++m) { sum[m]+=term; term*=u2; }
    }
    for (unsigned m=0;m<=order;++m) sum[m]/=3.*panels;
    return sum;
}

}
