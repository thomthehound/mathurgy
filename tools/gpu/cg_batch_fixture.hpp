#pragma once
#include <mathurgy/core/convergence.hpp>
#include <vector>
#include <span>
#include <cmath>
#include <stdexcept>
#include <cstdint>

namespace mathurgy::qualification {

// Independent coefficient populations sharing a symmetric sparse topology.
struct csr_cg_batch_fixture {
    std::vector<std::uint32_t> offsets, columns;
    std::vector<float> values, rhs, initial, inverse, expected;

    csr_cg_batch_fixture(unsigned n, unsigned count, bool mixed, bool wide = false)
        : offsets(n+1), rhs(std::size_t(n)*count), initial(rhs.size()),
          inverse(rhs.size()), expected(rhs.size()) {
        for (unsigned r=0;r<n;++r) {
            if (wide && r>=13) columns.push_back(r-13);
            if (wide && r>=5) columns.push_back(r-5);
            if (r) columns.push_back(r-1);
            columns.push_back(r);
            if (r+1<n) columns.push_back(r+1);
            if (wide && r+5<n) columns.push_back(r+5);
            if (wide && r+13<n) columns.push_back(r+13);
            offsets[r+1]=static_cast<std::uint32_t>(columns.size());
        }
        values.resize(columns.size()*count);
        for (unsigned system=0;system<count;++system) {
            const auto base=std::size_t(system)*n, first=std::size_t(system)*columns.size();
            for (unsigned r=0;r<n;++r) {
                expected[base+r]=float(int((r+3*system)%17)-8)/8.f;
                initial[base+r]=mixed && system==0 ? expected[base+r] : float(int((r+system)%5)-2)/16.f;
            }
            for (unsigned r=0;r<n;++r) {
                const float shift=0.5f*float(1u<<(system%4));
                const float diagonal=wide ? 0.5f*float(offsets[r+1]-offsets[r]-1)+shift
                                          : 4.f+float((r+system)%4);
                inverse[base+r]=1.f/diagonal;
                for (auto j=offsets[r];j<offsets[r+1];++j) {
                    const float value=columns[j]==r ? diagonal : -0.5f;
                    values[first+j]=mixed && system==1 ? -value : value;
                    rhs[base+r]+=values[first+j]*expected[base+columns[j]];
                }
            }
        }
    }

    unsigned verify(unsigned n, std::span<const float> actual, std::span<const iteration_state> states,
                    float tolerance, unsigned budget, bool mixed) const {
        unsigned iterations=0;
        for (std::size_t system=0;system<states.size();++system) {
            const auto& state=states[system];
            const auto base=system*n, first=system*columns.size();
            const auto terminal=!budget && !(mixed && system==0) ? iteration_status::running :
                mixed && system==1 ? iteration_status::breakdown : iteration_status::residual_converged;
            if (state.status!=terminal || state.iterations>budget ||
                (budget && !(mixed && system<2) && !state.iterations) ||
                !std::isfinite(state.residual_squared) || state.residual_squared<0 ||
                !std::isfinite(state.coefficient))
                throw std::runtime_error("batched CSR CG state mismatch");
            const bool unchanged=!budget || (mixed && system<2);
            if (unchanged && (state.iterations || state.coefficient!=0.f))
                throw std::runtime_error("batched CSR CG initial state mismatch");
            double squared=0;
            for (unsigned r=0;r<n;++r) {
                const float observed=actual[base+r];
                if (!std::isfinite(observed) ||
                    (unchanged ? observed!=initial[base+r] :
                     std::abs(observed-expected[base+r])>2e-5f))
                    throw std::runtime_error("batched CSR CG solution mismatch");
                double ax=0;
                for (auto j=offsets[r];j<offsets[r+1];++j)
                    ax+=double(values[first+j])*actual[base+columns[j]];
                const double error=double(rhs[base+r])-ax;
                squared+=error*error;
            }
            if (terminal==iteration_status::residual_converged &&
                (state.residual_squared>tolerance || squared>4*double(tolerance)))
                throw std::runtime_error("batched CSR CG residual mismatch");
            iterations+=state.iterations;
        }
        return iterations;
    }
};
}
