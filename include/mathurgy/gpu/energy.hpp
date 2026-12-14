#pragma once
#include <mathurgy/gpu/matrix.hpp>
#include <mathurgy/gpu/scan.hpp>
#include <cmath>
#include <span>

namespace mathurgy::gpu {

// Immutable edge topology and interleaved (stiffness, rest length) parameters.
// Ingest host data once; device producers must establish the same invariants.
inline void validate_springs(std::uint32_t vertices, std::span<const std::uint32_t> endpoints,
                            std::span<const float> parameters) {
    if (!vertices || vertices > 65535 || endpoints.empty() || endpoints.size() % 2 ||
        endpoints.size() > 65535u * 256 || parameters.size() != endpoints.size())
        throw std::invalid_argument("invalid spring topology extent");
    for (auto v : endpoints)
        if (v >= vertices) throw std::invalid_argument("spring endpoint out of range");
    for (auto p : parameters)
        if (p < 0 || (p != 0 && !std::isnormal(p))) throw std::invalid_argument("invalid spring parameter");
}

// E = k/2 (|xa-xb|-rest)^2. Output is per-edge energy and gradient at a;
// the gradient at b is its negation. At coincidence choose zero generalized
// gradient (the energy is nondifferentiable there for positive k and rest).
// Positions and intermediate arithmetic must be finite and normal or zero.
template<class Device, class Pipeline, class Buffer>
void spring_energy(Device& device, Pipeline& pipeline, std::uint32_t vertices,
                   std::uint32_t edges, Buffer& positions, Buffer& endpoints,
                   Buffer& parameters, Buffer& energies, Buffer& edge_gradient) {
    if (!vertices || vertices > 65535 || !edges || edges > 65535u * 128 ||
        positions.size() != matrix_bytes(vertices, 3) ||
        endpoints.size() != matrix_bytes(edges, 2) || parameters.size() != endpoints.size() ||
        energies.size() != matrix_bytes(edges, 1) || edge_gradient.size() != matrix_bytes(edges, 3))
        throw std::invalid_argument("invalid spring energy buffers");
    Buffer* reads[]{&positions, &endpoints, &parameters};
    Buffer* writes[]{&energies, &edge_gradient};
    device.dispatch(pipeline, {scan_tiles(edges)}, reads, writes, {edges, 0, 0, 0});
}

// Incidence is the stable permutation of the flattened endpoint array ordered
// by vertex. Offsets delimit each vertex's incident endpoints. Build once per
// topology; repeated evaluations reuse it, including duplicate and self edges.
template<class Device, class Pipeline, class Buffer>
void edge_gradient_sum(Device& device, Pipeline& pipeline, std::uint32_t vertices,
                       std::uint32_t edges, Buffer& offsets, Buffer& incidence,
                       Buffer& edge_gradient, Buffer& gradient) {
    if (!vertices || vertices > 65535 || !edges || edges > 65535u * 128 ||
        offsets.size() != (std::size_t(vertices) + 1) * 4 ||
        incidence.size() != matrix_bytes(edges, 2) ||
        edge_gradient.size() != matrix_bytes(edges, 3) || gradient.size() != matrix_bytes(vertices, 3))
        throw std::invalid_argument("invalid edge gradient buffers");
    Buffer* reads[]{&offsets, &incidence, &edge_gradient};
    Buffer* writes[]{&gradient};
    device.dispatch(pipeline, {vertices}, reads, writes, {vertices, 0, 0, 0});
}
}
