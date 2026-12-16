#pragma once
#include <mathurgy/gpu/csr.hpp>
#include <mathurgy/gpu/gemm.hpp>
#include <mathurgy/gpu/layer_norm.hpp>
#include <mathurgy/gpu/neural.hpp>
#include <mathurgy/gpu/optimizer.hpp>
#include <span>
#include <vector>
#include <utility>

namespace mathurgy::gpu {

// Dense weights are row-major [input, output]. Affine parameters are channel vectors.
template<class T> struct linear_parameters { T weight, bias; };
template<class T> struct norm_parameters { T gamma, beta; };

template<class T>
struct graph_optimizer_parameters {
    linear_parameters<T> encoder_in, encoder_out, projection, expand, contract;
    norm_parameters<T> norm1, norm2, output_norm;
    linear_parameters<T> direction_in, direction_out, scale_in, scale_out;
};

template<class Pipeline>
struct optimizer_pipelines {
    Pipeline &dense, &affine, &residual, &neighbor_mean, &three, &vector;
    Pipeline &rms_partial, &rms_final, &features, &pool_partial, &pool_final, &step, &apply;
};

// A single residual graph block with a 4x expansion and two independent output heads.
// Parameter and topology storage persist; the caller owns the solver's accepted history.
template<class Device, class Pipeline>
class graph_optimizer {
    using buffer = decltype(std::declval<Device&>().allocate(4, memory::device));
    using host_parameters = graph_optimizer_parameters<std::span<const float>>;
    using resident_parameters = graph_optimizer_parameters<buffer>;

    Device& device;
    optimizer_pipelines<Pipeline> kernels;
    std::uint32_t rows, width, hidden;
    buffer offsets, neighbors;
    resident_parameters weights;
    buffer rms_workspace, rms, features, a, b, c, activated;
    buffer pooled_workspace, pooled, pooled_hidden, scale, direction, scale_logits;

    static std::uint32_t checked_rows(std::uint32_t n, std::uint32_t w) {
        if (!n || n > 65535 || !w || w > 65535)
            throw std::invalid_argument("invalid graph optimizer dimensions");
        return n;
    }

    buffer matrix(std::uint32_t r, std::uint32_t c) {
        return device.allocate(matrix_bytes(r, c), memory::device);
    }

    // All staging allocations survive the single initialization submission.
    struct pending_upload {
        buffer staging;
        buffer* destination;
    };

    static void validate_weights(const host_parameters& p, unsigned w) {
        const auto linear = [](const auto& l, unsigned k, unsigned n) {
            if (l.weight.size_bytes() != matrix_bytes(k, n) ||
                l.bias.size_bytes() != matrix_bytes(1, n))
                throw std::invalid_argument("invalid optimizer linear parameters");
        };
        const auto norm = [w](const auto& l) {
            if (l.gamma.size_bytes() != matrix_bytes(1, w) || l.beta.size() != l.gamma.size())
                throw std::invalid_argument("invalid optimizer normalization parameters");
        };
        linear(p.encoder_in, 9, w); linear(p.encoder_out, w, w);
        linear(p.projection, w, w); linear(p.expand, w, 4 * w); linear(p.contract, 4 * w, w);
        norm(p.norm1); norm(p.norm2); norm(p.output_norm);
        linear(p.direction_in, w, w); linear(p.direction_out, w, 3);
        linear(p.scale_in, w, w); linear(p.scale_out, w, 3);
    }

    resident_parameters allocate_weights(const host_parameters& p) {
        validate_weights(p, width);
        const auto allocate = [this](auto values) { return device.allocate(values.size_bytes(), memory::device); };
        const auto linear = [&](const auto& l) {
            return linear_parameters<buffer>{allocate(l.weight), allocate(l.bias)};
        };
        const auto norm = [&](const auto& n) {
            return norm_parameters<buffer>{allocate(n.gamma), allocate(n.beta)};
        };
        return {linear(p.encoder_in), linear(p.encoder_out), linear(p.projection),
                linear(p.expand), linear(p.contract), norm(p.norm1), norm(p.norm2), norm(p.output_norm),
                linear(p.direction_in), linear(p.direction_out), linear(p.scale_in), linear(p.scale_out)};
    }

    void initialize(const host_parameters& p, std::span<const std::uint32_t> row_offsets,
                    std::span<const std::uint32_t> indices) {
        validate_csr(rows, rows, row_offsets, indices);
        std::vector<pending_upload> uploads;
        const auto stage = [&](auto values, buffer& destination) {
            auto bytes = std::as_bytes(values);
            auto staging = device.allocate(bytes.size(), memory::upload);
            staging.write(bytes);
            uploads.push_back({std::move(staging), &destination});
        };
        const auto linear = [&](const auto& host, auto& resident) {
            stage(host.weight, resident.weight); stage(host.bias, resident.bias);
        };
        const auto norm = [&](const auto& host, auto& resident) {
            stage(host.gamma, resident.gamma); stage(host.beta, resident.beta);
        };
        stage(row_offsets, offsets); stage(indices, neighbors);
        linear(p.encoder_in, weights.encoder_in); linear(p.encoder_out, weights.encoder_out);
        linear(p.projection, weights.projection); linear(p.expand, weights.expand); linear(p.contract, weights.contract);
        norm(p.norm1, weights.norm1); norm(p.norm2, weights.norm2); norm(p.output_norm, weights.output_norm);
        linear(p.direction_in, weights.direction_in); linear(p.direction_out, weights.direction_out);
        linear(p.scale_in, weights.scale_in); linear(p.scale_out, weights.scale_out);
        device.begin();
        for (auto& upload : uploads) device.copy(upload.staging, *upload.destination);
        device.submit();
    }

    void linear(std::uint32_t n, std::uint32_t k, std::uint32_t out,
                buffer& input, linear_parameters<buffer>& p, buffer& output, activation op) {
        gemm_activation(device, kernels.dense, {n, out, k}, op, input, p.weight, p.bias, output);
    }

    void normalize(buffer& input, norm_parameters<buffer>& p, buffer& output) {
        affine_layer_norm(device, kernels.affine, rows, width, 1e-5f, input, p.gamma, p.beta, output);
    }

public:

    // Construction uploads immutable topology and parameters; no recording may be active.
    graph_optimizer(Device& d, optimizer_pipelines<Pipeline> p, std::uint32_t n, std::uint32_t w,
                    const host_parameters& parameters, std::span<const std::uint32_t> row_offsets,
                    std::span<const std::uint32_t> indices)
        : device(d), kernels(p), rows(checked_rows(n, w)), width(w), hidden(4 * w),
          offsets(d.allocate(row_offsets.size_bytes(), memory::device)),
          neighbors(d.allocate(indices.size_bytes(), memory::device)),
          weights(allocate_weights(parameters)),
          rms_workspace(d.allocate(rms_workspace_bytes(rows), memory::device)), rms(matrix(1, 1)),
          features(matrix(rows, 9)), a(matrix(rows, width)), b(matrix(rows, width)), c(matrix(rows, width)),
          activated(matrix(rows, hidden)),
          pooled_workspace(d.allocate(mean_workspace_bytes(rows, width), memory::device)),
          pooled(matrix(1, width)), pooled_hidden(matrix(1, width)),
          scale(matrix(1, 3)), direction(matrix(rows, 3)), scale_logits(matrix(1, 3)) {
        initialize(parameters, row_offsets, indices);
    }

    // Records a complete inference in the caller's active batch. Inputs and outputs
    // must be distinct from each other except for read-only aliases. The two histories and
    // previous log scale are inputs; the returned proposal is not an accepted displacement.
    void record(buffer& gradient, buffer& last_gradient, buffer& last_update, buffer& pinned,
                buffer& old_log, buffer& raw_gradient, buffer& next_log, buffer& update) {
        masked_rms(device, kernels.rms_partial, kernels.rms_final, rows, gradient, pinned, rms_workspace, rms);
        history_features(device, kernels.features, rows, gradient, last_gradient, last_update,
                         pinned, rms, old_log, features, raw_gradient);
        linear(rows, 9, width, features, weights.encoder_in, b, activation::silu);
        linear(rows, width, width, b, weights.encoder_out, c, activation::identity);
        normalize(c, weights.norm1, a);
        csr_mean(device, kernels.neighbor_mean, rows, rows, width, a, offsets, neighbors, b);
        gemm_residual(device, kernels.residual, {rows, width, width}, b, weights.projection.weight,
                      weights.projection.bias, c, a);
        normalize(a, weights.norm2, b);
        linear(rows, width, hidden, b, weights.expand, activated, activation::gelu);
        gemm_residual(device, kernels.residual, {rows, width, hidden}, activated, weights.contract.weight,
                      weights.contract.bias, a, c);
        normalize(c, weights.output_norm, a);
        // Both heads consume normalized features and produce independent intermediates.
        const column_mean_job pool(rows, width, a, pooled_workspace, pooled);
        linear(rows, width, width, a, weights.direction_in, b, activation::silu);
        pool.record_partials(device, kernels.pool_partial);
        buffer* head_inputs[]{&b, &pooled_workspace};
        device.prepare_reads(head_inputs);
        gemm_three(device, kernels.three, rows, width, activation::tanh,
                   b, weights.direction_out.weight, weights.direction_out.bias, direction);
        pool.record_final(device, kernels.pool_final);
        gemv_activation(device, kernels.vector, width, width, activation::silu,
                        pooled, weights.scale_in.weight, weights.scale_in.bias, pooled_hidden);
        gemm_three(device, kernels.three, 1, width, activation::identity,
                   pooled_hidden, weights.scale_out.weight, weights.scale_out.bias, scale_logits);
        step_scale(device, kernels.step, -20.f, scale_logits, old_log, next_log, scale);
        scale_direction(device, kernels.apply, rows, direction, scale, update);
    }
};
}
