#pragma once
#include <mathurgy/gpu/matrix.hpp>
#include <mathurgy/gpu/runtime.hpp>
#include <bit>
#include <cmath>

namespace mathurgy::gpu {

// One graph; three components per row. Nonzero uint masks exclude rows.
constexpr std::uint32_t rms_tiles(std::uint32_t rows) {
    if (!rows || rows > 65535u * 256) throw std::invalid_argument("invalid RMS rows");
    return (rows + 255) / 256;
}
constexpr std::size_t rms_workspace_bytes(std::uint32_t rows) {
    return std::size_t(rms_tiles(rows)) * 16;
}

template<class Device, class Pipeline, class Buffer>
void masked_rms(Device& device, Pipeline& partial, Pipeline& final, std::uint32_t rows,
                Buffer& input, Buffer& pinned, Buffer& workspace, Buffer& rms) {
    const auto tiles = rms_tiles(rows);
    if (input.size() != matrix_bytes(rows, 3) || pinned.size() != matrix_bytes(rows, 1) ||
        workspace.size() != rms_workspace_bytes(rows) || rms.size() != sizeof(float))
        throw std::invalid_argument("invalid masked RMS buffers");
    Buffer* reads[]{&input, &pinned};
    Buffer* writes[]{&workspace};
    device.dispatch(partial, {tiles}, reads, writes, {rows, 0, 0, 0});
    Buffer* final_reads[]{&workspace};
    Buffer* final_writes[]{&rms};
    device.dispatch(final, {1}, final_reads, final_writes, {tiles, 0, 0, 0});
}

template<class Device, class Pipeline, class Buffer>
void history_features(Device& device, Pipeline& pipeline, std::uint32_t rows,
                      Buffer& gradient, Buffer& last_gradient, Buffer& last_update,
                      Buffer& pinned, Buffer& rms, Buffer& log_scale,
                      Buffer& features, Buffer& raw_gradient) {
    if (!rows || rows > 65535u * 128 || gradient.size() != matrix_bytes(rows, 3) ||
        last_gradient.size() != gradient.size() || last_update.size() != gradient.size() ||
        raw_gradient.size() != gradient.size() || pinned.size() != matrix_bytes(rows, 1) ||
        rms.size() != sizeof(float) || log_scale.size() != 3 * sizeof(float) ||
        features.size() != matrix_bytes(rows, 9))
        throw std::invalid_argument("invalid history feature buffers");
    Buffer* reads[]{&gradient, &last_gradient, &last_update, &pinned, &rms, &log_scale};
    Buffer* writes[]{&features, &raw_gradient};
    device.dispatch(pipeline, {(rows + 127) / 128}, reads, writes, {rows, 0, 0, 0});
}

constexpr std::uint32_t mean_tiles(std::uint32_t rows) {
    if (!rows || rows > 65535u * 128) throw std::invalid_argument("invalid mean rows");
    return (rows + 127) / 128;
}
constexpr std::size_t mean_workspace_bytes(std::uint32_t rows, std::uint32_t cols) {
    return matrix_bytes(mean_tiles(rows), cols);
}

// The partials and their consumer can be separated by independent work.
template<class Buffer>
class column_mean_job {
    std::uint32_t rows, cols, tiles;
    Buffer& input;
    Buffer& workspace;
    Buffer& output;
public:
    column_mean_job(std::uint32_t rows, std::uint32_t cols,
                    Buffer& input, Buffer& workspace, Buffer& output)
        : rows(rows), cols(cols), tiles(mean_tiles(rows)),
          input(input), workspace(workspace), output(output) {
        if (!cols || cols > 65535u * 16 || input.size() != matrix_bytes(rows, cols) ||
            workspace.size() != matrix_bytes(tiles, cols) || output.size() != matrix_bytes(1, cols))
            throw std::invalid_argument("invalid column mean buffers");
    }

    template<class Device, class Pipeline>
    void record_partials(Device& device, Pipeline& partial) const {
        Buffer* reads[]{&input};
        Buffer* writes[]{&workspace};
        device.dispatch(partial, {(cols + 15) / 16, tiles}, reads, writes, {rows, cols, 0, 0});
    }

    template<class Device, class Pipeline>
    void record_final(Device& device, Pipeline& final) const {
        Buffer* reads[]{&workspace};
        Buffer* writes[]{&output};
        device.dispatch(final, {(cols + 15) / 16}, reads, writes, {tiles, cols, rows, 0});
    }
};

template<class Device, class Pipeline, class Buffer>
void column_mean(Device& device, Pipeline& partial, Pipeline& final,
                 std::uint32_t rows, std::uint32_t cols,
                 Buffer& input, Buffer& workspace, Buffer& output) {
    const column_mean_job job(rows, cols, input, workspace, output);
    job.record_partials(device, partial);
    job.record_final(device, final);
}

template<class Device, class Pipeline, class Buffer>
void step_scale(Device& device, Pipeline& pipeline, float minimum, Buffer& logits,
                Buffer& old_log, Buffer& next_log, Buffer& scale) {
    if (!std::isfinite(minimum) || logits.size() != 12 || old_log.size() != 12 ||
        next_log.size() != 12 || scale.size() != 12)
        throw std::invalid_argument("invalid step scale buffers");
    Buffer* reads[]{&logits, &old_log};
    Buffer* writes[]{&next_log, &scale};
    device.dispatch(pipeline, {1}, reads, writes, {std::bit_cast<std::uint32_t>(minimum), 0, 0, 0});
}

template<class Device, class Pipeline, class Buffer>
void scale_direction(Device& device, Pipeline& pipeline, std::uint32_t rows,
                     Buffer& direction, Buffer& scale, Buffer& update) {
    if (!rows || rows > 65535u * 128 || direction.size() != matrix_bytes(rows, 3) ||
        update.size() != direction.size() || scale.size() != 12)
        throw std::invalid_argument("invalid direction buffers");
    Buffer* reads[]{&direction, &scale};
    Buffer* writes[]{&update};
    device.dispatch(pipeline, {(rows + 127) / 128}, reads, writes, {rows, 0, 0, 0});
}
}
