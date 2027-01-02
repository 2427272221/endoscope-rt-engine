#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace rt {

struct IgtlStats {
    std::uint32_t clients = 0, port = 0;
    std::uint64_t packets = 0, bytes = 0, frames = 0, serialization_ns = 0;
};

struct IgtlPoint {
    std::uint32_t id;
    bool ghost;
    std::array<float, 3> position;
    float radius;
    bool tool = false;
    bool frozen = false;
    double distance_mm = -1;
};

struct LumenStats;
struct BoundaryStats;
struct OdometryStats;

struct IgtlFrame {
    std::uint32_t id;
    std::uint64_t timestamp;  // Unix seconds and fractional seconds (32.32).
    int width, height;
    std::size_t stride;
    const std::uint8_t* bgr;
    float spacing;
    std::array<float, 12> transform;  // RAS columns, implicit last row [0 0 0 1].
    std::span<const IgtlPoint> points;
    const LumenStats* lumen = nullptr; // Borrowed through synchronous encoding.
    const BoundaryStats* boundary = nullptr;
    const OdometryStats* odometry = nullptr;
};

class OpenIgtlServer {
public:
    using Bundle = std::array<std::vector<std::uint8_t>, 3>;
    static std::uint64_t crc64(std::span<const std::uint8_t> data) noexcept;
    static Bundle encode(const IgtlFrame& frame);
    static std::uint64_t timestamp() noexcept;

    OpenIgtlServer();
    ~OpenIgtlServer();
    OpenIgtlServer(const OpenIgtlServer&) = delete;
    OpenIgtlServer& operator=(const OpenIgtlServer&) = delete;

    // Single producer. 0 disables, -1 requests an ephemeral loopback port.
    // Publish borrows the pixels and points only until the call returns.
    void start(int port = 18944);
    void publish(const IgtlFrame& frame);
    void close() noexcept;
    IgtlStats stats() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace rt
