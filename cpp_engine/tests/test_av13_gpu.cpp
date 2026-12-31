#include "d3d11_preprocessor.hpp"
#include "ffmpeg_media_io.hpp"
#include "preprocessor.hpp"
#include "simd_color.hpp"

#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

using Bytes = std::vector<std::uint8_t>;
constexpr rt::RgbNormalization normalization{{.485f, .456f, .406f}, {.229f, .224f, .225f}};

rt::Yuv420View make_frame(int width, int height, int pattern, bool nv12 = false) {
    const int cw = (width + 1) / 2, ch = (height + 1) / 2;
    const int ys = (width + 4) | 1;
    const int us = ((nv12 ? cw * 2 : cw) + 2) | 1;
    const int vs = nv12 ? us : us + 4;
    auto bytes = std::make_shared<Bytes>(ys * height + us * ch + (nv12 ? 0 : vs * ch) + 3);
    auto state = static_cast<std::uint32_t>(pattern) + 1;
    for (auto& sample : *bytes) {
        state = 1664525u * state + 1013904223u;
        sample = static_cast<std::uint8_t>(state >> 24);
    }
    const auto* y = bytes->data() + 1;
    const auto* u = y + ys * height + 1;
    const auto* v = nv12 ? u + 1 : u + us * ch + 1;
    const bool flip_y = (pattern & 1) != 0;
    const bool flip_u = (pattern & 2) != 0;
    const bool flip_v = nv12 ? flip_u : (pattern & 4) != 0;
    return {flip_y ? y + (height - 1) * ys : y, flip_u ? u + (ch - 1) * us : u,
            flip_v ? v + (ch - 1) * vs : v, width, height,
            flip_y ? -ys : ys, flip_u ? -us : us, flip_v ? -vs : vs, bytes, nv12};
}

void compare(const float* actual, const std::vector<float>& expected) {
    for (std::size_t i = 0; i < expected.size(); ++i)
        require(std::abs(actual[i] - expected[i]) < 1e-3f,
                "YUV420 tensor differs from CPU reference, is nonfinite or out of order");
}

void check_sync(rt::D3d11Preprocessor& gpu, rt::D3d11Preprocessor& cpu) {
    constexpr std::array<std::array<int, 3>, 9> shapes{{
        {1, 1, 1}, {1, 7, 9}, {9, 1, 7}, {2, 2, 1}, {16, 16, 8},
        {7, 5, 17}, {17, 11, 13}, {561, 481, 417}, {560, 480, 416}
    }};
    int pattern = 0;
    for (const auto& [w, h, size] : shapes) {
        const auto frame = make_frame(w, h, ++pattern);
        const auto elements = static_cast<std::size_t>(size) * size * 3;
        Bytes bgr(static_cast<std::size_t>(w) * h * 3), scratch(elements);
        rt::convert_yuv420p_to_bgr24(frame.y, frame.u, frame.v, frame.y_stride, frame.u_stride,
                                    frame.v_stride, bgr.data(), w * 3, w, h, false);
        std::vector<float> expected(elements), actual(elements);
        rt::fused_preprocess_reference(bgr.data(), w, h, size, scratch.data(), expected.data());
        for (std::size_t i = 0; i < elements; ++i) {
            const auto channel = i / (elements / 3);
            expected[i] = (expected[i] - normalization.mean[channel]) / normalization.stddev[channel];
        }
        for (auto* processor : {&gpu, &cpu}) {
            processor->process_yuv(frame, size, actual.data());
            compare(actual.data(), expected);
        }
    }
}

void check_fifo(rt::D3d11Preprocessor& target, rt::D3d11Preprocessor& cpu) {
    std::array<std::vector<float>, 2> reference;
    std::array<std::weak_ptr<const void>, 2> owners;
    auto receive = [&](std::size_t slot) {
        constexpr float guard = -9999.f;
        std::vector<float> output(reference[slot].size() + 2, guard);
        target.receive(output.data() + 1);
        compare(output.data() + 1, reference[slot]);
        require(output.front() == guard && output.back() == guard, "YUV readback overwrote tensor bounds");
        require(owners[slot].expired(), "YUV receive retained a completed frame");
    };
    constexpr int frames = 65;
    for (int i = 0; i < frames; ++i) {
        const int size = 17 + (i % 5) * 7;
        const auto slot = static_cast<std::size_t>(i % 2);
        auto frame = make_frame(37, 29, i, i % 3 == 2);
        reference[slot].resize(static_cast<std::size_t>(size) * size * 3);
        cpu.process_yuv(frame, size, reference[slot].data());
        owners[slot] = frame.owner;
        target.submit_yuv(frame, size);
        if (i == 1) {
            bool rejected = false;
            try { target.submit_yuv(frame, size); }
            catch (const std::logic_error&) { rejected = true; }
            require(rejected, "third YUV submission silently overwrote a pending tensor");
        }
        frame = {};
        if (i == 10) {
            // A BGR-only frame must not disturb either queued readback.
            const std::uint8_t bgr[]{12, 34, 56};
            float rgb[3];
            target.process(bgr, 1, 1, 1, rgb);
            require(std::abs(rgb[0] - (56.f / 255.f - .485f) / .229f) < 1e-3f,
                    "interleaved BGR frame returned stale YUV data");
        }
        if (i) receive(1 - slot);
    }
    receive((frames - 1) % 2);
    bool empty = false;
    float result[3];
    try { target.receive(result); }
    catch (const std::logic_error&) { empty = true; }
    require(empty, "drained queue returned an old tensor");
}

void check_decoder_lifetime() {
    struct TempVideo {
        std::filesystem::path path = std::filesystem::temp_directory_path() /
            ("rt_av13_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".y4m");
        ~TempVideo() { std::error_code ignored; std::filesystem::remove(path, ignored); }
    } video;
    {
        std::ofstream file(video.path, std::ios::binary);
        file << "YUV4MPEG2 W16 H8 F25:1 Ip A1:1 C420jpeg\n";
        for (int i = 0; i < 12; ++i)
            file << "FRAME\n" << std::string(128, static_cast<char>(16 + i)) << std::string(64, '\x80');
        file.close();
        require(file.good(), "unable to create YUV decoder fixture");
    }
    rt::Yuv420View first;
    {
        rt::FFmpegVideoReader reader;
        rt::MediaFrame frame;
        reader.set_retain_yuv(true);
        reader.open(video.path.string(), false);
        require(reader.read(frame) && frame.yuv && !frame.bgr.empty(), "decoder did not retain both views");
        first = frame.yuv;
        for (int i = 1; i < 12; ++i) {
            require((reader.try_read(frame) || reader.read(frame)) && frame.yuv && frame.yuv.y[0] == 16 + i,
                    "decoder lookahead lost or reordered a frame");
        }
        reader.close();
        require(!reader.try_read(frame), "closed decoder returned a lookahead frame");
    }
    require(first.owner && first.y[0] == 16 && first.u[0] == 128 && first.v[0] == 128,
            "a retained decoder view changed on frame reuse or reader destruction");
}
} // namespace

void test_av13_gpu() {
    check_decoder_lifetime();
    rt::D3d11Preprocessor gpu("d3d11", normalization), cpu("cpu", normalization);
    const bool hardware = gpu.active();
    check_sync(gpu, cpu);
    check_fifo(gpu, cpu);
    check_fifo(cpu, gpu);
    require(gpu.active() == hardware, "hardware YUV processing silently fell back to CPU");
    auto invalid = make_frame(7, 9, 0);
    invalid.u_stride = 3;
    bool rejected = false;
    try { gpu.submit_yuv(invalid, 13); }
    catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "short chroma stride accepted for odd width");
    std::weak_ptr<const void> retained;
    {
        rt::D3d11Preprocessor processor;
        auto frame = make_frame(19, 11, 1);
        retained = frame.owner;
        processor.submit_yuv(frame, 11);
        processor.submit_yuv(frame, 23);
    }
    require(retained.expired(), "destroying a preprocessor with pending transfers leaked input planes");
}
