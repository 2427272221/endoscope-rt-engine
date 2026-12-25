#include "aligned_arena.hpp"
#include "lockfree_ring.hpp"
#include "preprocessor.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

int failures = 0;

void check(bool condition, const std::string& message) {
    if (!condition) {
        ++failures;
        std::cerr << "FAIL: " << message << '\n';
    }
}

template <typename Fn>
void expect_throws(const std::string& message, Fn&& fn) {
    try {
        fn();
    } catch (...) {
        return;
    }
    ++failures;
    std::cerr << "FAIL: expected exception: " << message << '\n';
}

double max_abs_diff(const std::vector<float>& left, const std::vector<float>& right) {
    if (left.size() != right.size()) {
        return std::numeric_limits<double>::infinity();
    }
    double maximum = 0.0;
    for (std::size_t i = 0; i < left.size(); ++i) {
        maximum = std::max(maximum,
                           static_cast<double>(std::fabs(left[i] - right[i])));
        if (left[i] == right[i]) {
            continue;
        }
        if (!std::isfinite(left[i]) || !std::isfinite(right[i])) {
            return std::numeric_limits<double>::infinity();
        }
    }
    return maximum;
}

std::vector<std::uint8_t> make_pattern(std::size_t count, std::uint32_t seed) {
    std::vector<std::uint8_t> data(count);
    for (std::size_t i = 0; i < count; ++i) {
        data[i] = static_cast<std::uint8_t>((i * 37u + seed * 13u) & 0xFFu);
    }
    return data;
}

void test_ring_basic_overwrite() {
    rt::LockFreeSpscRing<int, 4> ring;
    for (int value = 10; value <= 40; value += 10) {
        const auto overwritten = ring.publish(value);
        check(!overwritten.has_value(), "fresh ring slot must not overwrite");
    }
    const auto overwritten = ring.publish(50);
    check(overwritten.has_value() && overwritten.value() == 10,
          "full ring must overwrite the oldest ready slot");
    check(ring.overwritten_count() == 1, "overwrite counter must equal one");
    check(ring.published_count() == 5, "published counter must equal five");

    const auto acquired = ring.try_acquire_latest();
    check(acquired.value.has_value() && acquired.value.value() == 50,
          "consumer must acquire the newest frame");
    check(acquired.skipped_count == 3, "consumer must skip three stale frames");
    check(ring.skipped_count() == 3, "skipped counter must equal three");
    std::vector<int> skipped(acquired.skipped.begin(),
                             acquired.skipped.begin() +
                                 static_cast<std::ptrdiff_t>(acquired.skipped_count));
    std::sort(skipped.begin(), skipped.end());
    check((skipped == std::vector<int>{20, 30, 40}),
          "skipped slots must contain stale frames in age order");
    ring.release();

    const auto empty = ring.try_acquire_latest();
    check(!empty.value.has_value(), "released ring must have no ready frame");
}

void test_ring_wait_wakes_producer() {
    rt::LockFreeSpscRing<int, 4> ring;
    std::thread producer([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        ring.publish(77);
    });
    const auto acquired = ring.wait_acquire_latest();
    check(acquired.value.has_value() && acquired.value.value() == 77,
          "parked consumer must wake on publish");
    ring.release();
    producer.join();
}

void test_ring_concurrent_accounting() {
    constexpr int kItems = 120000;
    rt::LockFreeSpscRing<int, 4> ring;
    std::atomic<int> producer_error{0};
    std::thread producer([&] {
        try {
            for (int value = 1; value <= kItems; ++value) {
                (void)ring.publish(value);
            }
        } catch (...) {
            producer_error.store(1, std::memory_order_release);
        }
        ring.close();
    });

    std::uint64_t consumed = 0;
    std::uint64_t skipped = 0;
    std::uint64_t last = 0;
    bool ordered = true;
    try {
        for (;;) {
            const auto acquired = ring.wait_acquire_latest();
            if (!acquired.value.has_value()) {
                if (ring.closed()) {
                    break;
                }
                continue;
            }
            std::vector<int> stale(acquired.skipped.begin(),
                                   acquired.skipped.begin() +
                                       static_cast<std::ptrdiff_t>(acquired.skipped_count));
            std::sort(stale.begin(), stale.end());
            for (const int value : stale) {
                if (value <= static_cast<int>(last) || value > kItems) {
                    ordered = false;
                }
                last = static_cast<std::uint64_t>(value);
                ++skipped;
            }
            const int value = acquired.value.value();
            if (value <= static_cast<int>(last) || value > kItems) {
                ordered = false;
            }
            last = static_cast<std::uint64_t>(value);
            ++consumed;
            ring.release();
            if (value == kItems) {
                break;
            }
        }
    } catch (...) {
        check(false, "consumer raised an unexpected exception");
    }
    producer.join();

    check(producer_error.load(std::memory_order_acquire) == 0,
          "producer raised an unexpected exception");
    check(ordered, "consumed frame sequence must be strictly increasing");
    check(consumed > 0 && consumed <= static_cast<std::uint64_t>(kItems),
          "consumer count must be within published range");
    check(last == static_cast<std::uint64_t>(kItems),
          "consumer must finish on the newest frame");
    check(ring.published_count() == static_cast<std::uint64_t>(kItems),
          "concurrent published count must equal produced items");
    check(consumed + skipped + ring.overwritten_count() ==
              static_cast<std::uint64_t>(kItems),
          "consumed plus skipped plus overwritten must equal produced items");
    check(ring.skipped_count() == skipped,
          "consumer skipped counter must match observed skipped frames");
}

void test_aligned_arena() {
    rt::AlignedArena arena(3, rt::kOutputElements);
    check(arena.slot_count() == 3, "arena slot count must be preserved");
    std::vector<rt::FrameSlot*> slots;
    for (int i = 0; i < 3; ++i) {
        rt::FrameSlot* slot = arena.try_acquire();
        check(slot != nullptr, "arena must provide configured slot count");
        if (slot == nullptr) {
            return;
        }
        slots.push_back(slot);
        check((reinterpret_cast<std::uintptr_t>(slot->bgr) % 64) == 0,
              "BGR buffer must be 64-byte aligned");
        check((reinterpret_cast<std::uintptr_t>(slot->gray) % 64) == 0,
              "gray buffer must be 64-byte aligned");
        check((reinterpret_cast<std::uintptr_t>(slot->tensor) % 64) == 0,
              "tensor buffer must be 64-byte aligned");
    }
    check(arena.try_acquire() == nullptr, "arena must report exhaustion");
    for (rt::FrameSlot* slot : slots) {
        arena.release(slot);
    }
    check(arena.try_acquire() != nullptr, "released arena slot must be reusable");
}

void test_fused_preprocess_alignment() {
    for (const int image_size : {416, 13}) {
        const std::size_t pixels =
            static_cast<std::size_t>(image_size) * image_size;
        const auto resized = make_pattern(pixels * 3, 7u);
        std::vector<float> avx_output(pixels * 3, 0.0f);
        std::vector<float> ref_output(pixels * 3, 0.0f);
        rt::fused_preprocess_avx2(resized.data(), image_size, avx_output.data());
        rt::fused_preprocess_reference(resized.data(), image_size, ref_output.data());
        const double diff = max_abs_diff(avx_output, ref_output);
        check(diff < 1e-5,
              "AVX2 fused preprocess must match scalar reference for size " +
                  std::to_string(image_size));
        if (diff >= 1e-5) {
            std::cerr << "max_abs_diff=" << diff << '\n';
        }
    }

    const auto bgr = make_pattern(rt::kRgbBytes, 19u);
    std::vector<std::uint8_t> avx_scratch(rt::kResizedRgbBytes, 0);
    std::vector<std::uint8_t> ref_scratch(rt::kResizedRgbBytes, 0);
    std::vector<float> avx_output(rt::kTensorElements, 0.0f);
    std::vector<float> ref_output(rt::kTensorElements, 0.0f);
    rt::fused_preprocess_avx2(bgr.data(), rt::kFrameWidth, rt::kFrameHeight,
                               rt::kImageSize, avx_scratch.data(), avx_output.data());
    rt::fused_preprocess_reference(bgr.data(), rt::kFrameWidth, rt::kFrameHeight,
                                   rt::kImageSize, ref_scratch.data(),
                                   ref_output.data());
    check(max_abs_diff(avx_output, ref_output) < 1e-5,
          "AVX2 resized preprocess must match scalar reference");
}

void test_frame_quality() {
    const auto bgr = make_pattern(rt::kRgbBytes, 3u);
    std::vector<std::uint8_t> gray(rt::kGrayBytes, 0);
    const rt::FrameQuality quality =
        rt::eval_frame_quality(bgr.data(), rt::kFrameWidth, rt::kFrameHeight, gray.data());
    check(std::isfinite(quality.blur_score) && quality.blur_score >= 0.0,
          "blur score must be finite and non-negative");
    check(quality.glare_ratio >= 0.0 && quality.glare_ratio <= 1.0,
          "glare ratio must be in [0, 1]");

    std::vector<std::uint8_t> reference_gray(rt::kGrayBytes, 0);
    std::uint64_t glare_pixels = 0;
    for (std::size_t i = 0; i < rt::kGrayBytes; ++i) {
        const int b = bgr[i * 3];
        const int g = bgr[i * 3 + 1];
        const int r = bgr[i * 3 + 2];
        reference_gray[i] =
            static_cast<std::uint8_t>((77 * r + 150 * g + 29 * b + 128) >> 8);
        const int high = std::max({r, g, b});
        const int low = std::min({r, g, b});
        if (high >= 240 && (high - low) * 4 <= high) {
            ++glare_pixels;
        }
    }
    check(gray == reference_gray, "AVX2 gray buffer must match scalar reference");

    std::int64_t laplacian_sum = 0;
    std::uint64_t laplacian_sum_sq = 0;
    std::uint64_t laplacian_count = 0;
    for (int y = 1; y < rt::kFrameHeight - 1; ++y) {
        for (int x = 1; x < rt::kFrameWidth - 1; ++x) {
            const int value =
                4 * static_cast<int>(reference_gray[static_cast<std::size_t>(y) * rt::kFrameWidth + x]) -
                static_cast<int>(reference_gray[static_cast<std::size_t>(y) * rt::kFrameWidth + x - 1]) -
                static_cast<int>(reference_gray[static_cast<std::size_t>(y) * rt::kFrameWidth + x + 1]) -
                static_cast<int>(reference_gray[static_cast<std::size_t>(y - 1) * rt::kFrameWidth + x]) -
                static_cast<int>(reference_gray[static_cast<std::size_t>(y + 1) * rt::kFrameWidth + x]);
            laplacian_sum += value;
            laplacian_sum_sq += static_cast<std::uint64_t>(value * value);
            ++laplacian_count;
        }
    }
    const double mean = static_cast<double>(laplacian_sum) /
                        static_cast<double>(laplacian_count);
    const double reference_variance =
        static_cast<double>(laplacian_sum_sq) / static_cast<double>(laplacian_count) -
        mean * mean;
    check(std::fabs(quality.blur_score - reference_variance) < 1e-6,
          "AVX2 blur score must match scalar reference");
    check(std::fabs(quality.glare_ratio -
                    static_cast<double>(glare_pixels) /
                        static_cast<double>(rt::kGrayBytes)) < 1e-12,
          "AVX2 glare ratio must match scalar reference");
}

void test_bad_inputs() {
    std::vector<float> tensor(rt::kTensorElements, 0.0f);
    expect_throws("null resized input",
                  [&] { rt::fused_preprocess_avx2(nullptr, rt::kImageSize, tensor.data()); });
    expect_throws("null tensor",
                  [&] { rt::fused_preprocess_avx2(nullptr, rt::kImageSize, nullptr); });
}

}  // namespace

int main() {
    const std::vector<std::pair<std::string, void (*)()>> tests = {
        {"ring_basic_overwrite", test_ring_basic_overwrite},
        {"ring_wait_wakes_producer", test_ring_wait_wakes_producer},
        {"ring_concurrent_accounting", test_ring_concurrent_accounting},
        {"aligned_arena", test_aligned_arena},
        {"fused_preprocess_alignment", test_fused_preprocess_alignment},
        {"frame_quality", test_frame_quality},
        {"bad_inputs", test_bad_inputs},
    };

    for (const auto& entry : tests) {
        try {
            entry.second();
            std::cout << "[PASS] " << entry.first << '\n';
        } catch (const std::exception& error) {
            ++failures;
            std::cerr << "[FAIL] " << entry.first << ": " << error.what() << '\n';
        } catch (...) {
            ++failures;
            std::cerr << "[FAIL] " << entry.first << ": unknown exception\n";
        }
    }

    if (failures != 0) {
        std::cerr << "test_cpp_core: " << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "test_cpp_core: all " << tests.size() << " tests passed\n";
    return 0;
}
