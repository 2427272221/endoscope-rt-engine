#pragma once

#include "frame_arena.hpp"
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <immintrin.h>
#include <malloc.h>
#include <memory>
#include <new>
#include <stdexcept>
#include <vector>

namespace rt {

inline constexpr int kFrameWidth = 560;
inline constexpr int kFrameHeight = 480;
inline constexpr int kImageSize = 416;
inline constexpr std::size_t kRgbBytes =
    static_cast<std::size_t>(kFrameWidth) * kFrameHeight * 3;
inline constexpr std::size_t kGrayBytes =
    static_cast<std::size_t>(kFrameWidth) * kFrameHeight;
inline constexpr std::size_t kResizedRgbBytes =
    static_cast<std::size_t>(kImageSize) * kImageSize * 3;
inline constexpr std::size_t kTensorElements =
    static_cast<std::size_t>(3) * kImageSize * kImageSize;
inline constexpr std::size_t kOutputElements =
    static_cast<std::size_t>(5) * 3549;
inline constexpr std::size_t kArenaAlignment = 64;
inline constexpr std::size_t kDefaultArenaSlots = 16;

struct AlignedDeleter {
    void operator()(void* pointer) const noexcept {
        if (pointer != nullptr) {
            _aligned_free(pointer);
        }
    }
};

template <typename T>
std::unique_ptr<T, AlignedDeleter> make_aligned_buffer(std::size_t elements) {
    const std::size_t bytes = elements * sizeof(T);
    if (bytes == 0) {
        return {};
    }
    void* pointer = _aligned_malloc(bytes, kArenaAlignment);
    if (pointer == nullptr) {
        throw std::bad_alloc();
    }
    return std::unique_ptr<T, AlignedDeleter>(static_cast<T*>(pointer));
}

struct FrameSlot {
    int id = 0;
    std::atomic<unsigned> owners{0};
    FrameArenaAllocator storage;
    FrameArenaAllocator scratch;

    std::uint8_t* bgr = nullptr;
    std::uint8_t* gray = nullptr;
    std::uint8_t* resized = nullptr;
    float* tensor = nullptr;
    std::unique_ptr<float, AlignedDeleter> output_memory;
    std::uint8_t* half = nullptr;
    float* output = nullptr;

    std::size_t output_elements = 0;

    std::uint64_t frame_index = 0;
    int phi_masked_regions = 0;
    double phi_mask_ms = 0;
    std::uint64_t capture_ns = 0;
    std::uint64_t infer_start_ns = 0;
    std::uint64_t preprocess_done_ns = 0;
    std::uint64_t infer_done_ns = 0;
    std::uint64_t postprocess_start_ns = 0;
    std::uint64_t postprocess_done_ns = 0;
    double blur_score = 0.0;
    double glare_ratio = 0.0;
    double video_decode_ms = 0.0;
    std::int64_t pts_us = 0;
    std::int64_t source_pts_us = 0; // Unrebased observation time, independent of the audio master.
    double demux_ms = 0, media_decode_ms = 0, sws_ms = 0;
    bool hw_decode_active = false;
    bool gpu_preprocess_active = false;
    bool yuv_simd_active = false;
    double quality_ms = 0.0;
    std::size_t detections = 0;

    explicit FrameSlot(std::size_t output_capacity, bool pool = true)
        : storage(kRgbBytes + sizeof(float) * kTensorElements + 64),
          scratch(pool ? kGrayBytes * 5 / 4 + kResizedRgbBytes + 192 : 0),
          bgr(storage.take<std::uint8_t>(kRgbBytes)),
          tensor(storage.take<float>(kTensorElements)),
          output_memory(make_aligned_buffer<float>(output_capacity)),
          output(output_memory.get()), output_elements(output_capacity) {}

    void prepare() {
        gray = scratch.take<std::uint8_t>(kGrayBytes);
        half = scratch.take<std::uint8_t>(kGrayBytes / 4);
        resized = scratch.take<std::uint8_t>(kResizedRgbBytes);
    }

    FrameSlot(const FrameSlot&) = delete;
    FrameSlot& operator=(const FrameSlot&) = delete;
};

class AlignedArena {
public:
    explicit AlignedArena(std::size_t slot_count = kDefaultArenaSlots,
                          std::size_t output_capacity = kOutputElements, bool pool = true)
        : slot_count_(slot_count) {
        if (slot_count == 0) {
            throw std::invalid_argument("arena slot count must be positive");
        }
        slots_.reserve(slot_count_);
        for (std::size_t i = 0; i < slot_count_; ++i) {
            slots_.push_back(std::make_unique<FrameSlot>(output_capacity, pool));
            slots_.back()->id = static_cast<int>(i);
            slots_.back()->output_elements = output_capacity;
        }
    }

    AlignedArena(const AlignedArena&) = delete;
    AlignedArena& operator=(const AlignedArena&) = delete;

    FrameSlot* try_acquire() {
        for (auto& entry : slots_) {
            FrameSlot* slot = entry.get();
            unsigned expected = 0;
            if (slot->owners.compare_exchange_strong(
                    expected, 1,
                    std::memory_order_acq_rel, std::memory_order_acquire)) {
                try {
                    slot->scratch.reset();
                    slot->prepare();
                } catch (...) {
                    release(slot);
                    throw;
                }
                return slot;
            }
        }
        return nullptr;
    }

    FrameSlot* acquire() {
        for (;;) {
            FrameSlot* slot = try_acquire();
            if (slot != nullptr) {
                return slot;
            }
            _mm_pause();
        }
    }

    void release(FrameSlot* slot) noexcept {
        if (slot != nullptr) {
            slot->owners.fetch_sub(1, std::memory_order_acq_rel);
        }
    }

    std::uint64_t allocations() const noexcept {
        std::uint64_t count = 0;
        for (const auto& slot : slots_) count += slot->scratch.allocations() + slot->storage.allocations();
        return count;
    }

    std::size_t slot_count() const noexcept {
        return slot_count_;
    }

    FrameSlot* slot(std::size_t index) noexcept {
        return slots_.at(index).get();
    }

private:
    std::size_t slot_count_ = 0;
    std::vector<std::unique_ptr<FrameSlot>> slots_;
};

}  // namespace rt
