#include "shm_video_sink.hpp"

#include <bit>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <system_error>

#if defined(_WIN32) && defined(_WIN64) && (defined(_M_X64) || defined(__x86_64__))
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#define RT_SHM_WINDOWS_X64 1
#else
#define RT_SHM_WINDOWS_X64 0
#endif

namespace rt {

SharedMemoryVideoSink::SharedMemoryVideoSink(std::string_view name, int width, int height) {
#if RT_SHM_WINDOWS_X64
    if (name.empty() || name.size() >= MAX_PATH || name.find('\0') != std::string_view::npos)
        throw std::invalid_argument("shared-memory mapping name must be nonempty and shorter than MAX_PATH");
    if (width <= 0 || height <= 0 ||
        static_cast<std::uint64_t>(width) > std::numeric_limits<std::uint32_t>::max() / 3u)
        throw std::invalid_argument("shared-memory BGR dimensions are invalid");
    const auto stride = static_cast<std::uint32_t>(width) * 3u;
    const auto frame_bytes = static_cast<std::uint64_t>(stride) * static_cast<std::uint64_t>(height);
    constexpr auto max_size = std::numeric_limits<std::size_t>::max();
    constexpr auto alignment_mask = kShmVideoBufferAlignment - 1;
    if (frame_bytes > (max_size - kShmVideoHeaderBytes) / kShmVideoSlotCount - alignment_mask)
        throw std::overflow_error("shared-memory video mapping size overflows address space");
    const auto slot_bytes = (frame_bytes + alignment_mask) & ~alignment_mask;
    const auto mapping_bytes = kShmVideoHeaderBytes + kShmVideoSlotCount * slot_bytes;
    const std::string terminated_name(name);
    const auto mapping = CreateFileMappingA(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE,
        static_cast<DWORD>(mapping_bytes >> 32), static_cast<DWORD>(mapping_bytes), terminated_name.c_str());
    const auto error = GetLastError();
    if (!mapping)
        throw std::system_error(static_cast<int>(error), std::system_category(), "CreateFileMappingA video");
    if (error == ERROR_ALREADY_EXISTS) {
        CloseHandle(mapping);
        throw std::runtime_error("shared-memory video mapping already exists: " + terminated_name);
    }
    const auto view = MapViewOfFile(mapping, FILE_MAP_READ | FILE_MAP_WRITE, 0, 0,
        static_cast<SIZE_T>(mapping_bytes));
    if (!view) {
        const auto map_error = GetLastError();
        CloseHandle(mapping);
        throw std::system_error(static_cast<int>(map_error), std::system_category(), "MapViewOfFile video");
    }
    // A newly created pagefile mapping is zero-filled, including all sequence words,
    // reserved fields and pixel padding. Publish no sequence until pixels are ready.
    auto* header = static_cast<ShmVideoHeader*>(view);
    std::memcpy(header->magic, kShmVideoMagic, sizeof(kShmVideoMagic));
    header->version = kShmVideoVersion;
    header->header_bytes = kShmVideoHeaderBytes;
    header->width = static_cast<std::uint32_t>(width);
    header->height = static_cast<std::uint32_t>(height);
    header->stride = stride;
    header->pixel_format = kShmVideoBgr24;
    header->frame_bytes = frame_bytes;
    header->mapping_bytes = mapping_bytes;
    header->slot_bytes = slot_bytes;
    mapping_ = mapping;
    view_ = header;
#else
    (void)name;
    (void)width;
    (void)height;
    throw std::runtime_error("SharedMemoryVideoSink requires Windows x64 named file mappings");
#endif
}

SharedMemoryVideoSink::~SharedMemoryVideoSink() { close(); }

bool SharedMemoryVideoSink::publish(const cv::Mat& bgr, std::int64_t pts_us, std::uint64_t frame_id) {
    if (!view_) return false;
#if RT_SHM_WINDOWS_X64
    auto& header = *view_;
    if (bgr.empty() || bgr.dims != 2 || bgr.type() != CV_8UC3 ||
        bgr.cols != static_cast<int>(header.width) || bgr.rows != static_cast<int>(header.height))
        throw std::invalid_argument("shared-memory frame must match configured BGR24 dimensions");
    const auto count = frames_published_.load(std::memory_order_relaxed);
    if (count == std::numeric_limits<std::uint64_t>::max() / 2)
        throw std::overflow_error("shared-memory video sequence exhausted");
    const auto sequence = (count + 1) * 2;
    const auto index = static_cast<std::size_t>(count & 1);
    auto& slot = header.slots[index];
    // Full-fence interlocked stores keep both metadata and pixel stores strictly
    // between the odd marker and even commit, including when reusing an old slot.
    InterlockedExchange64(reinterpret_cast<volatile LONG64*>(&slot.sequence),
        std::bit_cast<LONG64>(sequence - 1));
    slot.pts_us = pts_us;
    slot.frame_id = frame_id;
    auto* destination = reinterpret_cast<std::uint8_t*>(view_) + header.header_bytes + index * header.slot_bytes;
    if (bgr.isContinuous()) {
        std::memcpy(destination, bgr.data, static_cast<std::size_t>(header.frame_bytes));
    } else {
        for (int row = 0; row < bgr.rows; ++row)
            std::memcpy(destination + static_cast<std::size_t>(row) * header.stride,
                bgr.ptr(row), header.stride);
    }
    InterlockedExchange64(reinterpret_cast<volatile LONG64*>(&slot.sequence), std::bit_cast<LONG64>(sequence));
    InterlockedExchange64(reinterpret_cast<volatile LONG64*>(&header.latest_sequence), std::bit_cast<LONG64>(sequence));
    frames_published_.store(count + 1, std::memory_order_relaxed);
    return true;
#else
    (void)bgr;
    (void)pts_us;
    (void)frame_id;
    return false; // Construction rejects this platform; no working publisher can exist.
#endif
}

void SharedMemoryVideoSink::close() noexcept {
#if RT_SHM_WINDOWS_X64
    if (view_) UnmapViewOfFile(view_);
    if (mapping_) CloseHandle(static_cast<HANDLE>(mapping_));
#endif
    view_ = nullptr;
    mapping_ = nullptr;
}

std::uint64_t SharedMemoryVideoSink::frames_published() const noexcept {
    return frames_published_.load(std::memory_order_relaxed);
}

} // namespace rt
