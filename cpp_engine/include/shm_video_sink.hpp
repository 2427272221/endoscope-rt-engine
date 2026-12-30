#pragma once

#include <opencv2/core/mat.hpp>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string_view>
#include <type_traits>

namespace rt {

inline constexpr char kShmVideoMagic[8] = {'E', 'N', 'S', 'C', '_', 'S', 'H', 'M'};
inline constexpr std::uint32_t kShmVideoVersion = 1;
inline constexpr std::uint32_t kShmVideoHeaderBytes = 128;
inline constexpr std::uint32_t kShmVideoBgr24 = 1;
inline constexpr std::uint32_t kShmVideoSlotCount = 2;
inline constexpr std::uint64_t kShmVideoBufferAlignment = 64;

// Windows x64 little-endian wire ABI, not std::atomic objects in shared memory.
// Sequence words are 8-byte aligned and accessed with Win32 interlocked operations.
struct alignas(8) ShmVideoSlot {
    std::uint64_t sequence;       // +0: odd while being overwritten; even when committed
    std::int64_t pts_us;          // +8: source presentation timestamp in microseconds
    std::uint64_t frame_id;       // +16: source frame identifier, independent of sequence
    std::uint64_t reserved;       // +24: zero
};

struct alignas(64) ShmVideoHeader {
    char magic[8];                       // 0: ENSC_SHM, no trailing NUL
    std::uint32_t version;               // 8: kShmVideoVersion
    std::uint32_t header_bytes;          // 12: 128
    std::uint32_t width;                 // 16: pixels
    std::uint32_t height;                // 20: pixels
    std::uint32_t stride;                // 24: tightly packed width * 3 bytes
    std::uint32_t pixel_format;          // 28: kShmVideoBgr24, top-down B,G,R bytes
    std::uint64_t frame_bytes;           // 32: stride * height
    std::uint64_t mapping_bytes;         // 40: header_bytes + 2 * slot_bytes
    std::uint64_t latest_sequence;       // 48: zero until first complete frame; then 2*n
    std::uint64_t slot_bytes;            // 56: frame_bytes rounded up to 64 bytes
    ShmVideoSlot slots[kShmVideoSlotCount]; // 64, 96
};

static_assert(std::is_standard_layout_v<ShmVideoSlot> && std::is_trivial_v<ShmVideoSlot>);
static_assert(std::is_standard_layout_v<ShmVideoHeader> && std::is_trivial_v<ShmVideoHeader>);
static_assert(sizeof(ShmVideoSlot) == 32 && alignof(ShmVideoSlot) == 8);
static_assert(sizeof(ShmVideoHeader) == kShmVideoHeaderBytes && alignof(ShmVideoHeader) == 64);
static_assert(offsetof(ShmVideoHeader, version) == 8 && offsetof(ShmVideoHeader, width) == 16 &&
    offsetof(ShmVideoHeader, stride) == 24 && offsetof(ShmVideoHeader, frame_bytes) == 32 &&
    offsetof(ShmVideoHeader, latest_sequence) == 48 && offsetof(ShmVideoHeader, slot_bytes) == 56 &&
    offsetof(ShmVideoHeader, slots) == 64);
static_assert(offsetof(ShmVideoSlot, pts_us) == 8 && offsetof(ShmVideoSlot, frame_id) == 16);

// Read protocol (including Python mmap consumers):
// 1. Acquire-load latest_sequence; zero means no frame/header ready yet. Validate
//    magic/version/format and sizes before using the immutable layout fields.
// 2. For even nonzero sequence s, slot index = ((s / 2) - 1) & 1. Acquire-load
//    slots[index].sequence; retry unless it equals s. Copy pts_us, frame_id and
//    frame_bytes pixels at header_bytes + index * slot_bytes.
// 3. Issue a full memory/compiler fence, then acquire-load the slot sequence again.
//    Accept only if it still equals s; otherwise discard the copy and retry.
// On Windows x64, InterlockedCompareExchange64(word, 0, 0) is an atomic full-fence
// load (requires a writable mapping), or use a native aligned acquire-load helper.
// Python struct.unpack_from alone is NOT the synchronization primitive. A Python
// reader can open mmap(-1, mapping_bytes, tagname=name, access=mmap.ACCESS_WRITE)
// after opening/confirming the existing mapping; mmap's tagname API alone creates
// absent mappings and must not be used as an existence check. Do not modify data.
//
// A NumPy/memoryview over a slot is zero-copy only for immediate speculative work:
// hold/read/recheck as above and discard ALL results on mismatch. Keep a private
// copied/rechecked snapshot if bytes or derived results must be retained. Two
// buffers do not pin slots; an indefinitely borrowed pointer is never stable.
// This is an OS shared-memory ABI; do not replace interlocked access with plain
// C++ loads or assume std::atomic's layout/interprocess portability.
class SharedMemoryVideoSink {
public:
    // One writer only. Throws for invalid geometry/name, an existing named mapping
    // (including one retained by a reader), OS errors, or non-Windows-x64 targets.
    SharedMemoryVideoSink(std::string_view name, int width, int height);
    ~SharedMemoryVideoSink();
    SharedMemoryVideoSink(const SharedMemoryVideoSink&) = delete;
    SharedMemoryVideoSink& operator=(const SharedMemoryVideoSink&) = delete;

    // Same producer thread as close(). Copies BGR pixels; accepts non-contiguous
    // CV_8UC3 matrices. Invalid frames throw without changing the published frame.
    // Returns false after close(); never wraps/reuses a sequence number.
    bool publish(const cv::Mat& bgr, std::int64_t pts_us, std::uint64_t frame_id);
    void close() noexcept;
    // May be sampled concurrently; counts successful publications, including after close.
    std::uint64_t frames_published() const noexcept;

private:
    void* mapping_ = nullptr;
    ShmVideoHeader* view_ = nullptr;
    std::atomic<std::uint64_t> frames_published_{0};
};

} // namespace rt
