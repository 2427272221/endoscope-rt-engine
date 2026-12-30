#include "shm_video_sink.hpp"

#include <array>
#include <bit>
#include <chrono>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(_WIN32) && defined(_WIN64) && (defined(_M_X64) || defined(__x86_64__))
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#define RT_SHM_TEST_WINDOWS_X64 1
#else
#define RT_SHM_TEST_WINDOWS_X64 0
#endif

namespace {
void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template<class Exception, class F>
void require_throws(F&& operation, const char* message) {
    try { operation(); }
    catch (const Exception&) { return; }
    throw std::runtime_error(message);
}

#if RT_SHM_TEST_WINDOWS_X64
struct Handle {
    HANDLE value;
    explicit Handle(HANDLE handle) : value(handle) {}
    ~Handle() { if (value) CloseHandle(value); }
    Handle(const Handle&) = delete;
    Handle& operator=(const Handle&) = delete;
};

std::string mapping_name() {
    alignas(8) static LONG64 serial = 0;
    return "Local\\ENSC_AV9_TEST_" + std::to_string(GetCurrentProcessId()) + "_" +
        std::to_string(GetTickCount64()) + "_" + std::to_string(InterlockedIncrement64(&serial));
}

struct MappedReader {
    Handle mapping;
    rt::ShmVideoHeader* header;
    explicit MappedReader(const std::string& name)
        : mapping(OpenFileMappingA(FILE_MAP_READ | FILE_MAP_WRITE, FALSE, name.c_str())), header(nullptr) {
        require(mapping.value != nullptr, "independent reader must open existing named mapping");
        header = static_cast<rt::ShmVideoHeader*>(MapViewOfFile(mapping.value,
            FILE_MAP_READ | FILE_MAP_WRITE, 0, 0, 0));
        require(header != nullptr, "independent reader must map a separate view");
    }
    ~MappedReader() { if (header) UnmapViewOfFile(header); }
    MappedReader(const MappedReader&) = delete;
    MappedReader& operator=(const MappedReader&) = delete;
};

std::uint64_t acquire_word(std::uint64_t& word) {
    return std::bit_cast<std::uint64_t>(InterlockedCompareExchange64(
        reinterpret_cast<volatile LONG64*>(&word), 0, 0));
}

bool snapshot(rt::ShmVideoHeader& header, std::vector<std::uint8_t>& pixels,
              std::int64_t& pts_us, std::uint64_t& frame_id, std::uint64_t& sequence) {
    const auto before = acquire_word(header.latest_sequence);
    if (!before || (before & 1)) return false;
    require(std::memcmp(header.magic, rt::kShmVideoMagic, 8) == 0 && header.version == 1 &&
        header.header_bytes == 128 && header.pixel_format == rt::kShmVideoBgr24 &&
        header.width > 0 && header.height > 0 && header.stride == header.width * 3ull &&
        header.frame_bytes == static_cast<std::uint64_t>(header.stride) * header.height &&
        header.slot_bytes == ((header.frame_bytes + 63) & ~std::uint64_t{63}) &&
        header.mapping_bytes == 128 + 2 * header.slot_bytes && header.frame_bytes <= 16 * 1024 * 1024,
        "reader must observe valid, bounded wire geometry after publication");
    const auto index = static_cast<std::size_t>(((before / 2) - 1) & 1);
    auto& slot = header.slots[index];
    if (acquire_word(slot.sequence) != before) return false;
    pixels.resize(static_cast<std::size_t>(header.frame_bytes));
    pts_us = slot.pts_us;
    frame_id = slot.frame_id;
    std::memcpy(pixels.data(), reinterpret_cast<const std::uint8_t*>(&header) +
        header.header_bytes + index * header.slot_bytes, pixels.size());
    MemoryBarrier();
    if (acquire_word(slot.sequence) != before) return false;
    sequence = before;
    return true;
}

std::uint8_t pattern(std::uint64_t frame_id, std::size_t offset) {
    return static_cast<std::uint8_t>(frame_id * 13 + offset * 7);
}

void fill_frame(cv::Mat& image, std::uint64_t frame_id) {
    for (int row = 0; row < image.rows; ++row) {
        auto* pixels = image.ptr<std::uint8_t>(row);
        for (int column = 0; column < image.cols * 3; ++column)
            pixels[column] = pattern(frame_id, static_cast<std::size_t>(row) * image.cols * 3 + column);
    }
}

void check_pattern(const std::vector<std::uint8_t>& pixels, std::uint64_t frame_id) {
    for (std::size_t offset = 0; offset < pixels.size(); ++offset)
        require(pixels[offset] == pattern(frame_id, offset), "accepted frame must not contain torn/strided pixels");
}

void test_independent_views_and_lifecycle() {
    const auto name = mapping_name();
    rt::SharedMemoryVideoSink sink(name, 7, 5);
    require(sink.frames_published() == 0, "new publisher must not count uninitialized pixels");
    {
        MappedReader reader(name);
        MappedReader second_reader(name);
        require(reader.header != second_reader.header, "readers must use independent mapped virtual addresses");
        std::vector<std::uint8_t> pixels;
        std::int64_t pts = 0;
        std::uint64_t id = 0, sequence = 0;
        require(!snapshot(*reader.header, pixels, pts, id, sequence), "empty mapping must not expose a frame");
        require_throws<std::runtime_error>([&] { rt::SharedMemoryVideoSink duplicate(name, 7, 5); },
            "existing mapping must reject a second publisher");
        cv::Mat storage(7, 11, CV_8UC3, cv::Scalar(233, 233, 233));
        cv::Mat frame = storage(cv::Rect(2, 1, 7, 5));
        require(!frame.isContinuous(), "test ROI must exercise row-strided publication");
        const auto first_id = std::numeric_limits<std::uint64_t>::max();
        fill_frame(frame, first_id);
        require(sink.publish(frame, std::numeric_limits<std::int64_t>::min(), first_id), "valid ROI must publish");
        require(snapshot(*reader.header, pixels, pts, id, sequence) && sequence == 2 &&
            id == first_id && pts == std::numeric_limits<std::int64_t>::min(),
            "first snapshot must preserve full-width source id and signed microsecond PTS");
        check_pattern(pixels, first_id);
        const auto retained_copy = pixels;
        const auto old_slot_sequence = acquire_word(reader.header->slots[0].sequence);
        for (std::uint64_t next = 2; next <= 3; ++next) {
            fill_frame(frame, next);
            require(sink.publish(frame, static_cast<std::int64_t>(next * 1001), next), "successive frame must publish");
            require(snapshot(*second_reader.header, pixels, pts, id, sequence) &&
                id == next && sequence == 2 * next && pts == static_cast<std::int64_t>(next * 1001),
                "independent readers must observe alternating slots and matching metadata");
            check_pattern(pixels, next);
        }
        require(acquire_word(reader.header->slots[0].sequence) != old_slot_sequence,
            "third publication must invalidate first slot's borrowed snapshot token");
        check_pattern(retained_copy, first_id);
        require(sink.frames_published() == 3, "counter must count only completed publications");
        for (const auto& invalid : {cv::Mat{}, cv::Mat(5, 7, CV_8UC1), cv::Mat(5, 7, CV_16UC3),
                 cv::Mat(4, 7, CV_8UC3)})
            require_throws<std::invalid_argument>([&] { sink.publish(invalid, 0, 0); },
                "wrong size, depth, channels and empty input must reject publication");
        const int dimensions[] = {1, 5, 7};
        const cv::Mat volume(3, dimensions, CV_8UC3);
        require_throws<std::invalid_argument>([&] { sink.publish(volume, 0, 0); },
            "non-image multidimensional input must reject publication");
        require(sink.frames_published() == 3 && snapshot(*reader.header, pixels, pts, id, sequence) && id == 3,
            "invalid input must preserve last committed frame and counter");
        sink.close();
        sink.close();
        require(!sink.publish(cv::Mat{}, 0, 0) && sink.frames_published() == 3,
            "closed publisher must safely skip input and preserve its counter");
        require(snapshot(*reader.header, pixels, pts, id, sequence) && id == 3,
            "reader handles must retain final mapping contents after publisher closes");
        require_throws<std::runtime_error>([&] { rt::SharedMemoryVideoSink duplicate(name, 7, 5); },
            "a reader-retained mapping must not be repurposed by another writer");
    }
    rt::SharedMemoryVideoSink replacement(name, 7, 5);
    require(replacement.frames_published() == 0, "name must become reusable after every mapping handle closes");
}

void test_invalid_configuration() {
    for (const auto name : {std::string{}, std::string("bad\0name", 8), std::string(MAX_PATH, 'x')})
        require_throws<std::invalid_argument>([&] { rt::SharedMemoryVideoSink sink(name, 7, 5); },
            "invalid names must be rejected before opening a mapping");
    for (const auto dimensions : {std::array{0, 5}, std::array{7, 0}, std::array{-1, 5},
             std::array{7, -1}, std::array{std::numeric_limits<int>::max(), 5}})
        require_throws<std::invalid_argument>([&] {
            rt::SharedMemoryVideoSink sink(mapping_name(), dimensions[0], dimensions[1]);
        }, "invalid dimensions and overflowing BGR stride must be rejected");
}

struct ChildProcess {
    Handle process;
    explicit ChildProcess(HANDLE handle) : process(handle) {}
    ~ChildProcess() {
        if (WaitForSingleObject(process.value, 0) == WAIT_TIMEOUT) {
            TerminateProcess(process.value, 1);
            WaitForSingleObject(process.value, 1000);
        }
    }
};

void test_child_process_integrity() {
    const auto name = mapping_name();
    rt::SharedMemoryVideoSink sink(name, 257, 65);
    cv::Mat frame(65, 257, CV_8UC3);
    fill_frame(frame, 1);
    sink.publish(frame, -17, 1);
    const auto ready_name = name + "_reader_ready";
    const Handle ready(CreateEventA(nullptr, TRUE, FALSE, ready_name.c_str()));
    require(ready.value != nullptr, "reader synchronization event must be created");
    std::array<char, 32768> executable{};
    const auto path_size = GetModuleFileNameA(nullptr, executable.data(), static_cast<DWORD>(executable.size()));
    require(path_size > 0 && path_size < executable.size(), "test executable path must be available without truncation");
    std::string command = "\"" + std::string(executable.data(), path_size) + "\" --av9-shm-reader \"" + name + "\"";
    STARTUPINFOA startup{};
    startup.cb = sizeof(startup);
    PROCESS_INFORMATION info{};
    require(CreateProcessA(nullptr, command.data(), nullptr, nullptr, FALSE, CREATE_NO_WINDOW,
        nullptr, nullptr, &startup, &info) != 0, "shared-memory reader child must start");
    const ChildProcess child(info.hProcess);
    const Handle thread(info.hThread);
    const HANDLE startup_handles[] = {ready.value, child.process.value};
    require(WaitForMultipleObjects(2, startup_handles, FALSE, 3000) == WAIT_OBJECT_0,
        "child must attach independently before writer races it");
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    std::uint64_t id = 2;
    while (WaitForSingleObject(child.process.value, 0) == WAIT_TIMEOUT &&
           std::chrono::steady_clock::now() < deadline) {
        fill_frame(frame, id);
        sink.publish(frame, -static_cast<std::int64_t>(id) * 17, id);
        ++id;
        SwitchToThread();
    }
    require(WaitForSingleObject(child.process.value, 0) == WAIT_OBJECT_0,
        "child snapshot validation must finish within bounded time");
    DWORD exit_code = 1;
    require(GetExitCodeProcess(child.process.value, &exit_code) && exit_code == 0,
        "separate-process reader must verify repeated untorn frames under overwrite");
}
#endif
} // namespace

// Register in main before normal test filtering:
// if (argc == 3 && std::string_view(argv[1]) == "--av9-shm-reader")
//     return run_av9_shm_reader(argv[2]);
int run_av9_shm_reader(const char* name) {
#if RT_SHM_TEST_WINDOWS_X64
    try {
        MappedReader reader(name);
        const Handle ready(OpenEventA(EVENT_MODIFY_STATE, FALSE, (std::string(name) + "_reader_ready").c_str()));
        require(ready.value && SetEvent(ready.value), "child must signal successful independent attach");
        std::vector<std::uint8_t> pixels;
        std::int64_t pts = 0;
        std::uint64_t id = 0, sequence = 0, last_sequence = 0;
        unsigned accepted = 0;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
        while (accepted < 64 && std::chrono::steady_clock::now() < deadline) {
            if (!snapshot(*reader.header, pixels, pts, id, sequence) || sequence == last_sequence) {
                SwitchToThread();
                continue;
            }
            require(sequence > last_sequence && id == sequence / 2 && pts == -static_cast<std::int64_t>(id) * 17,
                "child must preserve monotonic sequence and metadata coherence");
            check_pattern(pixels, id);
            last_sequence = sequence;
            ++accepted;
        }
        require(accepted == 64, "child must accept distinct frames, not repeatedly read one static snapshot");
        return 0;
    } catch (...) { return 3; }
#else
    (void)name;
    return 2;
#endif
}

void test_av9_shm() {
#if RT_SHM_TEST_WINDOWS_X64
    test_invalid_configuration();
    test_independent_views_and_lifecycle();
    test_child_process_integrity();
#else
    require_throws<std::runtime_error>([] { rt::SharedMemoryVideoSink sink("unsupported", 7, 5); },
        "unsupported platforms must fail explicitly, not simulate named shared memory");
#endif
}
