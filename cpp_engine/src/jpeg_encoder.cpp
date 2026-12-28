#include "jpeg_encoder.hpp"

#include <opencv2/imgcodecs.hpp>

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <objidl.h>
#include <ole2.h>
#include <windows.h>
#include <wincodec.h>
#endif

namespace rt {
namespace {

int normalized_quality(int quality, int fallback) noexcept {
    const int selected = quality < 0 ? fallback : quality;
    return std::clamp(selected, 1, 100);
}

bool encode_opencv(const cv::Mat& bgr, std::vector<std::uint8_t>& output,
                   int quality) {
    return cv::imencode(".jpg", bgr, output,
                        {cv::IMWRITE_JPEG_QUALITY, normalized_quality(quality, 75)});
}

#ifdef _WIN32

template <typename T>
void release_com(T*& value) noexcept {
    if (value != nullptr) {
        value->Release();
        value = nullptr;
    }
}

class VectorStream final : public IStream {
public:
    explicit VectorStream(std::vector<std::uint8_t>& bytes) noexcept : bytes_(bytes) {}

    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID iid, void** object) override {
        if (object == nullptr) return E_POINTER;
        *object = nullptr;
        if (iid == IID_IUnknown || iid == IID_IStream || iid == IID_ISequentialStream) {
            *object = static_cast<IStream*>(this);
            AddRef();
            return S_OK;
        }
        return E_NOINTERFACE;
    }

    ULONG STDMETHODCALLTYPE AddRef() override { return ++references_; }

    ULONG STDMETHODCALLTYPE Release() override {
        const ULONG references = --references_;
        if (references == 0) delete this;
        return references;
    }

    HRESULT STDMETHODCALLTYPE Read(void* data, ULONG size, ULONG* read) override {
        if (read != nullptr) *read = 0;
        if (data == nullptr && size != 0) return E_POINTER;
        const auto available = position_ < bytes_.size()
            ? bytes_.size() - static_cast<std::size_t>(position_)
            : 0;
        const auto count = std::min<std::size_t>(available, size);
        if (count != 0) {
            std::memcpy(data, bytes_.data() + position_, count);
            position_ += count;
        }
        if (read != nullptr) *read = static_cast<ULONG>(count);
        return count == size ? S_OK : S_FALSE;
    }

    HRESULT STDMETHODCALLTYPE Write(const void* data, ULONG size,
                                    ULONG* written) override {
        if (written != nullptr) *written = 0;
        if (data == nullptr && size != 0) return E_POINTER;
        if (position_ > std::numeric_limits<std::size_t>::max() - size) {
            return STG_E_MEDIUMFULL;
        }
        const std::size_t end = static_cast<std::size_t>(position_) + size;
        if (end > bytes_.size()) bytes_.resize(end);
        if (size != 0) std::memcpy(bytes_.data() + position_, data, size);
        position_ = end;
        if (written != nullptr) *written = size;
        return S_OK;
    }

    HRESULT STDMETHODCALLTYPE Seek(LARGE_INTEGER move, DWORD origin,
                                   ULARGE_INTEGER* new_position) override {
        LONGLONG base = 0;
        switch (origin) {
            case STREAM_SEEK_SET: base = 0; break;
            case STREAM_SEEK_CUR: base = static_cast<LONGLONG>(position_); break;
            case STREAM_SEEK_END: base = static_cast<LONGLONG>(bytes_.size()); break;
            default: return STG_E_INVALIDFUNCTION;
        }
        if ((move.QuadPart > 0 && base > std::numeric_limits<LONGLONG>::max() - move.QuadPart) ||
            (move.QuadPart < 0 && base < std::numeric_limits<LONGLONG>::min() - move.QuadPart)) {
            return STG_E_INVALIDFUNCTION;
        }
        const LONGLONG next = base + move.QuadPart;
        if (next < 0) return STG_E_INVALIDFUNCTION;
        position_ = static_cast<ULONGLONG>(next);
        if (new_position != nullptr) new_position->QuadPart = position_;
        return S_OK;
    }

    HRESULT STDMETHODCALLTYPE SetSize(ULARGE_INTEGER size) override {
        if (size.QuadPart > std::numeric_limits<std::size_t>::max()) {
            return STG_E_MEDIUMFULL;
        }
        bytes_.resize(static_cast<std::size_t>(size.QuadPart));
        if (position_ > size.QuadPart) position_ = size.QuadPart;
        return S_OK;
    }

    HRESULT STDMETHODCALLTYPE CopyTo(IStream*, ULARGE_INTEGER, ULARGE_INTEGER*,
                                     ULARGE_INTEGER*) override {
        return E_NOTIMPL;
    }
    HRESULT STDMETHODCALLTYPE Commit(DWORD) override { return S_OK; }
    HRESULT STDMETHODCALLTYPE Revert() override { return E_NOTIMPL; }
    HRESULT STDMETHODCALLTYPE LockRegion(ULARGE_INTEGER, ULARGE_INTEGER, DWORD) override {
        return E_NOTIMPL;
    }
    HRESULT STDMETHODCALLTYPE UnlockRegion(ULARGE_INTEGER, ULARGE_INTEGER, DWORD) override {
        return E_NOTIMPL;
    }

    HRESULT STDMETHODCALLTYPE Stat(STATSTG* stat, DWORD) override {
        if (stat == nullptr) return E_POINTER;
        std::memset(stat, 0, sizeof(*stat));
        stat->type = STGTY_STREAM;
        stat->cbSize.QuadPart = bytes_.size();
        stat->grfMode = STGM_READWRITE;
        return S_OK;
    }

    HRESULT STDMETHODCALLTYPE Clone(IStream**) override { return E_NOTIMPL; }

private:
    ~VectorStream() = default;

    std::atomic<ULONG> references_{1};
    std::vector<std::uint8_t>& bytes_;
    ULONGLONG position_ = 0;
};

struct WicThreadContext {
    IWICImagingFactory* factory = nullptr;
    bool attempted = false;
    bool com_initialized = false;

    ~WicThreadContext() {
        release_com(factory);
        if (com_initialized) CoUninitialize();
    }
};

thread_local WicThreadContext wic_context;

IWICImagingFactory* get_wic_factory() noexcept {
    if (wic_context.factory != nullptr) return wic_context.factory;
    if (wic_context.attempted) return nullptr;
    wic_context.attempted = true;

    const HRESULT apartment = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    if (SUCCEEDED(apartment)) {
        wic_context.com_initialized = true;
    } else if (apartment != RPC_E_CHANGED_MODE) {
        return nullptr;
    }

    IWICImagingFactory* factory = nullptr;
    const HRESULT result = CoCreateInstance(
        CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER,
        IID_PPV_ARGS(&factory));
    if (FAILED(result)) return nullptr;
    wic_context.factory = factory;
    return factory;
}

bool encode_wic(const std::uint8_t* data, int width, int height,
                std::size_t stride_bytes, std::vector<std::uint8_t>& output,
                int quality) {
    if (data == nullptr || width <= 0 || height <= 0 ||
        stride_bytes < static_cast<std::size_t>(width) * 3 ||
        stride_bytes > std::numeric_limits<UINT>::max() ||
        static_cast<std::uint64_t>(stride_bytes) * height > std::numeric_limits<UINT>::max()) {
        return false;
    }

    IWICImagingFactory* factory = get_wic_factory();
    if (factory == nullptr) return false;

    output.clear();
    output.reserve(std::max(output.capacity(),
                            static_cast<std::size_t>(width) * height / 2));
    IStream* stream = new (std::nothrow) VectorStream(output);
    if (stream == nullptr) return false;

    IWICBitmapEncoder* encoder = nullptr;
    IWICBitmapFrameEncode* frame = nullptr;
    IPropertyBag2* properties = nullptr;
    HRESULT result = factory->CreateEncoder(
        GUID_ContainerFormatJpeg, nullptr, &encoder);
    if (SUCCEEDED(result)) {
        result = encoder->Initialize(stream, WICBitmapEncoderNoCache);
    }
    if (SUCCEEDED(result)) {
        result = encoder->CreateNewFrame(&frame, &properties);
    }
    if (SUCCEEDED(result) && properties != nullptr) {
        PROPBAG2 option{};
        option.pstrName = const_cast<LPOLESTR>(L"ImageQuality");
        VARIANT value;
        VariantInit(&value);
        value.vt = VT_R4;
        value.fltVal = static_cast<float>(normalized_quality(quality, 75)) / 100.0f;
        result = properties->Write(1, &option, &value);
        VariantClear(&value);
    }
    if (SUCCEEDED(result)) result = frame->Initialize(properties);
    if (SUCCEEDED(result)) {
        result = frame->SetSize(static_cast<UINT>(width), static_cast<UINT>(height));
    }
    if (SUCCEEDED(result)) {
        GUID pixel_format = GUID_WICPixelFormat24bppBGR;
        result = frame->SetPixelFormat(&pixel_format);
        if (SUCCEEDED(result) && pixel_format != GUID_WICPixelFormat24bppBGR) {
            result = WINCODEC_ERR_UNSUPPORTEDOPERATION;
        }
    }
    if (SUCCEEDED(result)) {
        result = frame->WritePixels(
            static_cast<UINT>(height), static_cast<UINT>(stride_bytes),
            static_cast<UINT>(stride_bytes * static_cast<std::size_t>(height)),
            const_cast<BYTE*>(data));
    }
    if (SUCCEEDED(result)) result = frame->Commit();
    if (SUCCEEDED(result)) result = encoder->Commit();

    release_com(properties);
    release_com(frame);
    release_com(encoder);
    stream->Release();
    if (FAILED(result) || output.size() < 4 || output[0] != 0xff ||
        output[1] != 0xd8 || output[output.size() - 2] != 0xff ||
        output[output.size() - 1] != 0xd9) {
        output.clear();
        return false;
    }
    return true;
}

#endif

}  // namespace

FastJpegEncoder::FastJpegEncoder(int default_quality) noexcept
    : default_quality_(normalized_quality(default_quality, 75)) {}

bool FastJpegEncoder::encode(const cv::Mat& bgr, std::vector<std::uint8_t>& output,
                             int quality) const {
    if (bgr.empty() || bgr.type() != CV_8UC3) return false;
    return encode_bgr(bgr.data, bgr.cols, bgr.rows, bgr.step, output, quality);
}

bool FastJpegEncoder::encode_bgr(const std::uint8_t* data, int width, int height,
                                 std::size_t stride_bytes,
                                 std::vector<std::uint8_t>& output,
                                 int quality) const {
    const int selected_quality = normalized_quality(quality, default_quality_);
#ifdef _WIN32
    if (encode_wic(data, width, height, stride_bytes, output, selected_quality)) {
        return true;
    }
#endif
    if (data == nullptr || width <= 0 || height <= 0 ||
        stride_bytes < static_cast<std::size_t>(width) * 3) {
        return false;
    }
    cv::Mat bgr(height, width, CV_8UC3,
                const_cast<std::uint8_t*>(data), stride_bytes);
    return encode_opencv(bgr, output, selected_quality);
}

}  // namespace rt
