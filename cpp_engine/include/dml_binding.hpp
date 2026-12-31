#pragma once

#include <memory>

namespace Ort { struct Value; }

namespace rt {

class D3d11Preprocessor;
struct SessionBundle;

// One shared input buffer. Complete dispatch_bound() before run(), then
// complete run() before dispatching again. The session and output storage
// must outlive their binding. A false init leaves the ordinary EP path usable.
class DmlBinding {
public:
    DmlBinding();
    ~DmlBinding();
    DmlBinding(DmlBinding&&) noexcept;
    DmlBinding& operator=(DmlBinding&&) noexcept;

    bool init(SessionBundle& bundle, D3d11Preprocessor& gpu, int image_size,
              const char* input_name, const char* output_name, Ort::Value& output);
    void run();
    void run(Ort::Value& output);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace rt
