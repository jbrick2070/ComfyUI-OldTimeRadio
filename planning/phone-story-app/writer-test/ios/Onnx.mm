#import "Onnx.h"
#include <onnxruntime_cxx_api.h>
#include <sys/mman.h>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

static void fail(NSError **error, const char *why) {
    if (error) *error = [NSError errorWithDomain:@"Onnx" code:1 userInfo:@{NSLocalizedDescriptionKey: @(why)}];
}

// Big pieces of memory come straight from the phone and go straight back. The usual way keeps them for later, so 800 MB would still count as the
// app's own after the last picture is done.
namespace {
constexpr size_t kBig = 1 << 20, kHead = 64;   // the first 64 bytes of a piece say how big it is, or 0 for a small one
void *ORT_API_CALL take(OrtAllocator *, size_t size) {
    const size_t all = size + kHead;
    if (all < size) return nullptr;
    void *at = nullptr;
    if (all >= kBig) { at = mmap(nullptr, all, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0); if (at == MAP_FAILED) return nullptr; }
    else if (posix_memalign(&at, kHead, all)) return nullptr;
    *static_cast<size_t *>(at) = all >= kBig ? all : 0;
    return static_cast<char *>(at) + kHead;
}
void ORT_API_CALL give(OrtAllocator *, void *p) {
    if (!p) return;
    void *at = static_cast<char *>(p) - kHead;
    if (const size_t all = *static_cast<size_t *>(at)) munmap(at, all); else free(at);
}
const OrtMemoryInfo *ORT_API_CALL place(const OrtAllocator *) { static auto info = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault); return info; }
Ort::Env &engine() {
    static OrtAllocator memory = [] { OrtAllocator m{}; m.version = ORT_API_VERSION; m.Alloc = take; m.Free = give; m.Info = place; m.Reserve = take; return m; }();
    static Ort::Env env = [] { Ort::Env e(ORT_LOGGING_LEVEL_ERROR, "pictures"); e.RegisterAllocator(&memory); return e; }();
    return env;
}
}

@implementation Onnx { std::unique_ptr<Ort::Session> _session; }

- (nullable instancetype)initWithPath:(NSString *)path error:(NSError **)error {
    if (!(self = [super init])) return nil;
    try {
        Ort::SessionOptions options;
        options.SetIntraOpNumThreads(4);
        options.DisableCpuMemArena();
        options.AddConfigEntry("session.use_env_allocators", "1");
        _session = std::make_unique<Ort::Session>(engine(), path.UTF8String, options);
        return self;
    } catch (const std::exception &e) { fail(error, e.what()); return nil; }
}

- (nullable NSData *)run:(NSArray<NSString *> *)names data:(NSArray<NSData *> *)data shapes:(NSArray<NSArray<NSNumber *> *> *)shapes error:(NSError **)error { return [self run:names data:data shapes:shapes output:nil error:error]; }
- (nullable NSData *)run:(NSArray<NSString *> *)names data:(NSArray<NSData *> *)data shapes:(NSArray<NSArray<NSNumber *> *> *)shapes output:(nullable NSString *)output error:(NSError **)error {
    try {
        const size_t count = names.count;
        if (data.count != count || shapes.count != count || _session->GetInputCount() != count) throw std::runtime_error("wrong number of inputs");
        Ort::AllocatorWithDefaultOptions allocator;
        auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        std::vector<Ort::Value> inputs;
        std::vector<const char *> inputNames;
        for (size_t i = 0; i < count; i++) {
            size_t at = 0;
            while (at < count && std::string(_session->GetInputNameAllocated(at, allocator).get()) != names[i].UTF8String) at++;
            if (at == count) throw std::runtime_error(std::string("no input named ") + names[i].UTF8String);
            auto type = _session->GetInputTypeInfo(at).GetTensorTypeAndShapeInfo().GetElementType();
            std::vector<int64_t> shape;
            for (NSNumber *n in shapes[i]) shape.push_back(n.longLongValue);
            inputs.push_back(Ort::Value::CreateTensor(memory, const_cast<void *>(data[i].bytes), data[i].length, shape.data(), shape.size(), type));
            inputNames.push_back(names[i].UTF8String);
        }
        auto outName = _session->GetOutputNameAllocated(0, allocator);
        const char *outNames[] = {output ? output.UTF8String : outName.get()};
        auto out = _session->Run(Ort::RunOptions{nullptr}, inputNames.data(), inputs.data(), count, outNames, 1);
        auto info = out[0].GetTensorTypeAndShapeInfo();
        if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) throw std::runtime_error("the output is not 32-bit floats");
        return [NSData dataWithBytes:out[0].GetTensorData<float>() length:info.GetElementCount() * sizeof(float)];
    } catch (const std::exception &e) { fail(error, e.what()); return nil; }
}
@end
