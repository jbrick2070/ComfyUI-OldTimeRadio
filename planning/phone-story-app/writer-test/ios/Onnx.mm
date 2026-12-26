#import "Onnx.h"
#include <onnxruntime_cxx_api.h>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

static void fail(NSError **error, const char *why) {
    if (error) *error = [NSError errorWithDomain:@"Onnx" code:1 userInfo:@{NSLocalizedDescriptionKey: @(why)}];
}

@implementation Onnx { std::unique_ptr<Ort::Session> _session; }

- (nullable instancetype)initWithPath:(NSString *)path error:(NSError **)error {
    if (!(self = [super init])) return nil;
    try {
        static Ort::Env env(ORT_LOGGING_LEVEL_ERROR, "pictures");
        Ort::SessionOptions options;
        options.SetIntraOpNumThreads(4);
        options.DisableCpuMemArena();   // gives memory back between pictures
        _session = std::make_unique<Ort::Session>(env, path.UTF8String, options);
        return self;
    } catch (const std::exception &e) { fail(error, e.what()); return nil; }
}

- (nullable NSData *)run:(NSArray<NSString *> *)names data:(NSArray<NSData *> *)data shapes:(NSArray<NSArray<NSNumber *> *> *)shapes error:(NSError **)error {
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
        const char *outNames[] = {outName.get()};
        auto out = _session->Run(Ort::RunOptions{nullptr}, inputNames.data(), inputs.data(), count, outNames, 1);
        auto info = out[0].GetTensorTypeAndShapeInfo();
        if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) throw std::runtime_error("the output is not 32-bit floats");
        return [NSData dataWithBytes:out[0].GetTensorData<float>() length:info.GetElementCount() * sizeof(float)];
    } catch (const std::exception &e) { fail(error, e.what()); return nil; }
}
@end
