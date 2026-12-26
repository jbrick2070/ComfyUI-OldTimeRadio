#import <Foundation/Foundation.h>
NS_ASSUME_NONNULL_BEGIN
/// One ONNX model, held in memory for as long as this object lives.
@interface Onnx : NSObject
- (nullable instancetype)initWithPath:(NSString *)path error:(NSError **)error;
/// Raw numbers in, in the types the model asks for. Its first output comes back as 32-bit floats.
- (nullable NSData *)run:(NSArray<NSString *> *)names data:(NSArray<NSData *> *)data shapes:(NSArray<NSArray<NSNumber *> *> *)shapes error:(NSError **)error;
/// The same, for a model with several outputs: the one with this name.
- (nullable NSData *)run:(NSArray<NSString *> *)names data:(NSArray<NSData *> *)data shapes:(NSArray<NSArray<NSNumber *> *> *)shapes output:(nullable NSString *)output error:(NSError **)error;
@end
NS_ASSUME_NONNULL_END
