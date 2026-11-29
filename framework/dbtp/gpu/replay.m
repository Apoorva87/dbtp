// SPDX-License-Identifier: MIT
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <string.h>

static MTLSize sizeFrom(NSArray<NSNumber *> *s) {
    return MTLSizeMake(s[0].unsignedIntegerValue, s[1].unsignedIntegerValue, s[2].unsignedIntegerValue);
}

static NSData *decodeHex(NSString *hex) {
    NSMutableData *data = [NSMutableData dataWithLength:hex.length / 2];
    uint8_t *bytes = data.mutableBytes;
    for (NSUInteger i = 0; i < data.length; ++i) {
        bytes[i] = strtoul([[hex substringWithRange:NSMakeRange(i * 2, 2)] UTF8String], NULL, 16);
    }
    return data;
}

static NSArray *bindings(id<MTLDevice> dev, NSDictionary *spec) {
    NSMutableArray *args = [NSMutableArray array];
    NSMutableDictionary *allocated = [NSMutableDictionary dictionary];
    for (id binding in spec[@"buffers"]) {
        if (binding == NSNull.null) {
            [args addObject:binding];
            continue;
        }
        if ([binding isKindOfClass:NSDictionary.class] && binding[@"allocation"]) {
            NSString *allocation = binding[@"allocation"];
            id<MTLBuffer> buffer = allocated[allocation];
            if (!buffer) {
                NSUInteger length = [binding[@"bytes"] unsignedIntegerValue];
                buffer = [dev newBufferWithLength:length options:MTLResourceStorageModeShared];
                if (!buffer) return nil;
                memset(buffer.contents, 0, buffer.length);
                allocated[allocation] = buffer;
            }
            NSUInteger offset = [binding[@"offset"] unsignedIntegerValue];
            NSData *data = decodeHex(binding[@"small_hex"]);
            if (offset >= buffer.length || (data.length && data.length != buffer.length)) return nil;
            if (data.length) memcpy(buffer.contents, data.bytes, data.length);
            [args addObject:buffer];
            continue;
        }
        if ([binding isKindOfClass:NSNumber.class]) {
            id<MTLBuffer> buffer = [dev newBufferWithLength:[binding unsignedIntegerValue]
                                                  options:MTLResourceStorageModeShared];
            if (!buffer) return nil;
            memset(buffer.contents, 0, buffer.length);
            [args addObject:buffer];
        } else if (binding[@"fill_float"]) {
            NSUInteger length = [binding[@"bytes"] unsignedIntegerValue];
            id<MTLBuffer> buffer = [dev newBufferWithLength:length options:MTLResourceStorageModeShared];
            if (!buffer) return nil;
            float *values = buffer.contents;
            float value = [binding[@"fill_float"] floatValue];
            for (NSUInteger j = 0; j < length / sizeof(float); ++j) values[j] = value;
            [args addObject:buffer];
        } else {
            NSData *data = decodeHex(binding[@"hex"]);
            if ([binding[@"device"] boolValue]) {
                id<MTLBuffer> buffer = [dev newBufferWithBytes:data.bytes length:data.length
                                                      options:MTLResourceStorageModeShared];
                if (!buffer) return nil;
                [args addObject:buffer];
            } else {
                [args addObject:data];
            }
        }
    }
    return args;
}

static NSDictionary *run(id<MTLDevice> dev, id<MTLCommandQueue> queue,
                         id<MTLCounterSampleBuffer> samples, NSUInteger repetitions,
                         void (^encode)(id<MTLComputeCommandEncoder>)) {
    NSMutableArray *durations = [NSMutableArray array];
    NSMutableArray *commands = [NSMutableArray array];
    for (NSUInteger i = 0; i <= repetitions; i++) {
        @autoreleasepool {
            MTLCounterResultTimestamp stamp[2];
            MTLTimestamp cpu0, gpu0, cpu1, gpu1;
            [dev sampleTimestamps:&cpu0 gpuTimestamp:&gpu0];
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            MTLComputePassDescriptor *pass = [MTLComputePassDescriptor computePassDescriptor];
            MTLComputePassSampleBufferAttachmentDescriptor *attachment = pass.sampleBufferAttachments[0];
            attachment.sampleBuffer = samples;
            attachment.startOfEncoderSampleIndex = 0;
            attachment.endOfEncoderSampleIndex = 1;
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDescriptor:pass];
            encode(enc);
            [enc endEncoding];
            dispatch_semaphore_t complete = dispatch_semaphore_create(0);
            [cb addCompletedHandler:^(id<MTLCommandBuffer> finished) {
                dispatch_semaphore_signal(complete);
            }];
            [cb commit];
            if (dispatch_semaphore_wait(complete, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC)))
                return @{@"error":@"Metal command buffer exceeded 5 seconds", @"command_failed":@YES};
            if (cb.status != MTLCommandBufferStatusCompleted)
                return @{@"error":cb.error.localizedDescription ?: @"Metal command failed", @"command_failed":@YES};
            [dev sampleTimestamps:&cpu1 gpuTimestamp:&gpu1];
            NSData *result = [samples resolveCounterRange:NSMakeRange(0, 2)];
            if (result.length != sizeof(stamp) || gpu1 <= gpu0 || cpu1 <= cpu0)
                return @{@"error":@"invalid or uncalibrated counter samples"};
            memcpy(stamp, result.bytes, sizeof(stamp));
            if (stamp[0].timestamp == MTLCounterErrorValue || stamp[1].timestamp == MTLCounterErrorValue ||
                stamp[1].timestamp <= stamp[0].timestamp)
                return @{@"error":@"invalid encoder interval"};
            if (i > 0) {
                double secondsPerTick = (double)(cpu1 - cpu0) / (double)(gpu1 - gpu0) * 1e-9;
                [durations addObject:@((stamp[1].timestamp - stamp[0].timestamp) * secondsPerTick)];
                [commands addObject:@(cb.GPUEndTime - cb.GPUStartTime)];
            }
        }
    }
    NSArray *ordered = [durations sortedArrayUsingSelector:@selector(compare:)];
    return @{@"stage_median_s":ordered[repetitions/2],@"stage_samples_s":durations,@"isolated_command_buffer_s":commands};
}

static void launch(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pipeline,
                   NSDictionary *spec, NSArray *args) {
    [enc setComputePipelineState:pipeline];
    for (NSUInteger j = 0; j < args.count; ++j) {
        id arg = args[j];
        if (arg == NSNull.null) continue;
        if ([arg isKindOfClass:NSData.class]) {
            NSData *data = arg;
            [enc setBytes:data.bytes length:data.length atIndex:j];
        } else {
            id binding = spec[@"buffers"][j];
            NSUInteger offset = [binding isKindOfClass:NSDictionary.class] ? [binding[@"offset"] unsignedIntegerValue] : 0;
            [enc setBuffer:arg offset:offset atIndex:j];
        }
    }
    if ([spec[@"dispatch_kind"] isEqual:@"threadgroups"])
        [enc dispatchThreadgroups:sizeFrom(spec[@"grid"]) threadsPerThreadgroup:sizeFrom(spec[@"group"])];
    else
        [enc dispatchThreads:sizeFrom(spec[@"grid"]) threadsPerThreadgroup:sizeFrom(spec[@"group"])];
}

static NSUInteger functionConstantSize(MTLDataType type) {
    switch (type) {
        case MTLDataTypeBool:
        case MTLDataTypeChar:
        case MTLDataTypeUChar: return 1;
        case MTLDataTypeShort:
        case MTLDataTypeUShort:
        case MTLDataTypeHalf:
        case MTLDataTypeBFloat: return 2;
        case MTLDataTypeInt:
        case MTLDataTypeUInt:
        case MTLDataTypeFloat: return 4;
        case MTLDataTypeLong:
        case MTLDataTypeULong: return 8;
        default: return 0;
    }
}

static id<MTLFunction> functionFromLibrary(id<MTLLibrary> library, NSDictionary *spec, NSError **error) {
    NSArray *captured = spec[@"function_constants"];
    if (!captured) {
        id<MTLFunction> function = [library newFunctionWithName:spec[@"name"]];
        // An unspecialized function with constants can abort Metal pipeline creation.
        return function.functionConstantsDictionary.count ? nil : function;
    }
    MTLFunctionConstantValues *constants = [MTLFunctionConstantValues new];
    for (NSDictionary *item in captured) {
        MTLDataType type = [item[@"type"] unsignedIntegerValue];
        NSData *value = decodeHex(item[@"hex"]);
        NSUInteger size = functionConstantSize(type);
        if (!size || value.length != size) return nil;
        if (item[@"name"])
            [constants setConstantValue:value.bytes type:type withName:item[@"name"]];
        else
            [constants setConstantValue:value.bytes type:type atIndex:[item[@"index"] unsignedIntegerValue]];
    }
    return [library newFunctionWithName:spec[@"name"] constantValues:constants error:error];
}

static id<MTLFunction> loadFunction(id<MTLDevice> dev, NSDictionary *spec, NSMutableDictionary *libraries,
                                   NSError **error) {
    NSString *libraryPath = spec[@"library"];
    NSString *path = libraryPath ?: spec[@"source"];
    if (!path) return nil;
    id<MTLLibrary> library = libraries[path];
    if (!library && libraryPath)
        library = [dev newLibraryWithURL:[NSURL fileURLWithPath:path] error:error];
    if (!library && !libraryPath) {
        NSString *source = [NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding error:error];
        MTLCompileOptions *options = [MTLCompileOptions new];
        options.languageVersion = MTLLanguageVersion4_0;
        options.mathMode = MTLMathModeSafe;
        if (source) library = [dev newLibraryWithSource:source options:options error:error];
    }
    if (library) libraries[path] = library;
    return functionFromLibrary(library, spec, error);
}

static int reflectPipelines(const char *inputPath, const char *outputPath) {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) return 3;
    NSData *input = [NSData dataWithContentsOfFile:@(inputPath)];
    NSArray *cases = input ? [NSJSONSerialization JSONObjectWithData:input options:0 error:NULL] : nil;
    if (![cases isKindOfClass:NSArray.class]) return 2;
    NSMutableDictionary *libraries = [NSMutableDictionary dictionary];
    NSMutableDictionary *result = [NSMutableDictionary dictionary];
    for (NSDictionary *spec in cases) @autoreleasepool {
        NSError *error = nil;
        id<MTLFunction> function = loadFunction(dev, spec, libraries, &error);
        MTLComputePipelineReflection *reflection = nil;
        id<MTLComputePipelineState> pipeline = function ?
            [dev newComputePipelineStateWithFunction:function
                                             options:MTLPipelineOptionBindingInfo | MTLPipelineOptionBufferTypeInfo
                                          reflection:&reflection error:&error] : nil;
        if (!pipeline || !reflection) {
            result[spec[@"pipeline_id"]] = @{@"error":error.localizedDescription ?: @"Pipeline reflection unavailable"};
            continue;
        }
        NSMutableArray *arguments = [NSMutableArray array];
        for (id<MTLBinding> binding in reflection.bindings) {
            if (!binding.isArgument) continue;
            NSUInteger size = binding.type == MTLBindingTypeBuffer
                ? [(id<MTLBufferBinding>)binding bufferDataSize] : 0;
            [arguments addObject:@{@"index":@(binding.index), @"type":@(binding.type),
                                   @"access":@(binding.access), @"size":@(size), @"name":binding.name}];
        }
        result[spec[@"pipeline_id"]] = @{@"arguments":arguments};
    }
    NSData *output = [NSJSONSerialization dataWithJSONObject:result options:NSJSONWritingSortedKeys error:NULL];
    return [output writeToFile:@(outputPath) atomically:YES] ? 0 : 4;
}

static void reportResult(NSUInteger index, NSDictionary *result) {
    NSData *data = [NSJSONSerialization dataWithJSONObject:result options:0 error:NULL];
    NSString *line = [[NSString alloc] initWithData:data encoding:NSUTF8StringEncoding];
    fprintf(stderr, "dbtp-replay result %lu %s\n", (unsigned long)index, line.UTF8String);
    fflush(stderr);
}

int main(int argc, const char **argv) {
    @autoreleasepool {
        if (argc == 4 && strcmp(argv[1], "--reflect") == 0)
            return reflectPipelines(argv[2], argv[3]);
        if (argc != 4 && argc != 5) {
            fprintf(stderr, "usage: replay cases.json odd-repetitions results.json [K|sequence]\n"
                            "       replay --reflect pipelines.json arguments.json\n");
            return 2;
        }
        BOOL sequenceMode = argc == 5 && strcmp(argv[4], "sequence") == 0;
        long repeat = argc == 5 && !sequenceMode ? strtol(argv[4], NULL, 10) : 1;
        if (repeat < 1 || repeat > 1024) return 2;
        long n = strtol(argv[2], NULL, 10);
        if (n < 1 || n > 101 || n % 2 == 0) return 2;
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev || ![dev supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]) return 3;
        id<MTLCounterSet> timestamps = nil;
        for (id<MTLCounterSet> set in dev.counterSets)
            if ([set.name isEqualToString:MTLCommonCounterSetTimestamp]) timestamps = set;
        if (!timestamps) return 3;
        MTLCounterSampleBufferDescriptor *descriptor = [MTLCounterSampleBufferDescriptor new];
        descriptor.counterSet = timestamps;
        descriptor.sampleCount = 2;
        descriptor.storageMode = MTLStorageModeShared;
        NSError *error = nil;
        id<MTLCounterSampleBuffer> samples = [dev newCounterSampleBufferWithDescriptor:descriptor error:&error];
        if (!samples) { NSLog(@"Counter setup: %@", error); return 3; }
        NSData *json = [NSData dataWithContentsOfFile:@(argv[1])];
        NSDictionary *input = json ? [NSJSONSerialization JSONObjectWithData:json options:0 error:&error] : nil;
        if (!input) { NSLog(@"Invalid cases: %@", error); return 2; }
        NSMutableArray *cases = [input[@"cases"] mutableCopy];
        BOOL generic = [input[@"zero_data"] boolValue];
        NSString *pending = generic ? NSProcessInfo.processInfo.environment[@"DBTP_REPLAY_PENDING"] : nil;
        if (argc == 4 && !generic) [cases addObjectsFromArray:@[
            @{@"source":@"framework/dbtp/gpu/peak.metal",@"name":@"copy_peak",@"phase":@"peak",
              @"grid":@[@8388608,@1,@1],@"group":@[@256,@1,@1],@"buffers":@[@134217728,@134217728]},
            @{@"source":@"framework/dbtp/gpu/peak.metal",@"name":@"fma_peak",@"phase":@"peak",
              @"grid":@[@1048576,@1,@1],@"group":@[@256,@1,@1],@"buffers":@[@16777216,@16777216]}
        ]];
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        if (!queue || !cases) return 3;
        NSMutableDictionary *pipelines = [NSMutableDictionary dictionary];
        NSMutableDictionary *libraries = [NSMutableDictionary dictionary];
        NSMutableArray *results = [NSMutableArray array];
        NSMutableDictionary *sequenceBindings = [NSMutableDictionary dictionary];
        NSMutableDictionary *sequencePipelines = [NSMutableDictionary dictionary];
        NSArray *order = input[@"sequence"];
        if (sequenceMode && !order.count) return 2;
        for (NSUInteger i = 0; i < cases.count; ++i) @autoreleasepool {
            NSDictionary *spec = cases[i];
            if (!generic && argc == 5 && ![spec[@"phase"] isEqual:@"decode"]) {
                [results addObject:NSNull.null];
                continue;
            }
            NSString *name = spec[@"name"];
            NSString *libraryPath = spec[@"library"];
            NSString *key = [NSString stringWithFormat:@"%@:%@:%@",libraryPath ?: spec[@"source"],
                             name, spec[@"function_constants"] ?: @[]];
            id<MTLComputePipelineState> pipe = pipelines[key];
            if (!pipe) {
                error = nil;
                id<MTLFunction> function = loadFunction(dev, spec, libraries, &error);
                if (function) pipe = [dev newComputePipelineStateWithFunction:function error:&error];
                if (pipe) pipelines[key] = pipe;
            }
            NSArray *args = pipe ? bindings(dev, spec) : nil;
            if (!args && generic) {
                NSDictionary *result = @{@"error":error.localizedDescription ?: @"Pipeline or buffer setup failed"};
                [results addObject:result];
                reportResult(i, result);
                continue;
            }
            if (!args) {
                NSLog(@"Setup failed for %@: %@", name, error);
                return 4;
            }
            if (sequenceMode) {
                sequenceBindings[@(i)] = args;
                sequencePipelines[@(i)] = pipe;
                continue;
            }
            if (generic) {
                if (pending && ![spec[@"failure_key"] writeToFile:pending atomically:YES
                                                         encoding:NSUTF8StringEncoding error:&error]) {
                    NSLog(@"Cannot record pending GPU replay: %@", error);
                    return 5;
                }
                fprintf(stderr, "dbtp-replay begin %lu\n", (unsigned long)i);
                fflush(stderr);
            }
            NSDictionary *result = run(dev, queue, samples, n, ^(id<MTLComputeCommandEncoder> enc) {
                for (long j = 0; j < repeat; ++j) launch(enc, pipe, spec, args);
            });
            if (!generic && result[@"error"]) { NSLog(@"%@ %@", name, result); return 4; }
            [results addObject:result];
            if (generic) reportResult(i, result);
            if ([result[@"command_failed"] boolValue]) break;
            if (generic) {
                if (pending && ![NSFileManager.defaultManager removeItemAtPath:pending error:&error]) {
                    NSLog(@"Cannot clear pending GPU replay: %@", error);
                    return 5;
                }
                fprintf(stderr, "dbtp-replay end %lu\n", (unsigned long)i);
                fflush(stderr);
            }
        }
        NSMutableDictionary *sequences = [NSMutableDictionary dictionary];
        if (sequenceMode) {
            for (NSNumber *index in order)
                if (!sequencePipelines[index]) return 2;
            for (NSString *omit in [@[@"full"] arrayByAddingObjectsFromArray:input[@"omit_keys"] ?: @[]]) {
                NSDictionary *result = run(dev, queue, samples, n, ^(id<MTLComputeCommandEncoder> enc) {
                    for (NSNumber *index in order) {
                        NSDictionary *spec = cases[index.unsignedIntegerValue];
                        if ([spec[@"key"] isEqual:omit]) continue;
                        launch(enc, sequencePipelines[index], spec, sequenceBindings[index]);
                    }
                });
                if (result[@"error"]) { NSLog(@"%@ %@", omit, result); return 4; }
                sequences[omit] = result;
            }
        }
        NSData *output = [NSJSONSerialization dataWithJSONObject:@{@"device":dev.name,@"cases":cases,@"results":results,@"repeat":@(repeat),@"sequences":sequences}
                                                        options:NSJSONWritingPrettyPrinted error:&error];
        if (![output writeToFile:@(argv[3]) atomically:YES]) return 4;
    }
    return 0;
}
