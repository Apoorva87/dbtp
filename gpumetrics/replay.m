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
    for (id binding in spec[@"buffers"]) {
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
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted)
                return @{@"error":cb.error.localizedDescription ?: @"Metal command failed"};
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
        if ([arg isKindOfClass:NSData.class]) {
            NSData *data = arg;
            [enc setBytes:data.bytes length:data.length atIndex:j];
        } else {
            [enc setBuffer:arg offset:0 atIndex:j];
        }
    }
    [enc dispatchThreads:sizeFrom(spec[@"grid"]) threadsPerThreadgroup:sizeFrom(spec[@"group"])];
}

int main(int argc, const char **argv) {
    @autoreleasepool {
        if (argc != 4 && argc != 5) {
            fprintf(stderr, "usage: replay cases.json odd-repetitions results.json [K|sequence]\n");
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
        if (argc == 4) [cases addObjectsFromArray:@[
            @{@"source":@"gpumetrics/peak.metal",@"name":@"copy_peak",@"phase":@"peak",
              @"grid":@[@8388608,@1,@1],@"group":@[@256,@1,@1],@"buffers":@[@134217728,@134217728]},
            @{@"source":@"gpumetrics/peak.metal",@"name":@"fma_peak",@"phase":@"peak",
              @"grid":@[@1048576,@1,@1],@"group":@[@256,@1,@1],@"buffers":@[@16777216,@16777216]}
        ]];
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        if (!queue || !cases) return 3;
        NSMutableDictionary *pipelines = [NSMutableDictionary dictionary];
        NSMutableArray *results = [NSMutableArray array];
        NSMutableDictionary *sequenceBindings = [NSMutableDictionary dictionary];
        NSMutableDictionary *sequencePipelines = [NSMutableDictionary dictionary];
        NSArray *order = input[@"sequence"];
        if (sequenceMode && !order.count) return 2;
        for (NSUInteger i = 0; i < cases.count; ++i) @autoreleasepool {
            NSDictionary *spec = cases[i];
            if (argc == 5 && ![spec[@"phase"] isEqual:@"decode"]) {
                [results addObject:NSNull.null];
                continue;
            }
            NSString *name = spec[@"name"];
            NSString *key = [NSString stringWithFormat:@"%@:%@",spec[@"source"], name];
            id<MTLComputePipelineState> pipe = pipelines[key];
            if (!pipe) {
                NSString *source = [NSString stringWithContentsOfFile:spec[@"source"] encoding:NSUTF8StringEncoding error:&error];
                MTLCompileOptions *options = [MTLCompileOptions new];
                options.languageVersion = MTLLanguageVersion4_0;
                options.mathMode = MTLMathModeSafe;
                id<MTLLibrary> library = source ? [dev newLibraryWithSource:source options:options error:&error] : nil;
                id<MTLFunction> function = [library newFunctionWithName:name];
                if (function) pipe = [dev newComputePipelineStateWithFunction:function error:&error];
                if (pipe) pipelines[key] = pipe;
            }
            NSArray *args = pipe ? bindings(dev, spec) : nil;
            if (!args) {
                NSLog(@"Setup failed for %@: %@", name, error);
                return 4;
            }
            if (sequenceMode) {
                sequenceBindings[@(i)] = args;
                sequencePipelines[@(i)] = pipe;
                continue;
            }
            NSDictionary *result = run(dev, queue, samples, n, ^(id<MTLComputeCommandEncoder> enc) {
                for (long j = 0; j < repeat; ++j) launch(enc, pipe, spec, args);
            });
            if (result[@"error"]) { NSLog(@"%@ %@", name, result); return 4; }
            [results addObject:result];
        }
        NSMutableDictionary *sequences = [NSMutableDictionary dictionary];
        if (sequenceMode) {
            for (NSNumber *index in order)
                if (!sequencePipelines[index]) return 2;
            for (NSString *omit in @[@"full", @"qmm_16_2048", @"norm"]) {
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
