// SPDX-License-Identifier: MIT
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdint.h>
#include <string.h>

static uintptr_t runReleasedPipeline(id<MTLDevice> device, id<MTLLibrary> library,
                                     id<MTLCommandQueue> queue, NSString *name,
                                     id<MTLBuffer> out) {
    @autoreleasepool {
        NSError *error = nil;
        id<MTLFunction> function = [library newFunctionWithName:name];
        id<MTLComputePipelineState> pipeline = function ?
            [device newComputePipelineStateWithFunction:function error:&error] : nil;
        id<MTLCommandBuffer> command = [queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
        if (!pipeline || !encoder) { NSLog(@"Fixture pipeline %@ failed: %@", name, error); return 0; }
        uintptr_t address = (uintptr_t)(__bridge void *)pipeline;
        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:out offset:0 atIndex:0];
        MTLSize one = MTLSizeMake(1, 1, 1);
        [encoder dispatchThreads:one threadsPerThreadgroup:one];
        [encoder endEncoding];
        [command commit];
        [command waitUntilCompleted];
        return command.status == MTLCommandBufferStatusCompleted ? address : 0;
    }
}

static id<MTLComputePipelineState> recycledConstantsPipeline(id<MTLDevice> device,
                                                            id<MTLLibrary> library) {
    enum { seedCount = 256, probeCount = 2048 };
    uintptr_t released[seedCount];
    @autoreleasepool {
        NSMutableArray<MTLFunctionConstantValues *> *seeds = [NSMutableArray arrayWithCapacity:seedCount];
        for (NSUInteger i = 0; i < seedCount; ++i) {
            @autoreleasepool {
                MTLFunctionConstantValues *values = [MTLFunctionConstantValues new];
                [seeds addObject:values];
                released[i] = (uintptr_t)(__bridge void *)values;
                bool enabled = true;
                [values setConstantValue:&enabled type:MTLDataTypeBool atIndex:1];
                NSError *error = nil;
                if (![library newFunctionWithName:@"fixture_constant_seed" constantValues:values error:&error]) {
                    NSLog(@"Fixture constants seed failed: %@", error);
                    return nil;
                }
            }
        }
        [seeds removeAllObjects];
    }
    NSMutableArray<MTLFunctionConstantValues *> *probes = [NSMutableArray arrayWithCapacity:probeCount];
    for (NSUInteger i = 0; i < probeCount; ++i) {
        @autoreleasepool {
            MTLFunctionConstantValues *values = [MTLFunctionConstantValues new];
            [probes addObject:values];
            uintptr_t address = (uintptr_t)(__bridge void *)values;
            NSUInteger index = 0;
            while (index < seedCount && released[index] != address) ++index;
            if (index == seedCount) continue;
            uint32_t value = 73;
            [values setConstantValue:&value type:MTLDataTypeUInt atIndex:0];
            NSError *error = nil;
            id<MTLFunction> function = [library newFunctionWithName:@"fixture_constants_fresh"
                                                    constantValues:values error:&error];
            id<MTLComputePipelineState> pipeline = function ?
                [device newComputePipelineStateWithFunction:function error:&error] : nil;
            if (pipeline) fprintf(stderr, "fixture constants object address reused: yes\n");
            else NSLog(@"Fixture fresh constants failed: %@", error);
            return pipeline;
        }
    }
    NSLog(@"Fixture could not observe reuse of a constants object address");
    return nil;
}

static int runResetPipeline(id<MTLDevice> device, id<MTLLibrary> library) {
    MTLFunctionConstantValues *values = [MTLFunctionConstantValues new];
    bool enabled = true;
    [values setConstantValue:&enabled type:MTLDataTypeBool atIndex:1];
    [values reset];
    uint32_t value = 79;
    [values setConstantValue:&value type:MTLDataTypeUInt atIndex:0];
    NSError *error = nil;
    id<MTLFunction> function = [library newFunctionWithName:@"fixture_constants_fresh"
                                            constantValues:values error:&error];
    id<MTLComputePipelineState> pipeline = function ?
        [device newComputePipelineStateWithFunction:function error:&error] : nil;
    id<MTLBuffer> out = [device newBufferWithLength:64 options:MTLResourceStorageModeShared];
    id<MTLCommandQueue> queue = [device newCommandQueue];
    id<MTLCommandBuffer> command = [queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
    if (!pipeline || !out || !encoder) { NSLog(@"Fixture reset pipeline failed: %@", error); return 4; }
    [encoder setComputePipelineState:pipeline];
    [encoder setBuffer:out offset:0 atIndex:0];
    const MTLSize one = MTLSizeMake(1, 1, 1);
    [encoder dispatchThreads:one threadsPerThreadgroup:one];
    [encoder endEncoding];
    [command commit];
    [command waitUntilCompleted];
    if (command.status != MTLCommandBufferStatusCompleted) return 5;
    uint32_t result = ((const uint32_t *)out.contents)[0];
    printf("%u\n", result);
    return result == 79 ? 0 : 6;
}

int main(int argc, const char **argv) {
    @autoreleasepool {
        if (argc != 3 && argc != 4) return 2;
        BOOL reset = argc == 4 && strcmp(argv[3], "reset") == 0;
        BOOL probe = argc == 4 && strcmp(argv[3], "probe") == 0;
        BOOL file = argc == 4 && strcmp(argv[3], "file") == 0;
        if (argc == 4 && !reset && !probe && !file) return 2;
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        NSError *error = nil;
        NSString *source = [NSString stringWithContentsOfFile:@(argv[1]) encoding:NSUTF8StringEncoding error:&error];
        id<MTLLibrary> library = source ? [device newLibraryWithSource:source options:nil error:&error] : nil;
        if (!library) { NSLog(@"Fixture compilation failed: %@", error); return 3; }
        if (reset) return runResetPipeline(device, library);
        NSMutableArray<id<MTLComputePipelineState>> *pipelines = [NSMutableArray array];
        for (NSString *name in @[@"fixture_first", @"fixture_overwrite", @"fixture_offset"]) {
            id<MTLFunction> function = [library newFunctionWithName:name];
            id<MTLComputePipelineState> pipeline = function ?
                [device newComputePipelineStateWithFunction:function error:&error] : nil;
            if (!pipeline) { NSLog(@"Fixture pipeline %@ failed: %@", name, error); return 3; }
            [pipelines addObject:pipeline];
        }
        MTLFunctionConstantValues *indexed = [MTLFunctionConstantValues new];
        bool enabled = true;
        uint32_t value = 40;
        [indexed setConstantValue:&enabled type:MTLDataTypeBool atIndex:1];
        [indexed setConstantValue:&value type:MTLDataTypeUInt atIndex:0];
        value = 50;
        [indexed setConstantValue:&value type:MTLDataTypeUInt atIndex:0];
        MTLFunctionConstantValues *named = [MTLFunctionConstantValues new];
        enabled = false;
        value = 60;
        [named setConstantValue:&value type:MTLDataTypeUInt withName:@"specialization"];
        [named setConstantValue:&enabled type:MTLDataTypeBool atIndex:1];
        NSArray<MTLFunctionConstantValues *> *constantSets = @[indexed, named, indexed];
        NSArray<NSString *> *specializedNames = @[@"fixture_inline", @"fixture_inline", @"fixture_inline_reused"];
        for (NSUInteger i = 0; i < constantSets.count; i++) {
            id<MTLFunction> function = [library newFunctionWithName:specializedNames[i]
                                                    constantValues:constantSets[i] error:&error];
            id<MTLComputePipelineState> pipeline = function ?
                [device newComputePipelineStateWithFunction:function error:&error] : nil;
            if (!pipeline) { NSLog(@"Fixture specialization failed: %@", error); return 3; }
            [pipelines addObject:pipeline];
        }
        id<MTLComputePipelineState> freshConstants = recycledConstantsPipeline(device, library);
        if (!freshConstants) return 3;
        id<MTLLibrary> mlx = file ? [device newLibraryWithFile:@(argv[2]) error:&error] :
            [device newLibraryWithURL:[NSURL fileURLWithPath:@(argv[2])] error:&error];
        id<MTLFunction> copy = [mlx newFunctionWithName:@"s_copybfloat16bfloat16"];
        id<MTLComputePipelineState> copyPipeline = copy ?
            [device newComputePipelineStateWithFunction:copy error:&error] : nil;
        if (!copyPipeline) { NSLog(@"Fixture metallib failed: %@", error); return 3; }
        id<MTLComputePipelineState> probePipeline = nil;
        if (probe) {
            id<MTLFunction> function = [library newFunctionWithName:@"fixture_unhooked"];
            probePipeline = function ? [device newComputePipelineStateWithFunction:function error:&error] : nil;
            if (!probePipeline) { NSLog(@"Fixture unhooked setter probe failed to compile: %@", error); return 3; }
        }

        NSMutableArray<id<MTLBuffer>> *original = [NSMutableArray array];
        for (uint32_t i = 0; i < 6; ++i) {
            id<MTLBuffer> buffer = [device newBufferWithLength:64 options:MTLResourceStorageModeShared];
            if (!buffer) return 4;
            ((uint32_t *)buffer.contents)[0] = i;
            [original addObject:buffer];
        }
        id<MTLBuffer> replacement = [device newBufferWithLength:128 options:MTLResourceStorageModeShared];
        id<MTLBuffer> overwriteOut = [device newBufferWithLength:64 options:MTLResourceStorageModeShared];
        id<MTLBuffer> offsetOut = [device newBufferWithLength:64 options:MTLResourceStorageModeShared];
        id<MTLBuffer> indexOut = [device newBufferWithLength:64 options:MTLResourceStorageModeShared];
        id<MTLBuffer> nameOut = [device newBufferWithLength:64 options:MTLResourceStorageModeShared];
        id<MTLBuffer> reusedOut = [device newBufferWithLength:64 options:MTLResourceStorageModeShared];
        id<MTLBuffer> retiredOut = [device newBufferWithLength:64 options:MTLResourceStorageModeShared];
        id<MTLBuffer> replacementOut = [device newBufferWithLength:64 options:MTLResourceStorageModeShared];
        id<MTLBuffer> copyIn = [device newBufferWithLength:64 options:MTLResourceStorageModeShared];
        id<MTLBuffer> copyOut = [device newBufferWithLength:64 options:MTLResourceStorageModeShared];
        id<MTLBuffer> freshOut = [device newBufferWithLength:64 options:MTLResourceStorageModeShared];
        id<MTLBuffer> probeOut = probe ? [device newBufferWithLength:64 options:MTLResourceStorageModeShared] : nil;
        if (!replacement || !overwriteOut || !offsetOut || !indexOut || !nameOut ||
            !reusedOut || !retiredOut || !replacementOut || !copyIn || !copyOut || !freshOut || (probe && !probeOut)) return 4;
        ((uint32_t *)replacement.contents)[0] = 30;
        ((uint32_t *)replacement.contents)[16 / sizeof(uint32_t)] = 70;
        ((uint16_t *)copyIn.contents)[0] = 0x4140;

        id<MTLCommandQueue> queue = [device newCommandQueue];
        id<MTLCommandBuffer> command = [queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
        if (!encoder) return 4;
        const MTLSize one = MTLSizeMake(1, 1, 1);
        [encoder setComputePipelineState:pipelines[0]];
        for (NSUInteger i = 0; i < original.count; ++i)
            [encoder setBuffer:original[i] offset:0 atIndex:i];
        [encoder dispatchThreads:one threadsPerThreadgroup:one];

        [encoder setComputePipelineState:pipelines[1]];
        [encoder setBuffer:overwriteOut offset:0 atIndex:0];
        uint32_t superseded = 900;
        [encoder setBytes:&superseded length:sizeof(superseded) atIndex:2];
        [encoder setBuffer:replacement offset:0 atIndex:2];
        [encoder dispatchThreads:one threadsPerThreadgroup:one];

        [encoder setComputePipelineState:pipelines[2]];
        [encoder setBuffer:offsetOut offset:0 atIndex:0];
        [encoder setBufferOffset:16 atIndex:2];
        [encoder dispatchThreads:one threadsPerThreadgroup:one];

        [encoder setComputePipelineState:pipelines[3]];
        id<MTLBuffer> __unsafe_unretained bulk[] = {indexOut, original[1]};
        NSUInteger offsets[] = {0, 0};
        [encoder setBuffers:bulk offsets:offsets withRange:NSMakeRange(0, 2)];
        [encoder setBuffer:original[2] offset:0 atIndex:2];
        uint32_t inlineValue = 300;
        [encoder setBytes:&inlineValue length:sizeof(inlineValue) atIndex:2];
        [encoder dispatchThreads:one threadsPerThreadgroup:one];

        [encoder setComputePipelineState:pipelines[4]];
        [encoder setBuffer:nameOut offset:0 atIndex:0];
        [encoder dispatchThreads:one threadsPerThreadgroup:one];

        [encoder setComputePipelineState:pipelines[5]];
        [encoder setBuffer:reusedOut offset:0 atIndex:0];
        [encoder dispatchThreads:one threadsPerThreadgroup:one];

        [encoder setComputePipelineState:copyPipeline];
        [encoder setBuffer:copyIn offset:0 atIndex:0];
        [encoder setBuffer:copyOut offset:0 atIndex:1];
        uint32_t count = 1;
        [encoder setBytes:&count length:sizeof(count) atIndex:2];
        [encoder dispatchThreads:one threadsPerThreadgroup:one];
        [encoder setComputePipelineState:freshConstants];
        [encoder setBuffer:freshOut offset:0 atIndex:0];
        [encoder dispatchThreads:one threadsPerThreadgroup:one];
        if (probe) {
            [encoder setComputePipelineState:probePipeline];
            [encoder setBuffer:probeOut offset:0 atIndex:0];
            [encoder setThreadgroupMemoryLength:16 atIndex:0];
            [encoder dispatchThreads:one threadsPerThreadgroup:one];
        }
        [encoder endEncoding];
        [command commit];
        [command waitUntilCompleted];
        if (command.status != MTLCommandBufferStatusCompleted) {
            NSLog(@"Fixture command failed: %@", command.error);
            return 5;
        }
        uintptr_t retired = runReleasedPipeline(device, library, queue, @"fixture_retired", retiredOut);
        uintptr_t successor = runReleasedPipeline(device, library, queue, @"fixture_replacement", replacementOut);
        if (!retired || !successor) return 5;
        fprintf(stderr, "fixture pipeline address reused: %s\n", retired == successor ? "yes" : "no");
        uint32_t first = ((const uint32_t *)original[0].contents)[0];
        uint32_t overwrite = ((const uint32_t *)overwriteOut.contents)[0];
        uint32_t offset = ((const uint32_t *)offsetOut.contents)[0];
        uint32_t indexedResult = ((const uint32_t *)indexOut.contents)[0];
        uint32_t namedResult = ((const uint32_t *)nameOut.contents)[0];
        uint16_t copied = ((const uint16_t *)copyOut.contents)[0];
        uint32_t probeResult = probe ? ((const uint32_t *)probeOut.contents)[0] : 0;
        uint32_t reused = ((const uint32_t *)reusedOut.contents)[0];
        uint32_t retiredResult = ((const uint32_t *)retiredOut.contents)[0];
        uint32_t successorResult = ((const uint32_t *)replacementOut.contents)[0];
        uint32_t freshResult = ((const uint32_t *)freshOut.contents)[0];
        printf("%u %u %u %u %u %u %u %u %u %u %u\n", first, overwrite, offset,
               indexedResult, namedResult, reused, copied, retiredResult, successorResult, freshResult, probeResult);
        return first == 15 && overwrite == 31 && offset == 70 && indexedResult == 1351 &&
            namedResult == 361 && reused == 2351 && copied == 0x4140 && retiredResult == 71 &&
            successorResult == 72 && freshResult == 73 && (!probe || probeResult == 22) ? 0 : 6;
    }
}
