// SPDX-License-Identifier: MIT
#include <metal_stdlib>
using namespace metal;

// Each dispatch copies a 128 MiB array of float4.
kernel void copy_peak(const device float4 *input [[buffer(0)]],
                      device float4 *output [[buffer(1)]],
                      uint id [[thread_position_in_grid]]) {
    output[id] = input[id];
}

// Eight independent FMA lanes per thread, 256 iterations.
kernel void fma_peak(const device float4 *input [[buffer(0)]],
                     device float4 *output [[buffer(1)]],
                     uint id [[thread_position_in_grid]]) {
    float4 a = input[id] + 0.5f;
    float4 b = input[id] + 0.25f;
    for (uint i = 0; i < 256; ++i) {
        a = fma(a, 0.9997f, 0.001f);
        b = fma(b, 0.9999f, 0.002f);
    }
    output[id] = a + b;
}
