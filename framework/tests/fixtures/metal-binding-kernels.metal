// SPDX-License-Identifier: MIT
#include <metal_stdlib>
using namespace metal;

kernel void fixture_first(device uint *out [[buffer(0)]],
                          const device uint *a [[buffer(1)]],
                          const device uint *b [[buffer(2)]],
                          const device uint *c [[buffer(3)]],
                          const device uint *d [[buffer(4)]],
                          const device uint *e [[buffer(5)]]) {
    out[0] = a[0] + b[0] + c[0] + d[0] + e[0];
}

kernel void fixture_overwrite(device uint *out [[buffer(0)]],
                              const device uint *a [[buffer(1)]],
                              const device uint *b [[buffer(2)]]) {
    out[0] = a[0] + b[0];
}

kernel void fixture_offset(device uint *out [[buffer(0)]],
                           const device uint *a [[buffer(1)]],
                           const device uint *b [[buffer(2)]]) {
    out[0] = a[0] * b[0];
}

constant uint specialization [[function_constant(0)]];
constant bool enabled [[function_constant(1)]];

kernel void fixture_inline(device uint *out [[buffer(0)]],
                           const device uint *a [[buffer(1)]],
                           constant uint &b [[buffer(2)]]) {
    out[0] = a[0] + b + specialization + (enabled ? 1000 : 0);
}

kernel void fixture_inline_reused(device uint *out [[buffer(0)]],
                                  const device uint *a [[buffer(1)]],
                                  constant uint &b [[buffer(2)]]) {
    out[0] = a[0] + b + specialization + (enabled ? 2000 : 0);
}

kernel void fixture_retired(device uint *out [[buffer(0)]]) {
    out[0] = 71;
}

kernel void fixture_replacement(device uint *out [[buffer(0)]]) {
    out[0] = 72;
}

kernel void fixture_unhooked(device uint *out [[buffer(0)]],
                             threadgroup volatile uint *scratch [[threadgroup(0)]]) {
    scratch[0] = 22;
    out[0] = scratch[0];
}


kernel void fixture_constant_seed(device uint *out [[buffer(0)]]) {
    out[0] = enabled ? 1 : 0;
}

kernel void fixture_constants_fresh(device uint *out [[buffer(0)]]) {
    out[0] = specialization;
}
