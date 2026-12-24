#include <metal_stdlib>
using namespace metal;

struct EvonHcArgs {
    int n_lo;
    int hc;
    int nt;
    float inv_hc;
};

struct EvonBaArgs {
    int h;
    int nt;
};

inline float evon_log1p_f32(float x) {
    return (fabs(x) < 1.0e-4f) ? (x - 0.5f * x * x) : log(1.0f + x);
}

// Fused HC lo_inject: scale(1/hc) + silu(lo) + 2*sigmoid(inject/hc) in planar contiguous layout.
[[host_name("kernel_evon_hc_lo_inject")]]
kernel void kernel_evon_hc_lo_inject(
        constant EvonHcArgs & args [[buffer(0)]],
        device const float * src0  [[buffer(1)]],
        device       float * dst   [[buffer(2)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tid   [[thread_index_in_threadgroup]]) {
    const int t = int(tgpig.x);
    if (t >= args.nt) {
        return;
    }
    const int stride = args.n_lo + args.hc;
    device const float * row    = src0 + size_t(t) * stride;
    device       float * lo_out = dst  + size_t(t) * args.n_lo;
    device       float * in_out = dst  + size_t(args.nt) * args.n_lo + size_t(t) * args.hc;

    for (int i = int(tid); i < stride; i += 256) {
        const float u = row[i] * args.inv_hc;
        if (i < args.n_lo) {
            lo_out[i] = u / (1.0f + exp(-u));
        } else {
            in_out[i - args.n_lo] = 2.0f / (1.0f + exp(-u));
        }
    }
}

// Fused DeltaNet beta/gate: beta=sigmoid(ba[0..H-1]), gate=softplus(ba[H..2H-1]+dt)*a.
[[host_name("kernel_evon_deltanet_ba")]]
kernel void kernel_evon_deltanet_ba(
        constant EvonBaArgs & args [[buffer(0)]],
        device const float * ba    [[buffer(1)]],
        device const float * dt    [[buffer(2)]],
        device const float * a     [[buffer(3)]],
        device       float * dst   [[buffer(4)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tid   [[thread_index_in_threadgroup]]) {
    const int t = int(tgpig.x);
    if (t >= args.nt) {
        return;
    }
    const int H = args.h;
    device const float * row = ba  + size_t(t) * (2 * H);
    device       float * b_o = dst + size_t(t) * H;
    device       float * g_o = dst + size_t(args.nt) * H + size_t(t) * H;

    for (int h = int(tid); h < H; h += 32) {
        b_o[h] = 1.0f / (1.0f + exp(-row[h]));
        const float x  = row[H + h] + dt[h];
        const float sp = select(evon_log1p_f32(precise::exp(x)), x, x > 20.0f);
        g_o[h] = sp * a[h];
    }
}
