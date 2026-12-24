#include <metal_stdlib>
using namespace metal;

struct EvonSelvecArgs {
    int n_top_pool;
    int kpool;
    int n_tail;
    int n_sel_padded;
    int n_kv;
    int n_pool;
};

// Velox SelectionVector late-materialization kernel for QSA sparse attention.
// Produces a compact I32 index vector padded with -1 instead of a 128 MiB F16 dense mask at 64K.
[[host_name("kernel_evon_qsa_selvec")]]
kernel void kernel_evon_qsa_selvec(
        constant EvonSelvecArgs & args [[buffer(0)]],
        device const int   * top_k       [[buffer(1)]],
        device const float * pool_scores [[buffer(2)]],
        device const int   * pool_idxs   [[buffer(3)]],
        device const int   * tail_idxs   [[buffer(4)]],
        device       int   * out_sel     [[buffer(5)]],
        uint tid [[thread_position_in_grid]]) {
    const int slot = int(tid);
    if (slot >= args.n_sel_padded) {
        return;
    }
    const int n_pool_slots = args.n_top_pool * args.kpool;
    if (slot < n_pool_slots) {
        const int p_pos = slot / args.kpool;
        const int k_off = slot % args.kpool;
        const int pid   = top_k[p_pos];
        if (pid >= 0 && pid < args.n_pool) {
            const float sc = pool_scores[pid];
            if (isfinite(sc) && sc >= 0.0f) {
                const int idx = pool_idxs[pid * args.kpool + k_off];
                out_sel[slot] = (idx >= 0 && idx < args.n_kv) ? idx : -1;
                return;
            }
        }
        out_sel[slot] = -1;
        return;
    }
    const int t_pos = slot - n_pool_slots;
    if (t_pos < args.n_tail) {
        const int idx = tail_idxs[t_pos];
        out_sel[slot] = (idx >= 0 && idx < args.n_kv) ? idx : -1;
        return;
    }
    out_sel[slot] = -1;
}
