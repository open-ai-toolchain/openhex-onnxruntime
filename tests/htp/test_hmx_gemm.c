// Standalone HMX FP16 GEMM numeric test (runs on device).
// Validates openhex_hmx_pack_f32_weight_to_fp16_tiles + openhex_hmx_gemm_fp16.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include <AEEStdErr.h>
#include <remote.h>
#include <rpcmem.h>

#include "openhex_htp.h"
#include "openhex_htp_common.h"

#define M 32
#define N 32
#define K 32

static const char *URI =
    "file:///libopenhex-htp-v73.so?openhex_htp_skel_handle_invoke&_modver=1.0&_dom=cdsp&_session=0";

int main(void) {
    // 1. enable unsigned PD
    struct remote_rpc_control_unsigned_module u;
    memset(&u, 0, sizeof(u));
    u.domain = 3; u.enable = 1;
    int se = remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, (void *)&u, sizeof(u));
    printf("unsigned_pd=0x%x\n", se);

    // 2. open + start
    remote_handle64 h = 0;
    int err = openhex_htp_open(URI, &h);
    printf("open=0x%x h=%llu\n", err, (unsigned long long)h);
    err = openhex_htp_start(h);
    printf("start=0x%x\n", err);

    // 3. arena
    size_t act_bytes = (size_t)M * K * sizeof(__fp16);
    size_t w32_bytes = (size_t)N * K * sizeof(float);
    size_t wt_bytes  = (size_t)N * K * sizeof(__fp16);
    size_t scales_bytes = 256;
    size_t out_bytes = (size_t)M * N * sizeof(__fp16);
    size_t total = 4096 + act_bytes + w32_bytes + wt_bytes + scales_bytes + out_bytes;
    void *arena = rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, 0 /*uncached*/, (int)total);
    if (!arena) { printf("rpcmem_alloc failed\n"); return 1; }
    int fd = rpcmem_to_fd(arena);
    int ferr = fastrpc_mmap(3, fd, arena, 0, total, FASTRPC_MAP_FD_DELAYED);
    printf("fastrpc_mmap=0x%x\n", ferr);
    uint64 dsp_va = 0;
    err = openhex_htp_mmap(h, (uint32_t)fd, (uint64_t)total, &dsp_va);
    printf("htp_mmap=0x%x va=0x%llx\n", err, (unsigned long long)dsp_va);

    uint8_t *base = (uint8_t *)arena;
    // offsets (keep 4096 for desc)
    __fp16 *act_t = (__fp16 *)(base + 4096);
    float  *w32   = (float *)(base + 4096 + act_bytes);
    __fp16 *w_t   = (__fp16 *)(base + 4096 + act_bytes + w32_bytes);
    __fp16 *scales= (__fp16 *)(base + 4096 + act_bytes + w32_bytes + wt_bytes);
    float  *out32 = (float *)(base + 4096 + act_bytes + w32_bytes + wt_bytes + scales_bytes);

    // fill A[M][K], W[N][K] (transB=1 weight), deterministic
    float A[M][K], W[N][K];
    for (int i = 0; i < M; ++i)
        for (int k = 0; k < K; ++k) A[i][k] = (float)((i * 7 + k * 3) % 11 - 5) * 0.25f;
    for (int n = 0; n < N; ++n)
        for (int k = 0; k < K; ++k) W[n][k] = (float)((n * 5 + k * 2) % 13 - 6) * 0.2f;

    // pack activation on host (row-major 32x32 blocks = direct fp16)
    for (int i = 0; i < M; ++i)
        for (int k = 0; k < K; ++k) act_t[i * K + k] = (__fp16)A[i][k];

    // host reference Y = A x W^T (no bias)
    float ref[M][N];
    for (int i = 0; i < M; ++i)
        for (int n = 0; n < N; ++n) {
            float s = 0;
            for (int k = 0; k < K; ++k) s += A[i][k] * W[n][k];
            ref[i][n] = s;
        }

    memcpy(w32, W, sizeof(W));
    memset(scales, 0, scales_bytes);  // bias = 0

    openhex_htp_desc_t d;
    // PACK_W
    memset(&d, 0, sizeof(d));
    d.op = OPENHEX_HTP_OP_HMX_PACK_W_F16;
    d.ptr[0] = dsp_va + (uint64_t)((uint8_t*)w32 - base);
    d.ptr[1] = dsp_va + (uint64_t)((uint8_t*)w_t - base);
    d.attrs[0] = N; d.attrs[1] = K;
    memcpy(base, &d, sizeof(d));
    err = openhex_htp_execute(h, dsp_va);
    printf("pack_w=0x%x\n", err);

    // GEMM
    memset(&d, 0, sizeof(d));
    d.op = OPENHEX_HTP_OP_HMX_GEMM_F16;
    d.ptr[0] = dsp_va + (uint64_t)((uint8_t*)act_t - base);
    d.ptr[1] = dsp_va + (uint64_t)((uint8_t*)w_t - base);
    d.ptr[2] = dsp_va + (uint64_t)((uint8_t*)scales - base);
    d.ptr[3] = dsp_va + (uint64_t)((uint8_t*)out32 - base);
    d.attrs[0] = M; d.attrs[1] = N; d.attrs[2] = K;
    memcpy(base, &d, sizeof(d));
    err = openhex_htp_execute(h, dsp_va);
    printf("gemm=0x%x\n", err);

    // compare (out32 currently holds fp16 tiles; reinterpret)
    __fp16 *out_t = (__fp16 *)out32;
    float max_abs = 0, sum = 0; int cnt = 0;
    for (int i = 0; i < M; ++i) {
        for (int n = 0; n < N; ++n) {
            float got = (float)out_t[i * N + n];
            float e = fabsf(got - ref[i][n]);
            if (e > max_abs) max_abs = e;
            sum += e; cnt++;
        }
    }
    printf("GEMM check: max_abs=%.6f mean_abs=%.6f\n", max_abs, sum / cnt);
    printf("ref[0][0]=%.4f out[0][0]=%.4f\n", ref[0][0], (float)out_t[0]);

    openhex_htp_munmap(h, dsp_va, (uint64_t)total);
    fastrpc_munmap(3, fd, arena, total);
    rpcmem_free(arena);
    openhex_htp_close(h);
    printf("EXIT max_abs=%.6f %s\n", max_abs, (max_abs < 0.01f) ? "PASS" : "FAIL");
    return (max_abs < 0.01f) ? 0 : 1;
}
