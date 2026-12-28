// Standalone HMX FP16 GEMM numeric test (runs on device).
// Validates PACK_ACT / PACK_W / GEMM on several (M,N,K) multiples of 32.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include <AEEStdErr.h>
#include <remote.h>
#include <rpcmem.h>

#include "openhex_htp.h"
#include "openhex_htp_common.h"

static const char *URI =
    "file:///libopenhex-htp-v73.so?openhex_htp_skel_handle_invoke&_modver=1.0&_dom=cdsp&_session=0";

static int run_case(remote_handle64 h, uint32_t M, uint32_t N, uint32_t K) {
    const size_t act_bytes = (size_t) M * K * sizeof(float);
    const size_t act_t_bytes = (size_t) M * K * sizeof(__fp16);
    const size_t w32_bytes = (size_t) N * K * sizeof(float);
    const size_t wt_bytes = (size_t) N * K * sizeof(__fp16);
    const size_t out_bytes = (size_t) M * N * sizeof(float);
    const size_t total = 4096 + act_bytes + act_t_bytes + w32_bytes + wt_bytes + out_bytes;
    void *arena = rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, 0, (int) total);
    if (!arena) { printf("rpcmem_alloc failed\n"); return 1; }
    int fd = rpcmem_to_fd(arena);
    if (fastrpc_mmap(3, fd, arena, 0, total, FASTRPC_MAP_FD_DELAYED) != 0) {
        printf("fastrpc_mmap failed\n"); return 1;
    }
    uint64 dsp_va = 0;
    int err = openhex_htp_mmap(h, (uint32_t) fd, (uint64_t) total, &dsp_va);
    if (err != 0) { printf("htp_mmap=0x%x\n", err); return 1; }

    uint8_t *base = (uint8_t *) arena;
    float *act32 = (float *) (base + 4096);
    __fp16 *act_t = (__fp16 *) (base + 4096 + act_bytes);
    float *w32 = (float *) (base + 4096 + act_bytes + act_t_bytes);
    __fp16 *w_t = (__fp16 *) (base + 4096 + act_bytes + act_t_bytes + w32_bytes);
    float *out = (float *) (base + 4096 + act_bytes + act_t_bytes + w32_bytes + wt_bytes);

    float *A = (float *) malloc((size_t) M * K * sizeof(float));
    float *W = (float *) malloc((size_t) N * K * sizeof(float));
    for (uint32_t i = 0; i < M; ++i)
        for (uint32_t k = 0; k < K; ++k)
            A[(size_t) i * K + k] = (float) ((int) ((i * 7 + k * 3) % 11) - 5) * 0.25f;
    for (uint32_t n = 0; n < N; ++n)
        for (uint32_t k = 0; k < K; ++k)
            W[(size_t) n * K + k] = (float) ((int) ((n * 5 + k * 2) % 13) - 6) * 0.2f;

    memcpy(act32, A, act_bytes);
    memcpy(w32, W, w32_bytes);

    openhex_htp_desc_t d;

    // Pack weights: fp32 [N][K] -> fp16 tiles.
    memset(&d, 0, sizeof(d));
    d.op = OPENHEX_HTP_OP_HMX_PACK_W_F16;
    d.ptr[0] = dsp_va + (uint64_t) ((uint8_t *) w32 - base);
    d.ptr[1] = dsp_va + (uint64_t) ((uint8_t *) w_t - base);
    d.ptr_flags[0] = OPENHEX_HTP_PTR_HOST_IN;
    d.ptr_flags[1] = OPENHEX_HTP_PTR_OUT;
    d.attrs[0] = N; d.attrs[1] = K;
    memcpy(base, &d, sizeof(d));
    err = openhex_htp_execute(h, dsp_va);
    if (err) { printf("pack_w=0x%x\n", err); return 1; }

    // Pack activations: fp32 [M][K] -> fp16 tiles.
    memset(&d, 0, sizeof(d));
    d.op = OPENHEX_HTP_OP_HMX_PACK_ACT_F32;
    d.ptr[0] = dsp_va + (uint64_t) ((uint8_t *) act32 - base);
    d.ptr[1] = dsp_va + (uint64_t) ((uint8_t *) act_t - base);
    d.ptr_flags[0] = OPENHEX_HTP_PTR_HOST_IN;
    d.ptr_flags[1] = OPENHEX_HTP_PTR_OUT;
    d.attrs[0] = M; d.attrs[1] = K;
    memcpy(base, &d, sizeof(d));
    err = openhex_htp_execute(h, dsp_va);
    if (err) { printf("pack_act=0x%x\n", err); return 1; }

    memset(&d, 0, sizeof(d));
    d.op = OPENHEX_HTP_OP_HMX_GEMM_F16;
    d.ptr[0] = dsp_va + (uint64_t) ((uint8_t *) act_t - base);
    d.ptr[1] = dsp_va + (uint64_t) ((uint8_t *) w_t - base);
    d.ptr[3] = dsp_va + (uint64_t) ((uint8_t *) out - base);
    d.ptr_flags[0] = OPENHEX_HTP_PTR_WEIGHT;
    d.ptr_flags[1] = OPENHEX_HTP_PTR_WEIGHT;
    d.ptr_flags[3] = OPENHEX_HTP_PTR_OUT;
    d.attrs[0] = M; d.attrs[1] = N; d.attrs[2] = K;
    memcpy(base, &d, sizeof(d));
    err = openhex_htp_execute(h, dsp_va);
    if (err) { printf("gemm=0x%x\n", err); return 1; }

    float max_abs = 0, mean_abs = 0;
    for (uint32_t i = 0; i < M; ++i) {
        for (uint32_t n = 0; n < N; ++n) {
            float s = 0;
            for (uint32_t k = 0; k < K; ++k) s += A[(size_t) i * K + k] * W[(size_t) n * K + k];
            float e = fabsf(out[(size_t) i * N + n] - s);
            if (e > max_abs) max_abs = e;
            mean_abs += e;
        }
    }
    mean_abs /= (float) ((size_t) M * N);
    printf("GEMM %ux%ux%u: max_abs=%.6f mean_abs=%.6f %s\n",
           M, N, K, max_abs, mean_abs, (max_abs < 0.05f) ? "PASS" : "FAIL");
    int ok = max_abs < 0.05f;
    if (!ok) {
        for (int i = 0; i < 4; ++i) {
            int ii = i / 2, nn = i % 2;
            float s = 0;
            for (uint32_t k = 0; k < K; ++k) s += A[(size_t) ii * K + k] * W[(size_t) nn * K + k];
            printf("  [%d][%d] out=%.6f ref=%.6f diff=%.6f\n", ii, nn,
                   out[(size_t) ii * N + nn], s, out[(size_t) ii * N + nn] - s);
        }
    }

    openhex_htp_munmap(h, dsp_va, (uint64_t) total);
    fastrpc_munmap(3, fd, arena, total);
    rpcmem_free(arena);
    free(A); free(W);
    return ok ? 0 : 1;
}

int main(void) {
    struct remote_rpc_control_unsigned_module u;
    memset(&u, 0, sizeof(u));
    u.domain = 3; u.enable = 1;
    int se = remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, (void *) &u, sizeof(u));
    printf("unsigned_pd=0x%x\n", se);
    remote_handle64 h = 0;
    int err = openhex_htp_open(URI, &h);
    printf("open=0x%x\n", err);
    err = openhex_htp_start(h);
    printf("start=0x%x\n", err);
    if (err) return 1;

    int failures = 0;
    failures += run_case(h, 32, 32, 32);
    failures += run_case(h, 64, 64, 64);
    failures += run_case(h, 32, 96, 1024);
    failures += run_case(h, 128, 128, 128);
    openhex_htp_close(h);
    printf("RESULT: %s (%d failures)\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
