// Device numeric test for prototype W8A8 GEMM op (op 105).
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <AEEStdErr.h>
#include <remote.h>
#include <rpcmem.h>

#include "openhex_htp.h"
#include "openhex_htp_common.h"

static const char *URI =
    "file:///libopenhex-htp-v73.so?openhex_htp_skel_handle_invoke&_modver=1.0&_dom=cdsp&_session=0";

static int run_case(remote_handle64 h, uint32_t M, uint32_t N, uint32_t K) {
    const size_t a_bytes = (size_t) M * K * 4;
    const size_t b_bytes = (size_t) N * K * 4;
    const size_t bias_bytes = (size_t) N * 4;
    const size_t o_bytes = (size_t) M * N * 4;
    uint8_t *mem = malloc(a_bytes + b_bytes + bias_bytes + o_bytes);
    float *A = (float *) mem;
    float *B = (float *) (mem + a_bytes);
    float *Bi = (float *) (mem + a_bytes + b_bytes);
    for (size_t i = 0; i < (size_t) M * K; ++i) A[i] = (float) ((int) ((i * 7 + 3) % 11) - 5) * 0.25f;
    for (size_t i = 0; i < (size_t) N * K; ++i) B[i] = (float) ((int) ((i * 5 + 1) % 13) - 6) * 0.2f;
    for (uint32_t i = 0; i < N; ++i) Bi[i] = 0.1f * (float) ((int) (i % 7) - 3);

    size_t total = 8192 + a_bytes + b_bytes + bias_bytes + o_bytes;
    void *arena = rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, 0, (int) total);
    if (!arena) { printf("alloc fail\n"); return 1; }
    int fd = rpcmem_to_fd(arena);
    if (fastrpc_mmap(3, fd, arena, 0, total, FASTRPC_MAP_FD_DELAYED) != 0) return 1;
    uint64 dsp_va = 0;
    if (openhex_htp_mmap(h, (uint32_t) fd, (uint64_t) total, &dsp_va) != 0) return 1;
    uint8_t *base = (uint8_t *) arena + 4096;
    float *dA = (float *) base;
    float *dB = (float *) (base + a_bytes);
    float *dBias = (float *) (base + a_bytes + b_bytes);
    float *dO = (float *) (base + a_bytes + b_bytes + bias_bytes);
    memcpy(dA, A, a_bytes); memcpy(dB, B, b_bytes); memcpy(dBias, Bi, bias_bytes);

    openhex_htp_desc_t d;
    memset(&d, 0, sizeof(d));
    d.op = OPENHEX_HTP_OP_W8A8_GEMM_F32;
    d.attrs[0] = M; d.attrs[1] = N; d.attrs[2] = K;
    d.ptr[0] = dsp_va + (uint64_t) (a_bytes ? 4096 : 4096);
    d.ptr[1] = dsp_va + 4096 + a_bytes;
    d.ptr[2] = dsp_va + 4096 + a_bytes + b_bytes;
    d.ptr[3] = dsp_va + 4096 + a_bytes + b_bytes + bias_bytes;
    d.ptr_flags[0] = OPENHEX_HTP_PTR_HOST_IN; d.ptr_bytes[0] = a_bytes;
    d.ptr_flags[1] = OPENHEX_HTP_PTR_HOST_IN; d.ptr_bytes[1] = b_bytes;
    d.ptr_flags[2] = OPENHEX_HTP_PTR_HOST_IN; d.ptr_bytes[2] = bias_bytes;
    d.ptr_flags[3] = OPENHEX_HTP_PTR_OUT; d.ptr_bytes[3] = o_bytes;
    memcpy(arena, &d, sizeof(d));
    int err = openhex_htp_execute(h, dsp_va);
    if (err) { printf("W8A8 %ux%ux%u exec=0x%x\n", M, N, K, err); return 1; }

    double max_abs = 0, dot = 0, na = 0, nb = 0, mean_abs = 0;
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t n = 0; n < N; ++n) {
            double s = Bi[n];
            for (uint32_t k = 0; k < K; ++k) s += (double) A[(size_t) m * K + k] * B[(size_t) n * K + k];
            double got = dO[(size_t) m * N + n];
            double e = fabs(got - s);
            if (e > max_abs) max_abs = e;
            mean_abs += e;
            dot += got * s; na += got * got; nb += s * s;
        }
    }
    mean_abs /= (double) ((size_t) M * N);
    double cos = dot / (sqrt(na) * sqrt(nb) + 1e-30);
    int ok = cos > 0.999 && max_abs < 0.5;
    printf("W8A8 %ux%ux%u max_abs=%.5f mean_abs=%.5f cos=%.7f %s\n", M, N, K, max_abs, mean_abs, cos, ok ? "PASS" : "FAIL");
    if (!ok) {
        for (int i = 0; i < 4; ++i) {
            uint32_t m = i / 2, n = (i % 2) * 4;
            double s = Bi[n];
            for (uint32_t k = 0; k < K; ++k) s += (double) A[(size_t) m * K + k] * B[(size_t) n * K + k];
            printf("  [%u][%u] got=%.5f ref=%.5f\n", m, n, dO[(size_t) m * N + n], s);
        }
    }
    openhex_htp_munmap(h, dsp_va, (uint64_t) total);
    fastrpc_munmap(3, fd, arena, total);
    rpcmem_free(arena);
    free(mem);
    return ok ? 0 : 1;
}


static int run_conv(remote_handle64 h, uint32_t Cin, uint32_t Cout, uint32_t H, uint32_t W,
                    uint32_t KH, uint32_t KW, uint32_t sh, uint32_t sw, uint32_t pad) {
    const uint32_t OH = (H + 2 * pad - KH) / sh + 1;
    const uint32_t OW = (W + 2 * pad - KW) / sw + 1;
    const uint32_t K = Cin * KH * KW;
    const uint32_t n_kt = (K + 31) / 32;
    const uint32_t n_groups = (n_kt + 63) / 64;
    const uint32_t n_rt64 = (Cout + 63) / 64;
    const uint32_t mc_pad = n_rt64 * 64;
    const size_t wt_bytes = (size_t) n_rt64 * n_kt * 2048 + (size_t) n_groups * mc_pad * 4;
    const size_t x_bytes = (size_t) Cin * H * W * 4;
    const size_t w_bytes = (size_t) Cout * K * 4;
    const size_t b_bytes = (size_t) Cout * 4;
    const size_t o_bytes = (size_t) Cout * OH * OW * 4;
    uint8_t *mem = malloc(x_bytes + w_bytes + b_bytes + o_bytes);
    float *X = (float *) mem;
    float *Wt = (float *) (mem + x_bytes);
    float *Bi = (float *) (mem + x_bytes + w_bytes);
    for (size_t i = 0; i < (size_t) Cin * H * W; ++i) X[i] = (float) ((int) ((i * 3 + 1) % 9) - 4) * 0.2f;
    for (size_t i = 0; i < (size_t) Cout * K; ++i) Wt[i] = (float) ((int) ((i * 5 + 2) % 11) - 5) * 0.15f;
    for (uint32_t i = 0; i < Cout; ++i) Bi[i] = 0.05f * (float) ((int) (i % 5) - 2);

    size_t ox = 0, ow_off = (x_bytes + 255) & ~(size_t)255, owt_off, ob_off, oo_off;
    owt_off = (ow_off + w_bytes + 255) & ~(size_t)255;
    ob_off = (owt_off + wt_bytes + 255) & ~(size_t)255;
    oo_off = (ob_off + b_bytes + 255) & ~(size_t)255;
    size_t total = 4096 + oo_off + o_bytes + 256;
    (void) ox;
    void *arena = rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, 0, (int) total);
    if (!arena) return 1;
    int fd = rpcmem_to_fd(arena);
    if (fastrpc_mmap(3, fd, arena, 0, total, FASTRPC_MAP_FD_DELAYED) != 0) return 1;
    uint64 dsp_va = 0;
    if (openhex_htp_mmap(h, (uint32_t) fd, (uint64_t) total, &dsp_va) != 0) return 1;
    uint8_t *base = (uint8_t *) arena + 4096;
    float *dX = (float *) base;
    float *dW = (float *) (base + ow_off);
    uint8_t *dWT = (uint8_t *) (base + owt_off);
    float *dB = (float *) (base + ob_off);
    float *dO = (float *) (base + oo_off);
    memcpy(dX, X, x_bytes); memcpy(dW, Wt, w_bytes); memcpy(dB, Bi, b_bytes);

    openhex_htp_desc_t d;
    memset(&d, 0, sizeof(d));
    d.op = OPENHEX_HTP_OP_W8A8_PACK_CONV_W;
    d.attrs[0] = Cout; d.attrs[1] = K;
    d.ptr[0] = dsp_va + 4096 + ow_off; d.ptr[1] = dsp_va + 4096 + owt_off;
    d.ptr_bytes[0] = w_bytes; d.ptr_bytes[1] = wt_bytes;
    d.ptr_flags[0] = OPENHEX_HTP_PTR_HOST_IN; d.ptr_flags[1] = OPENHEX_HTP_PTR_OUT;
    memcpy(arena, &d, sizeof(d));
    int err = openhex_htp_execute(h, dsp_va);
    if (err) { printf("W8CONV pack=0x%x\n", err); return 1; }

    memset(&d, 0, sizeof(d));
    d.op = OPENHEX_HTP_OP_W8A8_CONV;
    d.ndim = 4;
    d.idims[0] = 1; d.idims[1] = Cin; d.idims[2] = H; d.idims[3] = W;
    d.kdims[0] = Cout; d.kdims[1] = Cin; d.kdims[2] = KH; d.kdims[3] = KW;
    d.odims[0] = 1; d.odims[1] = Cout; d.odims[2] = OH; d.odims[3] = OW;
    d.attrs[0] = 1; d.attrs[1] = sh; d.attrs[2] = sw;
    d.attrs[3] = pad; d.attrs[4] = pad; d.attrs[5] = pad; d.attrs[6] = pad;
    d.attrs[7] = 1; d.attrs[8] = 1;
    d.ptr[0] = dsp_va + 4096; d.ptr[1] = dsp_va + 4096 + owt_off;
    d.ptr[2] = dsp_va + 4096 + ob_off;
    d.ptr[3] = dsp_va + 4096 + oo_off;
    d.ptr_bytes[0] = x_bytes; d.ptr_bytes[1] = wt_bytes; d.ptr_bytes[2] = b_bytes; d.ptr_bytes[3] = o_bytes;
    d.ptr_flags[0] = OPENHEX_HTP_PTR_HOST_IN; d.ptr_flags[1] = OPENHEX_HTP_PTR_WEIGHT;
    d.ptr_flags[2] = OPENHEX_HTP_PTR_HOST_IN; d.ptr_flags[3] = OPENHEX_HTP_PTR_OUT;
    memcpy(arena, &d, sizeof(d));
    err = openhex_htp_execute(h, dsp_va);
    if (err) { printf("W8CONV exec=0x%x\n", err); return 1; }

    double max_abs = 0, dot = 0, na = 0, nb = 0;
    for (uint32_t oc = 0; oc < Cout; ++oc) {
        for (uint32_t oh = 0; oh < OH; ++oh) {
            for (uint32_t ow = 0; ow < OW; ++ow) {
                double s = Bi[oc];
                for (uint32_t ci = 0; ci < Cin; ++ci)
                    for (uint32_t kh = 0; kh < KH; ++kh)
                        for (uint32_t kw = 0; kw < KW; ++kw) {
                            int ih = (int) (oh * sh + kh) - (int) pad;
                            int iw = (int) (ow * sw + kw) - (int) pad;
                            if (ih >= 0 && ih < (int) H && iw >= 0 && iw < (int) W)
                                s += (double) X[((size_t) ci * H + ih) * W + iw] *
                                     Wt[((size_t) oc * Cin + ci) * KH * KW + kh * KW + kw];
                        }
                double got = dO[((size_t) oc * OH + oh) * OW + ow];
                double e = fabs(got - s);
                if (e > max_abs) max_abs = e;
                dot += got * s; na += got * got; nb += s * s;
            }
        }
    }
    double cos = dot / (sqrt(na) * sqrt(nb) + 1e-30);
    int ok = cos > 0.999 && max_abs < 0.5;
    printf("W8CONV in%ux%ux%u oc%u k%ux%u s%u p%u -> %ux%u max_abs=%.5f cos=%.7f %s\n",
           Cin, H, W, Cout, KH, KW, sh, pad, OH, OW, max_abs, cos, ok ? "PASS" : "FAIL");
    if (!ok) {
        for (int t = 0; t < 6; ++t) {
            uint32_t oc = 0, oh = 0, ow = t % OW;
            if (t >= 4) { oc = 1; }
            double s = Bi[oc];
            for (uint32_t ci = 0; ci < Cin; ++ci)
                for (uint32_t kh = 0; kh < KH; ++kh)
                    for (uint32_t kw = 0; kw < KW; ++kw) {
                        int ih = (int) (oh * sh + kh) - (int) pad;
                        int iw = (int) (ow * sw + kw) - (int) pad;
                        if (ih >= 0 && ih < (int) H && iw >= 0 && iw < (int) W)
                            s += (double) X[((size_t) ci * H + ih) * W + iw] *
                                 Wt[((size_t) oc * Cin + ci) * KH * KW + kh * KW + kw];
                    }
            printf("  oc=%u oh=%u ow=%u got=%.4f ref=%.4f\n", oc, oh, ow,
                   dO[((size_t) oc * OH + oh) * OW + ow], s);
        }
    }
    openhex_htp_munmap(h, dsp_va, (uint64_t) total);
    fastrpc_munmap(3, fd, arena, total);
    rpcmem_free(arena);
    free(mem);
    return ok ? 0 : 1;
}

static int run_conv4(remote_handle64 h, uint32_t Cin, uint32_t Cout, uint32_t H, uint32_t W,
                    uint32_t KH, uint32_t KW, uint32_t sh, uint32_t sw, uint32_t pad) {
    const uint32_t OH = (H + 2 * pad - KH) / sh + 1;
    const uint32_t OW = (W + 2 * pad - KW) / sw + 1;
    const uint32_t K = Cin * KH * KW;
    const uint32_t n_kt = (K + 31) / 32;
    const uint32_t n_groups = (n_kt + 63) / 64;
    const uint32_t n_rt64 = (Cout + 63) / 64;
    const uint32_t mc_pad = n_rt64 * 64;
    const size_t wt_bytes = (size_t) n_rt64 * n_kt * 1024 + (size_t) n_groups * mc_pad * 4;
    const size_t x_bytes = (size_t) Cin * H * W * 4;
    const size_t w_bytes = (size_t) Cout * K * 4;
    const size_t b_bytes = (size_t) Cout * 4;
    const size_t o_bytes = (size_t) Cout * OH * OW * 4;
    uint8_t *mem = malloc(x_bytes + w_bytes + b_bytes + o_bytes);
    float *X = (float *) mem;
    float *Wt = (float *) (mem + x_bytes);
    float *Bi = (float *) (mem + x_bytes + w_bytes);
    for (size_t i = 0; i < (size_t) Cin * H * W; ++i) X[i] = (float) ((int) ((i * 3 + 1) % 9) - 4) * 0.2f;
    for (size_t i = 0; i < (size_t) Cout * K; ++i) Wt[i] = (float) ((int) ((i * 5 + 2) % 11) - 5) * 0.15f;
    for (uint32_t i = 0; i < Cout; ++i) Bi[i] = 0.05f * (float) ((int) (i % 5) - 2);

    size_t ox = 0, ow_off = (x_bytes + 255) & ~(size_t)255, owt_off, ob_off, oo_off;
    owt_off = (ow_off + w_bytes + 255) & ~(size_t)255;
    ob_off = (owt_off + wt_bytes + 255) & ~(size_t)255;
    oo_off = (ob_off + b_bytes + 255) & ~(size_t)255;
    size_t total = 4096 + oo_off + o_bytes + 256;
    (void) ox;
    void *arena = rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, 0, (int) total);
    if (!arena) return 1;
    int fd = rpcmem_to_fd(arena);
    if (fastrpc_mmap(3, fd, arena, 0, total, FASTRPC_MAP_FD_DELAYED) != 0) return 1;
    uint64 dsp_va = 0;
    if (openhex_htp_mmap(h, (uint32_t) fd, (uint64_t) total, &dsp_va) != 0) return 1;
    uint8_t *base = (uint8_t *) arena + 4096;
    float *dX = (float *) base;
    float *dW = (float *) (base + ow_off);
    uint8_t *dWT = (uint8_t *) (base + owt_off);
    float *dB = (float *) (base + ob_off);
    float *dO = (float *) (base + oo_off);
    memcpy(dX, X, x_bytes); memcpy(dW, Wt, w_bytes); memcpy(dB, Bi, b_bytes);

    openhex_htp_desc_t d;
    memset(&d, 0, sizeof(d));
    d.op = OPENHEX_HTP_OP_W4A8_PACK_CONV_W;
    d.attrs[0] = Cout; d.attrs[1] = K;
    d.ptr[0] = dsp_va + 4096 + ow_off; d.ptr[1] = dsp_va + 4096 + owt_off;
    d.ptr_bytes[0] = w_bytes; d.ptr_bytes[1] = wt_bytes;
    d.ptr_flags[0] = OPENHEX_HTP_PTR_HOST_IN; d.ptr_flags[1] = OPENHEX_HTP_PTR_OUT;
    memcpy(arena, &d, sizeof(d));
    int err = openhex_htp_execute(h, dsp_va);
    if (err) { printf("W4CONV pack=0x%x\n", err); return 1; }

    memset(&d, 0, sizeof(d));
    d.op = OPENHEX_HTP_OP_W4A8_CONV;
    d.ndim = 4;
    d.idims[0] = 1; d.idims[1] = Cin; d.idims[2] = H; d.idims[3] = W;
    d.kdims[0] = Cout; d.kdims[1] = Cin; d.kdims[2] = KH; d.kdims[3] = KW;
    d.odims[0] = 1; d.odims[1] = Cout; d.odims[2] = OH; d.odims[3] = OW;
    d.attrs[0] = 1; d.attrs[1] = sh; d.attrs[2] = sw;
    d.attrs[3] = pad; d.attrs[4] = pad; d.attrs[5] = pad; d.attrs[6] = pad;
    d.attrs[7] = 1; d.attrs[8] = 1;
    d.ptr[0] = dsp_va + 4096; d.ptr[1] = dsp_va + 4096 + owt_off;
    d.ptr[2] = dsp_va + 4096 + ob_off;
    d.ptr[3] = dsp_va + 4096 + oo_off;
    d.ptr_bytes[0] = x_bytes; d.ptr_bytes[1] = wt_bytes; d.ptr_bytes[2] = b_bytes; d.ptr_bytes[3] = o_bytes;
    d.ptr_flags[0] = OPENHEX_HTP_PTR_HOST_IN; d.ptr_flags[1] = OPENHEX_HTP_PTR_WEIGHT;
    d.ptr_flags[2] = OPENHEX_HTP_PTR_HOST_IN; d.ptr_flags[3] = OPENHEX_HTP_PTR_OUT;
    memcpy(arena, &d, sizeof(d));
    err = openhex_htp_execute(h, dsp_va);
    if (err) { printf("W4CONV exec=0x%x\n", err); return 1; }

    double max_abs = 0, dot = 0, na = 0, nb = 0;
    for (uint32_t oc = 0; oc < Cout; ++oc) {
        for (uint32_t oh = 0; oh < OH; ++oh) {
            for (uint32_t ow = 0; ow < OW; ++ow) {
                double s = Bi[oc];
                for (uint32_t ci = 0; ci < Cin; ++ci)
                    for (uint32_t kh = 0; kh < KH; ++kh)
                        for (uint32_t kw = 0; kw < KW; ++kw) {
                            int ih = (int) (oh * sh + kh) - (int) pad;
                            int iw = (int) (ow * sw + kw) - (int) pad;
                            if (ih >= 0 && ih < (int) H && iw >= 0 && iw < (int) W)
                                s += (double) X[((size_t) ci * H + ih) * W + iw] *
                                     Wt[((size_t) oc * Cin + ci) * KH * KW + kh * KW + kw];
                        }
                double got = dO[((size_t) oc * OH + oh) * OW + ow];
                double e = fabs(got - s);
                if (e > max_abs) max_abs = e;
                dot += got * s; na += got * got; nb += s * s;
            }
        }
    }
    double cos = dot / (sqrt(na) * sqrt(nb) + 1e-30);
    int ok = cos > 0.98 && max_abs < 0.8;
    printf("W4CONV in%ux%ux%u oc%u k%ux%u s%u p%u -> %ux%u max_abs=%.5f cos=%.7f %s\n",
           Cin, H, W, Cout, KH, KW, sh, pad, OH, OW, max_abs, cos, ok ? "PASS" : "FAIL");
    if (!ok) {
        for (int t = 0; t < 6; ++t) {
            uint32_t oc = 0, oh = 0, ow = t % OW;
            if (t >= 4) { oc = 1; }
            double s = Bi[oc];
            for (uint32_t ci = 0; ci < Cin; ++ci)
                for (uint32_t kh = 0; kh < KH; ++kh)
                    for (uint32_t kw = 0; kw < KW; ++kw) {
                        int ih = (int) (oh * sh + kh) - (int) pad;
                        int iw = (int) (ow * sw + kw) - (int) pad;
                        if (ih >= 0 && ih < (int) H && iw >= 0 && iw < (int) W)
                            s += (double) X[((size_t) ci * H + ih) * W + iw] *
                                 Wt[((size_t) oc * Cin + ci) * KH * KW + kh * KW + kw];
                    }
            printf("  oc=%u oh=%u ow=%u got=%.4f ref=%.4f\n", oc, oh, ow,
                   dO[((size_t) oc * OH + oh) * OW + ow], s);
        }
    }
    openhex_htp_munmap(h, dsp_va, (uint64_t) total);
    fastrpc_munmap(3, fd, arena, total);
    rpcmem_free(arena);
    free(mem);
    return ok ? 0 : 1;
}


static int run_fixed(remote_handle64 h) {
    float A[1] = {-0.45f};
    float B[4] = {-0.6f, 0.0f, 0.6f, -0.6f};
    float Bi[4] = {-0.1f, -0.1f, 0.1f, 0.1f};
    const uint32_t M = 1, N = 4, K = 1;
    size_t total = 8192 + 4 + 16 + 16 + 16;
    void *arena = rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, 0, (int) total);
    int fd = rpcmem_to_fd(arena);
    fastrpc_mmap(3, fd, arena, 0, total, FASTRPC_MAP_FD_DELAYED);
    uint64 dsp_va = 0; openhex_htp_mmap(h, (uint32_t) fd, (uint64_t) total, &dsp_va);
    uint8_t *base = (uint8_t *) arena + 4096;
    float *dA = (float *) base, *dB = (float *) (base + 16), *dBi = (float *) (base + 32), *dO = (float *) (base + 48);
    memcpy(dA, A, 4); memcpy(dB, B, 16); memcpy(dBi, Bi, 16);
    openhex_htp_desc_t d; memset(&d, 0, sizeof(d));
    d.op = OPENHEX_HTP_OP_W8A8_GEMM_F32;
    d.attrs[0] = M; d.attrs[1] = N; d.attrs[2] = K;
    d.ptr[0] = dsp_va + 4096; d.ptr[1] = dsp_va + 4096 + 16; d.ptr[2] = dsp_va + 4096 + 32; d.ptr[3] = dsp_va + 4096 + 48;
    d.ptr_bytes[0] = 4; d.ptr_bytes[1] = 16; d.ptr_bytes[2] = 16; d.ptr_bytes[3] = 16;
    d.ptr_flags[0] = OPENHEX_HTP_PTR_HOST_IN; d.ptr_flags[1] = OPENHEX_HTP_PTR_HOST_IN;
    d.ptr_flags[2] = OPENHEX_HTP_PTR_HOST_IN; d.ptr_flags[3] = OPENHEX_HTP_PTR_OUT;
    memcpy(arena, &d, sizeof(d));
    int err = openhex_htp_execute(h, dsp_va);
    printf("FIXED op105 err=0x%x got: %.4f %.4f %.4f %.4f\n", err, dO[0], dO[1], dO[2], dO[3]);
    openhex_htp_munmap(h, dsp_va, (uint64_t) total);
    fastrpc_munmap(3, fd, arena, total); rpcmem_free(arena);
    return 0;
}


static int run_conv_dbg(remote_handle64 h, float wv, float x0, float x1, float bv) {
    const uint32_t Cin=1,Cout=1,H=2,W=2,K=1;
    size_t total=32768; void* arena=rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM,0,(int)total);
    int fd=rpcmem_to_fd(arena); fastrpc_mmap(3,fd,arena,0,total,FASTRPC_MAP_FD_DELAYED);
    uint64 dsp_va=0; openhex_htp_mmap(h,(uint32_t)fd,(uint64_t)total,&dsp_va);
    uint8_t* base=(uint8_t*)arena+4096;
    float* X=(float*)base; float* Wt=(float*)(base+64); uint8_t* WT=(uint8_t*)(base+128);
    float* Bi=(float*)(base+128+2048+256); float* O=(float*)(base+128+2048+256+64);
    X[0]=x0; X[1]=x1; X[2]=0.0f; X[3]=0.0f; Wt[0]=wv; Bi[0]=bv;
    openhex_htp_desc_t d; memset(&d,0,sizeof d);
    d.op=OPENHEX_HTP_OP_W8A8_PACK_CONV_W; d.attrs[0]=Cout; d.attrs[1]=K;
    d.ptr[0]=dsp_va+4096+64; d.ptr[1]=dsp_va+4096+128;
    d.ptr_bytes[0]=4; d.ptr_bytes[1]=2048+256;
    d.ptr_flags[0]=OPENHEX_HTP_PTR_HOST_IN; d.ptr_flags[1]=OPENHEX_HTP_PTR_OUT;
    memcpy(arena,&d,sizeof d); int err=openhex_htp_execute(h,dsp_va);
    if(err){printf("dbg pack=0x%x\n",err); return 1;}
    memset(&d,0,sizeof d); d.op=OPENHEX_HTP_OP_W8A8_CONV; d.ndim=4;
    d.idims[0]=1;d.idims[1]=Cin;d.idims[2]=H;d.idims[3]=W;
    d.kdims[0]=Cout;d.kdims[1]=Cin;d.kdims[2]=1;d.kdims[3]=1;
    d.odims[0]=1;d.odims[1]=Cout;d.odims[2]=2;d.odims[3]=2;
    d.attrs[0]=1;d.attrs[1]=1;d.attrs[2]=1;d.attrs[3]=0;d.attrs[4]=0;d.attrs[5]=0;d.attrs[6]=0;d.attrs[7]=1;d.attrs[8]=1;
    d.ptr[0]=dsp_va+4096; d.ptr[1]=dsp_va+4096+128; d.ptr[2]=dsp_va+4096+128+2048+256; d.ptr[3]=dsp_va+4096+128+2048+256+64;
    d.ptr_bytes[0]=16;d.ptr_bytes[1]=2048+256;d.ptr_bytes[2]=4;d.ptr_bytes[3]=16;
    d.ptr_flags[0]=OPENHEX_HTP_PTR_HOST_IN;d.ptr_flags[1]=OPENHEX_HTP_PTR_WEIGHT;
    d.ptr_flags[2]=OPENHEX_HTP_PTR_HOST_IN;d.ptr_flags[3]=OPENHEX_HTP_PTR_OUT;
    memcpy(arena,&d,sizeof d); err=openhex_htp_execute(h,dsp_va);
    printf("DBG w=%.3f x=[%.3f,%.3f] b=%.3f err=0x%x got=[%.5f,%.5f] exp=[%.5f,%.5f]\n",
           wv,x0,x1,bv,err,O[0],O[1],wv*x0+bv,wv*x1+bv);
    openhex_htp_munmap(h,dsp_va,(uint64_t)total); fastrpc_munmap(3,fd,arena,total); rpcmem_free(arena);
    return 0;
}

static int run_conv_dbg4(remote_handle64 h, float wv, float x0, float x1, float bv) {
    const uint32_t Cin=1,Cout=1,H=2,W=2,K=1;
    size_t total=32768; void* arena=rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM,0,(int)total);
    int fd=rpcmem_to_fd(arena); fastrpc_mmap(3,fd,arena,0,total,FASTRPC_MAP_FD_DELAYED);
    uint64 dsp_va=0; openhex_htp_mmap(h,(uint32_t)fd,(uint64_t)total,&dsp_va);
    uint8_t* base=(uint8_t*)arena+4096;
    float* X=(float*)base; float* Wt=(float*)(base+64); uint8_t* WT=(uint8_t*)(base+128);
    float* Bi=(float*)(base+128+1024+256); float* O=(float*)(base+128+1024+256+64);
    X[0]=x0; X[1]=x1; X[2]=0.0f; X[3]=0.0f; Wt[0]=wv; Bi[0]=bv;
    openhex_htp_desc_t d; memset(&d,0,sizeof d);
    d.op=OPENHEX_HTP_OP_W4A8_PACK_CONV_W; d.attrs[0]=Cout; d.attrs[1]=K;
    d.ptr[0]=dsp_va+4096+64; d.ptr[1]=dsp_va+4096+128;
    d.ptr_bytes[0]=4; d.ptr_bytes[1]=1024+256;
    d.ptr_flags[0]=OPENHEX_HTP_PTR_HOST_IN; d.ptr_flags[1]=OPENHEX_HTP_PTR_OUT;
    memcpy(arena,&d,sizeof d); int err=openhex_htp_execute(h,dsp_va);
    if(err){printf("dbg pack=0x%x\n",err); return 1;}
    memset(&d,0,sizeof d); d.op=OPENHEX_HTP_OP_W4A8_CONV; d.ndim=4;
    d.idims[0]=1;d.idims[1]=Cin;d.idims[2]=H;d.idims[3]=W;
    d.kdims[0]=Cout;d.kdims[1]=Cin;d.kdims[2]=1;d.kdims[3]=1;
    d.odims[0]=1;d.odims[1]=Cout;d.odims[2]=2;d.odims[3]=2;
    d.attrs[0]=1;d.attrs[1]=1;d.attrs[2]=1;d.attrs[3]=0;d.attrs[4]=0;d.attrs[5]=0;d.attrs[6]=0;d.attrs[7]=1;d.attrs[8]=1;
    d.ptr[0]=dsp_va+4096; d.ptr[1]=dsp_va+4096+128; d.ptr[2]=dsp_va+4096+128+1024+256; d.ptr[3]=dsp_va+4096+128+1024+256+64;
    d.ptr_bytes[0]=16;d.ptr_bytes[1]=1024+256;d.ptr_bytes[2]=4;d.ptr_bytes[3]=16;
    d.ptr_flags[0]=OPENHEX_HTP_PTR_HOST_IN;d.ptr_flags[1]=OPENHEX_HTP_PTR_WEIGHT;
    d.ptr_flags[2]=OPENHEX_HTP_PTR_HOST_IN;d.ptr_flags[3]=OPENHEX_HTP_PTR_OUT;
    memcpy(arena,&d,sizeof d); err=openhex_htp_execute(h,dsp_va);
    printf("DBG4 w=%.3f x=[%.3f,%.3f] b=%.3f err=0x%x got=[%.5f,%.5f] exp=[%.5f,%.5f]\n",
           wv,x0,x1,bv,err,O[0],O[1],wv*x0+bv,wv*x1+bv);
    openhex_htp_munmap(h,dsp_va,(uint64_t)total); fastrpc_munmap(3,fd,arena,total); rpcmem_free(arena);
    return 0;
}

int main(void) {
    struct remote_rpc_control_unsigned_module u;
    memset(&u, 0, sizeof(u));
    u.domain = 3; u.enable = 1;
    remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, (void *) &u, sizeof(u));
    remote_handle64 h = 0;
    if (openhex_htp_open(URI, &h) != 0) { printf("open fail\n"); return 1; }
    int err = openhex_htp_start(h);
    if (err) { printf("start=0x%x\n", err); return 1; }
    int failures = 0;
    run_fixed(h);
    run_conv_dbg(h, 1.0f, 1.0f, 2.0f, 0.0f);
    run_conv_dbg(h, -0.45f, -0.6f, 0.0f, -0.1f);
    run_conv_dbg(h, 0.5f, 1.0f, -0.5f, 0.25f);
    run_conv_dbg4(h, 1.0f, 1.0f, 2.0f, 0.0f);
    run_conv_dbg4(h, -0.45f, -0.6f, 0.0f, -0.1f);
    run_conv_dbg4(h, 0.5f, 1.0f, -0.5f, 0.25f);
    failures += run_case(h, 32, 32, 32);
    failures += run_case(h, 1, 64, 128);
    failures += run_case(h, 32, 96, 256);
    failures += run_case(h, 17, 40, 40);
    failures += run_case(h, 32, 64, 2304);
    failures += run_case(h, 1, 1000, 1280);
    failures += run_conv(h, 1, 1, 2, 2, 1, 1, 1, 1, 0);
    failures += run_conv(h, 2, 1, 2, 2, 1, 1, 1, 1, 0);
    failures += run_conv(h, 32, 24, 7, 7, 1, 1, 1, 1, 0);
    failures += run_conv(h, 8, 16, 8, 8, 3, 3, 1, 1, 1);
    failures += run_conv(h, 8, 16, 15, 15, 3, 3, 2, 2, 1);
    failures += run_conv(h, 8, 16, 12, 12, 5, 5, 1, 1, 0);
    failures += run_conv(h, 3, 32, 32, 32, 3, 3, 2, 2, 1);
    failures += run_conv(h, 64, 96, 14, 14, 1, 1, 1, 1, 0);
    failures += run_conv(h, 64, 144, 8, 8, 1, 1, 1, 1, 0);
    failures += run_conv(h, 32, 96, 14, 14, 3, 3, 1, 1, 1);
    failures += run_conv4(h, 32, 24, 7, 7, 1, 1, 1, 1, 0);
    failures += run_conv4(h, 8, 16, 8, 8, 3, 3, 1, 1, 1);
    failures += run_conv4(h, 8, 16, 15, 15, 3, 3, 2, 2, 1);
    failures += run_conv4(h, 3, 32, 32, 32, 3, 3, 2, 2, 1);
    openhex_htp_close(h);
    printf("RESULT: %s (%d failures)\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
