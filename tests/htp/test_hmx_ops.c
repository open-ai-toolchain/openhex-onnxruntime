// Device test for high-level HMX ops: PACK_W_F16 + GEMM_HMX_F16 (padded shapes)
// and PACK_ACT (conv weights) + CONV2D_HMX_F16 (1x1 and kxk).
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

static uint32_t c32(uint32_t v) { return (v + 31u) & ~31u; }

typedef struct {
    void *arena;
    int fd;
    uint64_t dsp_va;
    size_t total;
} Buf;

static int buf_alloc(remote_handle64 h, Buf *b, size_t total) {
    b->total = total;
    b->arena = rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, 0, (int) total);
    if (!b->arena) return -1;
    b->fd = rpcmem_to_fd(b->arena);
    if (fastrpc_mmap(3, b->fd, b->arena, 0, total, FASTRPC_MAP_FD_DELAYED) != 0) return -1;
    if (openhex_htp_mmap(h, (uint32_t) b->fd, (uint64_t) total, &b->dsp_va) != 0) return -1;
    return 0;
}
static void buf_free(remote_handle64 h, Buf *b) {
    if (b->arena) {
        openhex_htp_munmap(h, b->dsp_va, b->total);
        fastrpc_munmap(3, b->fd, b->arena, b->total);
        rpcmem_free(b->arena);
    }
}
static uint64_t dptr(const Buf *b, const void *p) {
    return b->dsp_va + (uint64_t) ((const uint8_t *) p - (const uint8_t *) b->arena);
}
static int exec(remote_handle64 h, Buf *b, openhex_htp_desc_t *d) {
    memcpy(b->arena, d, sizeof(*d));
    return openhex_htp_execute(h, b->dsp_va);
}

static int test_gemm(remote_handle64 h, uint32_t M, uint32_t N, uint32_t K) {
    const size_t wt_bytes = (size_t) c32(N) * c32(K) * 2;
    const size_t a_bytes = (size_t) M * K * 4;
    const size_t w_bytes = (size_t) N * K * 4;
    const size_t out_bytes = (size_t) M * N * 4;
    const size_t bias_bytes = (size_t) N * 4;
    uint8_t *mem = malloc(a_bytes + w_bytes + wt_bytes + out_bytes + bias_bytes);
    float *A = (float *) mem;
    float *W = (float *) (mem + a_bytes);
    float *out = (float *) (mem + a_bytes + w_bytes + wt_bytes);
    float *bias = (float *) ((uint8_t *) out + out_bytes);
    for (uint32_t i = 0; i < M * K; ++i) A[i] = (float) ((int) ((i * 7 + 3) % 11) - 5) * 0.25f;
    for (uint32_t i = 0; i < N * K; ++i) W[i] = (float) ((int) ((i * 5 + 1) % 13) - 6) * 0.2f;
    for (uint32_t i = 0; i < N; ++i) bias[i] = 0.1f * (float) ((int) (i % 7) - 3);

    Buf b;
    size_t total = 8192 + a_bytes + w_bytes + wt_bytes + out_bytes + bias_bytes;
    if (buf_alloc(h, &b, total) != 0) { printf("alloc fail\n"); return 1; }
    uint8_t *base = (uint8_t *) b.arena + 4096;
    float *dA = (float *) base;
    float *dW = (float *) (base + a_bytes);
    __fp16 *dWT = (__fp16 *) (base + a_bytes + w_bytes);
    float *dOut = (float *) (base + a_bytes + w_bytes + wt_bytes);
    float *dBias = (float *) (base + a_bytes + w_bytes + wt_bytes + out_bytes);
    memcpy(dA, A, a_bytes); memcpy(dW, W, w_bytes); memcpy(dBias, bias, bias_bytes);

    openhex_htp_desc_t d;
    memset(&d, 0, sizeof(d));
    d.op = OPENHEX_HTP_OP_HMX_PACK_W_F16;
    d.ptr[0] = dptr(&b, dW); d.ptr[1] = dptr(&b, dWT);
    d.ptr_flags[0] = OPENHEX_HTP_PTR_HOST_IN; d.ptr_flags[1] = OPENHEX_HTP_PTR_OUT;
    d.ptr_bytes[0] = w_bytes; d.ptr_bytes[1] = wt_bytes;
    d.attrs[0] = N; d.attrs[1] = K;
    int err = exec(h, &b, &d);
    if (err) { printf("GEMM %ux%ux%u pack_w=0x%x\n", M, N, K, err); buf_free(h, &b); free(mem); return 1; }

    memset(&d, 0, sizeof(d));
    d.op = OPENHEX_HTP_OP_GEMM_HMX_F16;
    d.ptr[0] = dptr(&b, dA); d.ptr[1] = dptr(&b, dWT); d.ptr[2] = dptr(&b, dBias); d.ptr[3] = dptr(&b, dOut);
    d.ptr_flags[0] = OPENHEX_HTP_PTR_HOST_IN; d.ptr_flags[1] = OPENHEX_HTP_PTR_WEIGHT;
    d.ptr_flags[2] = OPENHEX_HTP_PTR_HOST_IN; d.ptr_flags[3] = OPENHEX_HTP_PTR_OUT;
    d.ptr_bytes[0] = a_bytes; d.ptr_bytes[1] = wt_bytes; d.ptr_bytes[2] = bias_bytes; d.ptr_bytes[3] = out_bytes;
    d.attrs[0] = M; d.attrs[1] = N; d.attrs[2] = K;
    err = exec(h, &b, &d);
    if (err) { printf("GEMM %ux%ux%u exec=0x%x\n", M, N, K, err); buf_free(h, &b); free(mem); return 1; }

    float max_abs = 0.0f;
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t n = 0; n < N; ++n) {
            double s = bias[n];
            for (uint32_t k = 0; k < K; ++k) s += (double) A[(size_t) m * K + k] * W[(size_t) n * K + k];
            float e = fabsf(dOut[(size_t) m * N + n] - (float) s);
            if (e > max_abs) max_abs = e;
        }
    }
    int ok = max_abs < 0.02f;
    printf("GEMM %ux%ux%u max_abs=%.6f %s\n", M, N, K, max_abs, ok ? "PASS" : "FAIL");
    buf_free(h, &b);
    free(mem);
    return ok ? 0 : 1;
}

static int test_conv(remote_handle64 h, uint32_t Cin, uint32_t Cout, uint32_t H, uint32_t W,
                     uint32_t KH, uint32_t KW, uint32_t sh, uint32_t sw, uint32_t pad) {
    const uint32_t OH = (H + 2 * pad - KH) / sh + 1;
    const uint32_t OW = (W + 2 * pad - KW) / sw + 1;
    const uint32_t K = Cin * KH * KW;
    const size_t wt_bytes = (size_t) c32(Cout) * c32(K) * 2;
    const size_t x_bytes = (size_t) Cin * H * W * 4;
    const size_t w_bytes = (size_t) Cout * K * 4;
    const size_t b_bytes = (size_t) Cout * 4;
    const size_t o_bytes = (size_t) Cout * OH * OW * 4;
    uint8_t *mem = malloc(x_bytes + w_bytes + b_bytes + o_bytes);
    float *X = (float *) mem;
    float *Wt = (float *) (mem + x_bytes);
    float *Bi = (float *) (mem + x_bytes + w_bytes);
    float *Out = (float *) (mem + x_bytes + w_bytes + b_bytes);
    for (size_t i = 0; i < (size_t) Cin * H * W; ++i) X[i] = (float) ((int) ((i * 3 + 1) % 9) - 4) * 0.2f;
    for (size_t i = 0; i < (size_t) Cout * K; ++i) Wt[i] = (float) ((int) ((i * 5 + 2) % 11) - 5) * 0.15f;
    for (uint32_t i = 0; i < Cout; ++i) Bi[i] = 0.05f * (float) ((int) (i % 5) - 2);

    Buf b;
    size_t total = 8192 + x_bytes + w_bytes + wt_bytes + b_bytes + o_bytes;
    if (buf_alloc(h, &b, total) != 0) { printf("alloc fail\n"); return 1; }
    uint8_t *base = (uint8_t *) b.arena + 4096;
    float *dX = (float *) base;
    float *dW = (float *) (base + x_bytes);
    __fp16 *dWT = (__fp16 *) (base + x_bytes + w_bytes);
    float *dB = (float *) (base + x_bytes + w_bytes + wt_bytes);
    float *dO = (float *) (base + x_bytes + w_bytes + wt_bytes + b_bytes);
    memcpy(dX, X, x_bytes); memcpy(dW, Wt, w_bytes); memcpy(dB, Bi, b_bytes);

    openhex_htp_desc_t d;
    memset(&d, 0, sizeof(d));
    d.op = OPENHEX_HTP_OP_HMX_PACK_ACT_F32;
    d.ptr[0] = dptr(&b, dW); d.ptr[1] = dptr(&b, dWT);
    d.ptr_flags[0] = OPENHEX_HTP_PTR_HOST_IN; d.ptr_flags[1] = OPENHEX_HTP_PTR_OUT;
    d.ptr_bytes[0] = w_bytes; d.ptr_bytes[1] = wt_bytes;
    d.attrs[0] = Cout; d.attrs[1] = K;
    int err = exec(h, &b, &d);
    if (err) { printf("CONV %ux%u %ux%u pack=0x%x\n", Cin, Cout, KH, KW, err); buf_free(h, &b); free(mem); return 1; }

    memset(&d, 0, sizeof(d));
    d.op = OPENHEX_HTP_OP_CONV2D_HMX_F16;
    d.ndim = 4;
    d.idims[0] = 1; d.idims[1] = Cin; d.idims[2] = H; d.idims[3] = W;
    d.kdims[0] = Cout; d.kdims[1] = Cin; d.kdims[2] = KH; d.kdims[3] = KW;
    d.odims[0] = 1; d.odims[1] = Cout; d.odims[2] = OH; d.odims[3] = OW;
    d.attrs[0] = 1; d.attrs[1] = sh; d.attrs[2] = sw;
    d.attrs[3] = pad; d.attrs[4] = pad; d.attrs[5] = pad; d.attrs[6] = pad;
    d.attrs[7] = 1; d.attrs[8] = 1;
    d.ptr[0] = dptr(&b, dX); d.ptr[1] = dptr(&b, dWT);
    d.ptr[2] = dptr(&b, dB); d.ptr[3] = dptr(&b, dO);
    d.ptr_flags[0] = OPENHEX_HTP_PTR_HOST_IN; d.ptr_flags[1] = OPENHEX_HTP_PTR_WEIGHT;
    d.ptr_flags[2] = OPENHEX_HTP_PTR_HOST_IN; d.ptr_flags[3] = OPENHEX_HTP_PTR_OUT;
    d.ptr_bytes[0] = x_bytes; d.ptr_bytes[1] = wt_bytes; d.ptr_bytes[2] = b_bytes; d.ptr_bytes[3] = o_bytes;
    err = exec(h, &b, &d);
    if (err) { printf("CONV %ux%u %ux%u exec=0x%x\n", Cin, Cout, KH, KW, err); buf_free(h, &b); free(mem); return 1; }

    float max_abs = 0.0f;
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
                float e = fabsf(dO[((size_t) oc * OH + oh) * OW + ow] - (float) s);
                if (e > max_abs) max_abs = e;
            }
        }
    }
    int ok = max_abs < 0.02f;
    printf("CONV in%ux%ux%u oc%u k%ux%u s%u p%u -> %ux%u max_abs=%.6f %s\n",
           Cin, H, W, Cout, KH, KW, sh, pad, OH, OW, max_abs, ok ? "PASS" : "FAIL");
    if (!ok) {
        for (uint32_t oc = 0; oc < Cout; ++oc) {
            float em = 0.0f;
            for (uint32_t oh = 0; oh < OH; ++oh)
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
                    float e = fabsf(dO[((size_t) oc * OH + oh) * OW + ow] - (float) s);
                    if (e > em) em = e;
                }
            if (em > 0.02f) printf("  oc=%u maxerr=%.4f\n", oc, em);
        }
        int shown = 0;
        for (uint32_t oc = 0; oc < Cout && shown < 12; ++oc) {
            for (uint32_t oh = 0; oh < OH && shown < 12; ++oh) {
                for (uint32_t ow = 0; ow < OW && shown < 12; ++ow) {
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
                    float got = dO[((size_t) oc * OH + oh) * OW + ow];
                    if (fabsf(got - (float) s) > 0.02f) {
                        printf("  mismatch oc=%u oh=%u ow=%u got=%.4f ref=%.4f\n", oc, oh, ow, got, (float) s);
                        ++shown;
                    }
                }
            }
        }
    }
    buf_free(h, &b);
    free(mem);
    return ok ? 0 : 1;
}


static int test_dw(remote_handle64 h, uint32_t C, uint32_t H, uint32_t W,
                   uint32_t K, uint32_t stride, uint32_t pad) {
    const uint32_t OH = (H + 2 * pad - K) / stride + 1;
    const uint32_t OW = (W + 2 * pad - K) / stride + 1;
    const size_t x_bytes = (size_t) C * H * W * 4;
    const size_t w_bytes = (size_t) C * K * K * 4;
    const size_t b_bytes = (size_t) C * 4;
    const size_t o_bytes = (size_t) C * OH * OW * 4;
    uint8_t *mem = malloc(x_bytes + w_bytes + b_bytes + o_bytes);
    float *X = (float *) mem;
    float *Wt = (float *) (mem + x_bytes);
    float *Bi = (float *) (mem + x_bytes + w_bytes);
    float *Out = (float *) (mem + x_bytes + w_bytes + b_bytes);
    for (size_t i = 0; i < (size_t) C * H * W; ++i) X[i] = (float) ((int) ((i * 3 + 1) % 9) - 4) * 0.2f;
    for (size_t i = 0; i < (size_t) C * K * K; ++i) Wt[i] = (float) ((int) ((i * 5 + 2) % 11) - 5) * 0.15f;
    for (uint32_t i = 0; i < C; ++i) Bi[i] = 0.05f * (float) ((int) (i % 5) - 2);

    Buf b;
    size_t total = 8192 + x_bytes + w_bytes + b_bytes + o_bytes;
    if (buf_alloc(h, &b, total) != 0) { printf("alloc fail\n"); return 1; }
    uint8_t *base = (uint8_t *) b.arena + 4224;  // deliberately 64B-misaligned
    float *dX = (float *) base;
    float *dW = (float *) (base + x_bytes);
    float *dB = (float *) (base + x_bytes + w_bytes);
    float *dO = (float *) (base + x_bytes + w_bytes + b_bytes);
    memcpy(dX, X, x_bytes); memcpy(dW, Wt, w_bytes); memcpy(dB, Bi, b_bytes);

    openhex_htp_desc_t d;
    memset(&d, 0, sizeof(d));
    d.op = OPENHEX_HTP_OP_CONV2D_F32;
    d.ndim = 4;
    d.idims[0] = 1; d.idims[1] = C; d.idims[2] = H; d.idims[3] = W;
    d.kdims[0] = C; d.kdims[1] = 1; d.kdims[2] = K; d.kdims[3] = K;
    d.odims[0] = 1; d.odims[1] = C; d.odims[2] = OH; d.odims[3] = OW;
    d.attrs[0] = C; d.attrs[1] = stride; d.attrs[2] = stride;
    d.attrs[3] = pad; d.attrs[4] = pad; d.attrs[5] = pad; d.attrs[6] = pad;
    d.attrs[7] = 1; d.attrs[8] = 1;
    d.ptr[0] = dptr(&b, dX); d.ptr[1] = dptr(&b, dW);
    d.ptr[2] = dptr(&b, dB); d.ptr[3] = dptr(&b, dO);
    d.ptr_flags[0] = OPENHEX_HTP_PTR_HOST_IN; d.ptr_flags[1] = OPENHEX_HTP_PTR_WEIGHT;
    d.ptr_flags[2] = OPENHEX_HTP_PTR_HOST_IN; d.ptr_flags[3] = OPENHEX_HTP_PTR_OUT;
    d.ptr_bytes[0] = x_bytes; d.ptr_bytes[1] = w_bytes;
    d.ptr_bytes[2] = b_bytes; d.ptr_bytes[3] = o_bytes;
    int err = exec(h, &b, &d);
    if (err) { printf("DW C%u %ux%u k%u s%u exec=0x%x\n", C, H, W, K, stride, err); buf_free(h, &b); free(mem); return 1; }

    float max_abs = 0.0f;
    for (uint32_t c = 0; c < C; ++c) {
        for (uint32_t oh = 0; oh < OH; ++oh) {
            for (uint32_t ow = 0; ow < OW; ++ow) {
                double s = Bi[c];
                for (uint32_t kh = 0; kh < K; ++kh)
                    for (uint32_t kw = 0; kw < K; ++kw) {
                        int ih = (int) (oh * stride + kh) - (int) pad;
                        int iw = (int) (ow * stride + kw) - (int) pad;
                        if (ih >= 0 && ih < (int) H && iw >= 0 && iw < (int) W)
                            s += (double) X[((size_t) c * H + ih) * W + iw] *
                                 Wt[((size_t) c * K + kh) * K + kw];
                    }
                float e = fabsf(dO[((size_t) c * OH + oh) * OW + ow] - (float) s);
                if (e > max_abs) max_abs = e;
            }
        }
    }
    int ok = max_abs < 1e-4f;
    printf("DW C%u %ux%u k%u s%u p%u -> %ux%u max_abs=%.7f %s\n",
           C, H, W, K, stride, pad, OH, OW, max_abs, ok ? "PASS" : "FAIL");
    buf_free(h, &b);
    free(mem);
    return ok ? 0 : 1;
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
    failures += test_gemm(h, 32, 32, 32);
    failures += test_gemm(h, 1, 1000, 1280);
    failures += test_gemm(h, 5, 64, 25);
    failures += test_gemm(h, 32, 32, 1152);
    failures += test_gemm(h, 32, 32, 27);
    failures += test_conv(h, 32, 24, 7, 7, 1, 1, 1, 1, 0);
    failures += test_conv(h, 8, 16, 8, 8, 3, 3, 1, 1, 1);
    failures += test_conv(h, 8, 16, 15, 15, 3, 3, 2, 2, 1);
    failures += test_conv(h, 8, 16, 12, 12, 5, 5, 1, 1, 0);
    failures += test_conv(h, 64, 64, 14, 14, 1, 1, 1, 1, 0);
    failures += test_conv(h, 96, 144, 14, 14, 1, 1, 1, 1, 0);
    failures += test_conv(h, 32, 16, 112, 112, 1, 1, 1, 1, 0);
    failures += test_conv(h, 48, 64, 16, 16, 3, 3, 1, 1, 1);
    failures += test_conv(h, 64, 64, 15, 15, 3, 3, 2, 2, 1);
    failures += test_conv(h, 3, 32, 32, 32, 3, 3, 2, 2, 1);
    failures += test_conv(h, 3, 64, 32, 32, 3, 3, 2, 2, 1);
    failures += test_conv(h, 16, 96, 112, 112, 1, 1, 1, 1, 0);
    failures += test_conv(h, 64, 384, 56, 56, 1, 1, 1, 1, 0);
    failures += test_conv(h, 320, 1280, 7, 7, 1, 1, 1, 1, 0);
    failures += test_dw(h, 96, 112, 112, 3, 2, 1);
    failures += test_dw(h, 144, 56, 56, 3, 1, 1);
    failures += test_dw(h, 32, 28, 28, 3, 1, 1);
    failures += test_dw(h, 16, 14, 14, 3, 1, 1);
    failures += test_dw(h, 8, 7, 7, 3, 1, 1);
    failures += test_dw(h, 8, 15, 15, 3, 2, 1);
    failures += test_dw(h, 8, 12, 12, 5, 1, 2);
    openhex_htp_close(h);
    printf("RESULT: %s (%d failures)\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
