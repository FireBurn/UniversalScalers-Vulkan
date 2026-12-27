/*
 * Copyright (C) 2026 Q2RTX contributors
 * SPDX-License-Identifier: MIT
 *
 * capture.exe FRAMES_DIR OUT_DIR W H RW RH FRAMES CAPTURE_FRAME: feeds stored frames to Intel's libxess_fg.dll and records
 * what it does.
 */
#include "trace.h"
#define XEFG_STATIC
#include "xell/xell.h"
#include "xess_fg/xefg_swapchain.h"
#include "xess_fg/xefg_swapchain_d3d12.h"
static void logcb(const char *m, xefg_swapchain_logging_level_t l, void *u) {
    (void)u;
    printf("[%d] %s\n", l, m);
    fflush(stdout);
    LOG("log %s", m);
}
static LRESULT CALLBACK wp(HWND h, UINT m, WPARAM w, LPARAM l) {
    return DefWindowProcA(h, m, w, l);
}
#define CK(x)                                                                                                          \
    do {                                                                                                               \
        long r_ = (long)(x);                                                                                           \
        if (r_ < 0) {                                                                                                  \
            printf("%s:%d %s = %ld (0x%lx)\n", __FILE__, __LINE__, #x, r_, r_);                                        \
            fflush(stdout);                                                                                            \
            exit(1);                                                                                                   \
        }                                                                                                              \
    } while (0)
static ID3D12Fence *F;
static UINT64 fv;
static HANDLE ev;
static void idle(void) {
    ID3D12CommandQueue_Signal(Q, F, ++fv);
    if (ID3D12Fence_GetCompletedValue(F) < fv) {
        ID3D12Fence_SetEventOnCompletion(F, fv, ev);
        WaitForSingleObject(ev, 10000);
    }
}
static void *rd(const char *d, int n, const char *s, size_t want) {
    char f[500];
    snprintf(f, 500, "%s/frame%d-%s", d, n, s);
    FILE *i = fopen(f, "rb");
    if (!i) {
        printf("no %s\n", f);
        exit(1);
    }
    void *p = malloc(want);
    if (fread(p, 1, want, i) != want) {
        printf("short %s\n", f);
        exit(1);
    }
    fclose(i);
    return p;
}
static ID3D12Resource *tex(int w, int h, DXGI_FORMAT f) {
    D3D12_HEAP_PROPERTIES hp = {D3D12_HEAP_TYPE_DEFAULT};
    D3D12_RESOURCE_DESC r = {D3D12_RESOURCE_DIMENSION_TEXTURE2D,        0, w, h, 1, 1, f, {1, 0}, 0,
                             D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS};
    ID3D12Resource *o;
    CK(ID3D12Device_CreateCommittedResource(D, &hp, 0, &r, D3D12_RESOURCE_STATE_COPY_DEST, 0, &IID_ID3D12Resource,
                                            (void **)&o));
    return o;
}
static void bar(ID3D12GraphicsCommandList *l, ID3D12Resource *r, int a, int b) {
    D3D12_RESOURCE_BARRIER x;
    memset(&x, 0, sizeof x);
    x.Transition.pResource = r;
    x.Transition.Subresource = 0xffffffff;
    x.Transition.StateBefore = a;
    x.Transition.StateAfter = b;
    ID3D12GraphicsCommandList_ResourceBarrier(l, 1, &x);
}
int main(int c, char **v) {
    if (c < 9)
        return 2;
    const char *in = v[1], *out = v[2];
    int W = atoi(v[3]), Hh = atoi(v[4]), RW = atoi(v[5]), RH = atoi(v[6]), N = atoi(v[7]), K = atoi(v[8]);
    WNDCLASSA wc = {0};
    wc.lpfnWndProc = wp;
    wc.lpszClassName = "x";
    wc.hInstance = GetModuleHandleA(0);
    RegisterClassA(&wc);
    HWND w = CreateWindowA("x", "xefg", WS_POPUP | WS_VISIBLE, 0, 0, W, Hh, 0, 0, wc.hInstance, 0);
    ShowWindow(w, SW_SHOW);
    IDXGIFactory4 *fa;
    CK(CreateDXGIFactory2(0, &IID_IDXGIFactory4, (void **)&fa));
    IDXGIAdapter1 *ad;
    CK(IDXGIFactory4_EnumAdapters1(fa, 0, &ad));
    ID3D12Device *d;
    CK(D3D12CreateDevice((IUnknown *)ad, D3D_FEATURE_LEVEL_12_0, &IID_ID3D12Device, (void **)&d));
    D3D12_COMMAND_QUEUE_DESC qd = {0};
    ID3D12CommandQueue *q;
    CK(ID3D12Device_CreateCommandQueue(d, &qd, &IID_ID3D12CommandQueue, (void **)&q));
    CK(ID3D12Device_CreateFence(d, 0, 0, &IID_ID3D12Fence, (void **)&F));
    ev = CreateEventA(0, 0, 0, 0);
    traceInit(out, d, q);
    HMODULE xl = LoadLibraryA("libxell.dll"), xf = LoadLibraryA("libxess_fg.dll");
    if (!xl || !xf) {
        printf("dll %p %p\n", (void *)xl, (void *)xf);
        return 1;
    }
#define G(m, n)                                                                                                        \
    __typeof__(&n) p_##n = (void *)GetProcAddress(m, #n);                                                              \
    if (!p_##n) {                                                                                                      \
        printf("no %s\n", #n);                                                                                         \
        return 1;                                                                                                      \
    }
    xell_result_t (*mk)(ID3D12Device *, xell_context_handle_t *) = (void *)GetProcAddress(xl, "xellD3D12CreateContext");
    G(xl, xellSetSleepMode)
    G(xl, xellAddMarkerData) G(xl, xellSleep) G(xf, xefgSwapChainD3D12CreateContext)
        G(xf, xefgSwapChainSetLoggingCallback) G(xf, xefgSwapChainSetLatencyReduction)
            G(xf, xefgSwapChainD3D12InitFromSwapChainDesc) G(xf, xefgSwapChainD3D12GetSwapChainPtr)
                G(xf, xefgSwapChainSetEnabled) G(xf, xefgSwapChainD3D12TagFrameResource)
                    G(xf, xefgSwapChainTagFrameConstants) G(xf, xefgSwapChainSetPresentId)
                        G(xf, xefgSwapChainGetLastPresentStatus) G(xf, xefgSwapChainSetSceneChangeThreshold)
                            G(xf, xefgSwapChainSetNumInterpolatedFrames) xell_context_handle_t xc;
    CK(mk(d, &xc));
    xefg_swapchain_handle_t x;
    CK(p_xefgSwapChainD3D12CreateContext(d, &x));
    p_xefgSwapChainSetLoggingCallback(x, 0, logcb, 0);
    CK(p_xefgSwapChainSetLatencyReduction(x, xc));
    DXGI_FORMAT fm = getenv("HDR10") ? DXGI_FORMAT_R10G10B10A2_UNORM : DXGI_FORMAT_R8G8B8A8_UNORM;
    DXGI_SWAP_CHAIN_DESC1 sd = {W,
                                Hh,
                                fm,
                                0,
                                {1, 0},
                                DXGI_USAGE_RENDER_TARGET_OUTPUT,
                                3,
                                0,
                                DXGI_SWAP_EFFECT_FLIP_DISCARD,
                                0,
                                DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING};
    xefg_swapchain_d3d12_init_params_t ip;
    memset(&ip, 0, sizeof ip);
    ip.maxInterpolatedFrames = getenv("GEN") ? atoi(getenv("GEN")) : 1;
    ip.initFlags = getenv("FLAGS") ? atoi(getenv("FLAGS")) : 0;
    ip.uiMode = XEFG_SWAPCHAIN_UI_MODE_NONE;
    CK(p_xefgSwapChainD3D12InitFromSwapChainDesc(x, w, &sd, 0, q, (IDXGIFactory2 *)fa, &ip));
    IDXGISwapChain4 *sc;
    CK(p_xefgSwapChainD3D12GetSwapChainPtr(x, &IID_IDXGISwapChain4, (void **)&sc));
    xell_sleep_params_t sp;
    memset(&sp, 0, sizeof sp);
    sp.bLowLatencyMode = 1;
    CK(p_xellSetSleepMode(xc, &sp));
    CK(p_xefgSwapChainSetEnabled(x, 1));
    ID3D12Resource *mv = tex(RW, RH, DXGI_FORMAT_R32G32_FLOAT), *dp = tex(RW, RH, DXGI_FORMAT_R32_FLOAT);
    D3D12_HEAP_PROPERTIES hp = {D3D12_HEAP_TYPE_UPLOAD};
    D3D12_RESOURCE_DESC ud = {D3D12_RESOURCE_DIMENSION_BUFFER, 0, 256 << 20, 1, 1, 1, 0, {1, 0},
                              D3D12_TEXTURE_LAYOUT_ROW_MAJOR,  0};
    ID3D12Resource *up;
    CK(ID3D12Device_CreateCommittedResource(d, &hp, 0, &ud, D3D12_RESOURCE_STATE_GENERIC_READ, 0, &IID_ID3D12Resource,
                                            (void **)&up));
    char *m;
    CK(ID3D12Resource_Map(up, 0, 0, (void **)&m));
    ID3D12CommandAllocator *a;
    ID3D12GraphicsCommandList *l;
    CK(ID3D12Device_CreateCommandAllocator(d, 0, &IID_ID3D12CommandAllocator, (void **)&a));
    CK(ID3D12Device_CreateCommandList(d, 0, 0, a, 0, &IID_ID3D12GraphicsCommandList, (void **)&l));
    ID3D12GraphicsCommandList_Close(l);
    for (int i = 0; i < N; i++) {
        MSG g;
        while (PeekMessageA(&g, 0, 0, 0, PM_REMOVE))
            DispatchMessageA(&g);
        p_xellSleep(xc, i + 1);
        p_xellAddMarkerData(xc, i + 1, 0);
        p_xellAddMarkerData(xc, i + 1, 1);
        p_xellAddMarkerData(xc, i + 1, 2);
        uint32_t *col = rd(in, i, "color.rgba8", (size_t)W * Hh * 4);
        char *mo = rd(in, i, "motion.rg32f", (size_t)RW * RH * 8), *de = rd(in, i, "depth.r32f", (size_t)RW * RH * 4);
        int cp = (W * 4 + 255) & ~255, mp = (RW * 8 + 255) & ~255, dpp = (RW * 4 + 255) & ~255;
        size_t o1 = ((size_t)cp * Hh + 511) & ~511, o2 = (o1 + (size_t)mp * RH + 511) & ~511;
        for (int y = 0; y < Hh; y++)
            memcpy(m + (size_t)y * cp, col + (size_t)y * W, W * 4);
        for (int y = 0; y < RH; y++) {
            memcpy(m + o1 + (size_t)y * mp, mo + (size_t)y * RW * 8, RW * 8);
            memcpy(m + o2 + (size_t)y * dpp, de + (size_t)y * RW * 4, RW * 4);
        }
        free(col);
        free(mo);
        free(de);
        capture = 0;
        ID3D12CommandAllocator_Reset(a);
        ID3D12GraphicsCommandList_Reset(l, a, 0);
        if (i) {
            bar(l, mv, 0x40, 0x400);
            bar(l, dp, 0x40, 0x400);
        }
        ID3D12Resource *bb;
        UINT bi = IDXGISwapChain4_GetCurrentBackBufferIndex(sc);
        CK(IDXGISwapChain4_GetBuffer(sc, bi, &IID_ID3D12Resource, (void **)&bb));
        if (!res(bb)) {
            addRes(bb, D3D12_HEAP_TYPE_DEFAULT, 0, 0);
            LOG("backbuffer %u", bi);
        }
        D3D12_TEXTURE_COPY_LOCATION s = {up, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT}, t = {0};
        s.PlacedFootprint = (D3D12_PLACED_SUBRESOURCE_FOOTPRINT){0, {fm, W, Hh, 1, cp}};
        t.pResource = bb;
        bar(l, bb, 0, 0x400);
        ID3D12GraphicsCommandList_CopyTextureRegion(l, &t, 0, 0, 0, &s, 0);
        bar(l, bb, 0x400, 0);
        s.PlacedFootprint = (D3D12_PLACED_SUBRESOURCE_FOOTPRINT){o1, {DXGI_FORMAT_R32G32_FLOAT, RW, RH, 1, mp}};
        t.pResource = mv;
        ID3D12GraphicsCommandList_CopyTextureRegion(l, &t, 0, 0, 0, &s, 0);
        s.PlacedFootprint = (D3D12_PLACED_SUBRESOURCE_FOOTPRINT){o2, {DXGI_FORMAT_R32_FLOAT, RW, RH, 1, dpp}};
        t.pResource = dp;
        ID3D12GraphicsCommandList_CopyTextureRegion(l, &t, 0, 0, 0, &s, 0);
        bar(l, mv, 0x400, 0x40);
        bar(l, dp, 0x400, 0x40);
        CK(ID3D12GraphicsCommandList_Close(l));
        ID3D12CommandList *ls = (ID3D12CommandList *)l;
        ID3D12CommandQueue_ExecuteCommandLists(q, 1, &ls);
        idle();
        xefg_swapchain_d3d12_resource_data_t r;
        memset(&r, 0, sizeof r);
        r.resourceSize.x = RW;
        r.resourceSize.y = RH;
        r.incomingState = 0x40;
        r.type = XEFG_SWAPCHAIN_RES_MOTION_VECTOR;
        r.pResource = mv;
        CK(p_xefgSwapChainD3D12TagFrameResource(x, 0, i + 1, &r));
        r.type = XEFG_SWAPCHAIN_RES_DEPTH;
        r.pResource = dp;
        CK(p_xefgSwapChainD3D12TagFrameResource(x, 0, i + 1, &r));
        xefg_swapchain_frame_constant_data_t k;
        memset(&k, 0, sizeof k);
        for (int j = 0; j < 4; j++)
            k.viewMatrix[j * 5] = 1;
        float nr = 0.1f, fr = 100.0f, e = getenv("COT") ? atof(getenv("COT")) : 1.732f;
        k.projectionMatrix[0] = e * Hh / W;
        k.projectionMatrix[5] = e;
        k.projectionMatrix[10] = fr / (fr - nr);
        k.projectionMatrix[11] = 1;
        k.projectionMatrix[14] = -nr * fr / (fr - nr);
        k.motionVectorScaleX = k.motionVectorScaleY = 1;
        k.frameRenderTime = 16.6f;
        k.resetHistory = i == 0;
        CK(p_xefgSwapChainTagFrameConstants(x, i + 1, &k));
        p_xellAddMarkerData(xc, i + 1, 3);
        p_xellAddMarkerData(xc, i + 1, 4);
        CK(p_xefgSwapChainSetPresentId(x, i + 1));
        LOG("present %d", i);
        capture = i == K;
        if (capture) {
            call = 0;
            memset(seen, 0, sizeof seen);
        }
        HRESULT h = IDXGISwapChain4_Present(sc, 0, DXGI_PRESENT_ALLOW_TEARING);
        p_xellAddMarkerData(xc, i + 1, 5);
        xefg_swapchain_present_status_t st;
        memset(&st, 0, sizeof st);
        p_xefgSwapChainGetLastPresentStatus(x, &st);
        printf("frame %d present %lx frames %u result %d enabled %u\n", i, h, st.framesPresented, st.frameGenResult,
               st.isFrameGenEnabled);
        fflush(stdout);
        idle();
        Sleep(30);
        idle();
        if (capture) {
            capture = 0;
            flushReadbacks();
        }
        ID3D12Resource_Release(bb);
    }
    fflush(0);
    TerminateProcess(GetCurrentProcess(), 0);
    return 0;
}
