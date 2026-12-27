/*
 * Copyright (C) 2026 Q2RTX contributors
 * SPDX-License-Identifier: MIT
 *
 * D3D12 recorder: patches the vtables of the device, command lists and queue, logs what one frame's
 * compute work binds, and copies every written resource back after each dispatch.
 */
#pragma once
#define COBJMACROS
#define WIDL_C_INLINE_WRAPPERS
#define INITGUID
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
static FILE *T;
static char DIR_[300];
static int capture;
static ID3D12Device *D;
static ID3D12CommandQueue *Q;
static int busy;
static CRITICAL_SECTION CS;
#define LOG(...)                                                                                                       \
    do {                                                                                                               \
        if (T) {                                                                                                       \
            fprintf(T, __VA_ARGS__);                                                                                   \
            fputc('\n', T);                                                                                            \
            fflush(T);                                                                                                 \
        }                                                                                                              \
    } while (0)
static uint64_t fnv(const void *p, size_t n) {
    const uint8_t *b = p;
    uint64_t h = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < n; i++)
        h = (h ^ b[i]) * 0x100000001b3ull;
    return h;
}
static void save(const char *name, const void *p, size_t n) {
    char f[600];
    snprintf(f, 600, "%s/%s", DIR_, name);
    FILE *o = fopen(f, "wb");
    if (o) {
        fwrite(p, 1, n, o);
        fclose(o);
    }
}
static void hook(void *obj, void **slot, void *fn, void **orig) {
    (void)obj;
    if (*slot == fn)
        return;
    DWORD o;
    VirtualProtect(slot, 8, PAGE_READWRITE, &o);
    *orig = *slot;
    *slot = fn;
    VirtualProtect(slot, 8, o, &o);
}
typedef struct {
    ID3D12Resource *r;
    D3D12_RESOURCE_DESC d;
    uint64_t va;
    D3D12_HEAP_TYPE heap;
    int id;
    ID3D12Heap *h;
    uint64_t off;
} Res;
static Res R[8192];
static int nR;
static Res *res(ID3D12Resource *r) {
    for (int i = nR - 1; i >= 0; i--)
        if (R[i].r == r)
            return R + i;
    return 0;
}
static Res *addRes(ID3D12Resource *r, D3D12_HEAP_TYPE t, ID3D12Heap *h, uint64_t off) {
    EnterCriticalSection(&CS);
    Res *x = R + nR;
    x->r = r;
    x->d = ID3D12Resource_GetDesc(r);
    x->heap = t;
    x->id = nR++;
    x->h = h;
    x->off = off;
    x->va = x->d.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER ? ID3D12Resource_GetGPUVirtualAddress(r) : 0;
    LOG("resource %d dim=%d %llux%ux%u mips=%u fmt=%d flags=%x heaptype=%d heap=%p+%llu", x->id, x->d.Dimension,
        (unsigned long long)x->d.Width, x->d.Height, x->d.DepthOrArraySize, x->d.MipLevels, x->d.Format, x->d.Flags, t,
        (void *)h, (unsigned long long)off);
    LeaveCriticalSection(&CS);
    return x;
}
static Res *atVA(uint64_t va) {
    for (int i = nR - 1; i >= 0; i--)
        if (R[i].va && va >= R[i].va && va < R[i].va + R[i].d.Width)
            return R + i;
    return 0;
}
typedef struct {
    SIZE_T cpu;
    uint64_t gpu;
    UINT inc, n;
    ID3D12DescriptorHeap *h;
    D3D12_DESCRIPTOR_HEAP_TYPE type;
} Heap;
static Heap H[256];
static int nH;
typedef struct {
    int kind;
    Res *r;
    union {
        D3D12_SHADER_RESOURCE_VIEW_DESC s;
        D3D12_UNORDERED_ACCESS_VIEW_DESC u;
        D3D12_CONSTANT_BUFFER_VIEW_DESC c;
    } v;
    int hasDesc;
} Desc;
#define NDESC 65536
static struct {
    SIZE_T k;
    Desc d;
} *DM;
static Desc *dm(SIZE_T k, int add) {
    size_t i = (k * 0x9E3779B97F4A7C15ull) >> 48;
    for (;; i = (i + 1) % NDESC) {
        if (DM[i].k == k)
            return &DM[i].d;
        if (!DM[i].k) {
            if (!add)
                return 0;
            DM[i].k = k;
            return &DM[i].d;
        }
    }
}
typedef struct {
    ID3D12RootSignature *r;
    D3D12_ROOT_SIGNATURE_DESC1 d;
    int id;
} RS;
static RS S[256];
static int nS;
static RS *rs(ID3D12RootSignature *r) {
    for (int i = nS - 1; i >= 0; i--)
        if (S[i].r == r)
            return S + i;
    return 0;
}
typedef struct {
    ID3D12PipelineState *p;
    uint64_t hash;
} PSO;
static PSO P[512];
static int nP;
typedef struct {
    ID3D12GraphicsCommandList *l;
    RS *s;
    uint64_t pso;
    uint64_t arg[64];
    int kind[64];
    uint32_t con[64][96];
} List;
static List L[64];
static int nL;
static List *lst(ID3D12GraphicsCommandList *l) {
    for (int i = 0; i < nL; i++)
        if (L[i].l == l)
            return L + i;
    L[nL].l = l;
    return L + nL++;
}
typedef struct {
    ID3D12Resource *b;
    char name[80];
    uint64_t n;
} Rb;
static Rb B[4096];
static int nB;
typedef struct {
    uint64_t va;
    uint64_t n;
    int call, slot;
} Cb;
static Cb C[4096];
static int nC;
static int call;
static HRESULT(STDMETHODCALLTYPE *oCommitted)(ID3D12Device *, const D3D12_HEAP_PROPERTIES *, D3D12_HEAP_FLAGS,
                                              const D3D12_RESOURCE_DESC *, D3D12_RESOURCE_STATES,
                                              const D3D12_CLEAR_VALUE *, REFIID, void **);
static HRESULT STDMETHODCALLTYPE hCommitted(ID3D12Device *d, const D3D12_HEAP_PROPERTIES *p, D3D12_HEAP_FLAGS f,
                                            const D3D12_RESOURCE_DESC *r, D3D12_RESOURCE_STATES s,
                                            const D3D12_CLEAR_VALUE *c, REFIID i, void **o) {
    HRESULT h = oCommitted(d, p, f, r, s, c, i, o);
    if (SUCCEEDED(h) && o && !busy)
        addRes(*o, p->Type, 0, 0);
    return h;
}
static HRESULT(STDMETHODCALLTYPE *oPlaced)(ID3D12Device *, ID3D12Heap *, UINT64, const D3D12_RESOURCE_DESC *,
                                           D3D12_RESOURCE_STATES, const D3D12_CLEAR_VALUE *, REFIID, void **);
static HRESULT STDMETHODCALLTYPE hPlaced(ID3D12Device *d, ID3D12Heap *hp, UINT64 off, const D3D12_RESOURCE_DESC *r,
                                         D3D12_RESOURCE_STATES s, const D3D12_CLEAR_VALUE *c, REFIID i, void **o) {
    HRESULT h = oPlaced(d, hp, off, r, s, c, i, o);
    if (SUCCEEDED(h) && o) {
        D3D12_HEAP_DESC hd = ID3D12Heap_GetDesc(hp);
        addRes(*o, hd.Properties.Type, hp, off);
    }
    return h;
}
static HRESULT(STDMETHODCALLTYPE *oHeap)(ID3D12Device *, const D3D12_DESCRIPTOR_HEAP_DESC *, REFIID, void **);
static HRESULT STDMETHODCALLTYPE hHeap(ID3D12Device *d, const D3D12_DESCRIPTOR_HEAP_DESC *x, REFIID i, void **o) {
    HRESULT h = oHeap(d, x, i, o);
    if (SUCCEEDED(h)) {
        Heap *p = H + nH++;
        p->h = *o;
        p->n = x->NumDescriptors;
        p->type = x->Type;
        p->inc = ID3D12Device_GetDescriptorHandleIncrementSize(d, x->Type);
        p->cpu = ID3D12DescriptorHeap_GetCPUDescriptorHandleForHeapStart(p->h).ptr;
        p->gpu = (x->Flags & 1) ? ID3D12DescriptorHeap_GetGPUDescriptorHandleForHeapStart(p->h).ptr : 0;
        LOG("heap type=%d n=%u flags=%x", x->Type, x->NumDescriptors, x->Flags);
    }
    return h;
}
static void(STDMETHODCALLTYPE *oSRV)(ID3D12Device *, ID3D12Resource *, const D3D12_SHADER_RESOURCE_VIEW_DESC *,
                                     D3D12_CPU_DESCRIPTOR_HANDLE);
static void STDMETHODCALLTYPE hSRV(ID3D12Device *d, ID3D12Resource *r, const D3D12_SHADER_RESOURCE_VIEW_DESC *v,
                                   D3D12_CPU_DESCRIPTOR_HANDLE h) {
    oSRV(d, r, v, h);
    Desc *x = dm(h.ptr, 1);
    memset(x, 0, sizeof *x);
    x->kind = 1;
    x->r = r ? res(r) : 0;
    if (v) {
        x->v.s = *v;
        x->hasDesc = 1;
    }
    if (r && !x->r)
        x->r = addRes(r, 0, 0, 0);
}
static void(STDMETHODCALLTYPE *oUAV)(ID3D12Device *, ID3D12Resource *, ID3D12Resource *,
                                     const D3D12_UNORDERED_ACCESS_VIEW_DESC *, D3D12_CPU_DESCRIPTOR_HANDLE);
static void STDMETHODCALLTYPE hUAV(ID3D12Device *d, ID3D12Resource *r, ID3D12Resource *c,
                                   const D3D12_UNORDERED_ACCESS_VIEW_DESC *v, D3D12_CPU_DESCRIPTOR_HANDLE h) {
    oUAV(d, r, c, v, h);
    Desc *x = dm(h.ptr, 1);
    memset(x, 0, sizeof *x);
    x->kind = 2;
    x->r = r ? res(r) : 0;
    if (v) {
        x->v.u = *v;
        x->hasDesc = 1;
    }
    if (r && !x->r)
        x->r = addRes(r, 0, 0, 0);
}
static void(STDMETHODCALLTYPE *oCBV)(ID3D12Device *, const D3D12_CONSTANT_BUFFER_VIEW_DESC *,
                                     D3D12_CPU_DESCRIPTOR_HANDLE);
static void STDMETHODCALLTYPE hCBV(ID3D12Device *d, const D3D12_CONSTANT_BUFFER_VIEW_DESC *v,
                                   D3D12_CPU_DESCRIPTOR_HANDLE h) {
    oCBV(d, v, h);
    Desc *x = dm(h.ptr, 1);
    memset(x, 0, sizeof *x);
    x->kind = 3;
    if (v) {
        x->v.c = *v;
        x->hasDesc = 1;
        x->r = atVA(v->BufferLocation);
    }
}
static void copyD(SIZE_T d, SIZE_T s, UINT n, UINT inc) {
    for (UINT i = 0; i < n; i++) {
        Desc *a = dm(s + (SIZE_T)i * inc, 0);
        Desc v;
        memset(&v, 0, sizeof v);
        if (a)
            v = *a;
        *dm(d + (SIZE_T)i * inc, 1) = v;
    }
}
static void(STDMETHODCALLTYPE *oCopyS)(ID3D12Device *, UINT, D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_CPU_DESCRIPTOR_HANDLE,
                                       D3D12_DESCRIPTOR_HEAP_TYPE);
static void STDMETHODCALLTYPE hCopyS(ID3D12Device *d, UINT n, D3D12_CPU_DESCRIPTOR_HANDLE a,
                                     D3D12_CPU_DESCRIPTOR_HANDLE b, D3D12_DESCRIPTOR_HEAP_TYPE t) {
    oCopyS(d, n, a, b, t);
    copyD(a.ptr, b.ptr, n, ID3D12Device_GetDescriptorHandleIncrementSize(d, t));
}
static void(STDMETHODCALLTYPE *oCopyD)(ID3D12Device *, UINT, const D3D12_CPU_DESCRIPTOR_HANDLE *, const UINT *, UINT,
                                       const D3D12_CPU_DESCRIPTOR_HANDLE *, const UINT *, D3D12_DESCRIPTOR_HEAP_TYPE);
static void STDMETHODCALLTYPE hCopyD(ID3D12Device *d, UINT nd, const D3D12_CPU_DESCRIPTOR_HANDLE *a, const UINT *an,
                                     UINT ns, const D3D12_CPU_DESCRIPTOR_HANDLE *b, const UINT *bn,
                                     D3D12_DESCRIPTOR_HEAP_TYPE t) {
    oCopyD(d, nd, a, an, ns, b, bn, t);
    UINT inc = ID3D12Device_GetDescriptorHandleIncrementSize(d, t);
    UINT si = 0, so = 0;
    for (UINT i = 0; i < nd; i++)
        for (UINT k = 0; k < (an ? an[i] : 1); k++) {
            if (si < ns)
                copyD(a[i].ptr + (SIZE_T)k * inc, b[si].ptr + (SIZE_T)so * inc, 1, inc);
            if (++so >= (bn ? bn[si] : 1)) {
                so = 0;
                si++;
            }
        }
}
static HRESULT(STDMETHODCALLTYPE *oRS)(ID3D12Device *, UINT, const void *, SIZE_T, REFIID, void **);
static HRESULT STDMETHODCALLTYPE hRS(ID3D12Device *d, UINT m, const void *b, SIZE_T n, REFIID i, void **o) {
    HRESULT h = oRS(d, m, b, n, i, o);
    if (FAILED(h))
        return h;
    RS *s = rs(*o);
    if (s)
        return h;
    s = S + nS;
    s->r = *o;
    s->id = nS++;
    ID3D12VersionedRootSignatureDeserializer *x = 0;
    PFN_D3D12_CREATE_VERSIONED_ROOT_SIGNATURE_DESERIALIZER f =
        (void *)GetProcAddress(GetModuleHandleA("d3d12.dll"), "D3D12CreateVersionedRootSignatureDeserializer");
    const D3D12_VERSIONED_ROOT_SIGNATURE_DESC *v = 0;
    if (SUCCEEDED(f(b, n, &IID_ID3D12VersionedRootSignatureDeserializer, (void **)&x)) &&
        SUCCEEDED(ID3D12VersionedRootSignatureDeserializer_GetRootSignatureDescAtVersion(
            x, D3D_ROOT_SIGNATURE_VERSION_1_1, &v))) {
        s->d = v->Desc_1_1;
        LOG("rootsig %d params=%u samplers=%u", s->id, s->d.NumParameters, s->d.NumStaticSamplers);
        for (UINT k = 0; k < s->d.NumParameters; k++) {
            const D3D12_ROOT_PARAMETER1 *p = s->d.pParameters + k;
            if (p->ParameterType == 0) {
                for (UINT r = 0; r < p->DescriptorTable.NumDescriptorRanges; r++) {
                    const D3D12_DESCRIPTOR_RANGE1 *g = p->DescriptorTable.pDescriptorRanges + r;
                    LOG("  p%u table range=%d n=%u reg=%u space=%u off=%d", k, g->RangeType, g->NumDescriptors,
                        g->BaseShaderRegister, g->RegisterSpace, (int)g->OffsetInDescriptorsFromTableStart);
                }
            } else if (p->ParameterType == 1)
                LOG("  p%u constants n=%u reg=%u space=%u", k, p->Constants.Num32BitValues, p->Constants.ShaderRegister,
                    p->Constants.RegisterSpace);
            else
                LOG("  p%u root kind=%d reg=%u space=%u", k, p->ParameterType, p->Descriptor.ShaderRegister,
                    p->Descriptor.RegisterSpace);
        }
        for (UINT k = 0; k < s->d.NumStaticSamplers; k++) {
            const D3D12_STATIC_SAMPLER_DESC *q = s->d.pStaticSamplers + k;
            LOG("  sampler reg=%u space=%u filter=%x addr=%d,%d,%d lod=%g..%g bias=%g border=%d", q->ShaderRegister,
                q->RegisterSpace, q->Filter, q->AddressU, q->AddressV, q->AddressW, q->MinLOD, q->MaxLOD, q->MipLODBias,
                q->BorderColor);
        }
    }
    return h;
}
static HRESULT(STDMETHODCALLTYPE *oPSO)(ID3D12Device *, const D3D12_COMPUTE_PIPELINE_STATE_DESC *, REFIID, void **);
static HRESULT STDMETHODCALLTYPE hPSO(ID3D12Device *d, const D3D12_COMPUTE_PIPELINE_STATE_DESC *p, REFIID i, void **o) {
    HRESULT h = oPSO(d, p, i, o);
    uint64_t k = fnv(p->CS.pShaderBytecode, p->CS.BytecodeLength);
    char n[64];
    snprintf(n, 64, "cs-%016llx.dxil", (unsigned long long)k);
    save(n, p->CS.pShaderBytecode, p->CS.BytecodeLength);
    if (SUCCEEDED(h)) {
        EnterCriticalSection(&CS);
        P[nP].p = *o;
        P[nP++].hash = k;
        LOG("pso %016llx rootsig %d", (unsigned long long)k,
            p->pRootSignature && rs(p->pRootSignature) ? rs(p->pRootSignature)->id : -1);
        LeaveCriticalSection(&CS);
    }
    return h;
}
static void grab(ID3D12GraphicsCommandList *l, Res *r, const char *tag) {
    if (getenv("NOSAVE") || !r || r->heap == D3D12_HEAP_TYPE_UPLOAD || r->heap == D3D12_HEAP_TYPE_READBACK ||
        nB >= 4096)
        return;
    busy = 1;
    UINT64 n = 0;
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp[16];
    int m = r->d.Dimension == 1 ? 0 : r->d.MipLevels * (r->d.Dimension == 4 ? 1 : r->d.DepthOrArraySize);
    if (m > 16)
        m = 16;
    if (!m)
        n = r->d.Width;
    else
        ID3D12Device_GetCopyableFootprints(D, &r->d, 0, m, 0, fp, 0, 0, &n);
    D3D12_HEAP_PROPERTIES hp = {D3D12_HEAP_TYPE_READBACK};
    D3D12_RESOURCE_DESC rd = {D3D12_RESOURCE_DIMENSION_BUFFER, 0, n, 1, 1, 1, 0, {1, 0},
                              D3D12_TEXTURE_LAYOUT_ROW_MAJOR,  0};
    ID3D12Resource *b = 0;
    if (FAILED(oCommitted(D, &hp, 0, &rd, D3D12_RESOURCE_STATE_COPY_DEST, 0, &IID_ID3D12Resource, (void **)&b))) {
        busy = 0;
        return;
    }
    D3D12_RESOURCE_BARRIER u;
    memset(&u, 0, sizeof u);
    u.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    ID3D12GraphicsCommandList_ResourceBarrier(l, 1, &u);
    if (!m)
        ID3D12GraphicsCommandList_CopyBufferRegion(l, b, 0, r->r, 0, n);
    else
        for (int k = 0; k < m; k++) {
            D3D12_TEXTURE_COPY_LOCATION s = {r->r, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX},
                                        t = {b, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT};
            s.SubresourceIndex = k;
            t.PlacedFootprint = fp[k];
            ID3D12GraphicsCommandList_CopyTextureRegion(l, &t, 0, 0, 0, &s, 0);
        }
    ID3D12GraphicsCommandList_ResourceBarrier(l, 1, &u);
    B[nB].b = b;
    B[nB].n = n;
    snprintf(B[nB].name, 80, "%s-r%d.bin", tag, r->id);
    LOG("    save %s bytes=%llu pitch=%u", B[nB].name, (unsigned long long)n, m ? fp[0].Footprint.RowPitch : 0);
    nB++;
    busy = 0;
}
static char seen[8192];
static void describe(ID3D12GraphicsCommandList *l, Desc *x, char *o, int n, int write, Res **w, int *nw) {
    if (!x || !x->kind) {
        snprintf(o, n, "null");
        return;
    }
    if (x->kind == 3) {
        if (x->r && !seen[x->r->id]) {
            seen[x->r->id] = 1;
            char t[40];
            snprintf(t, 40, "pre%03d", call);
            grab(l, x->r, t);
        }
        snprintf(o, n, "cbv r%d+%llu size=%u", x->r ? x->r->id : -1,
                 (unsigned long long)(x->r ? x->v.c.BufferLocation - x->r->va : 0), x->v.c.SizeInBytes);
        C[nC++] = (Cb){x->v.c.BufferLocation, x->v.c.SizeInBytes, call, -1};
        return;
    }
    if (x->kind == 1)
        snprintf(o, n, "srv r%d fmt=%d dim=%d first=%llu n=%u stride=%u fl=%x mip=%u", x->r ? x->r->id : -1,
                 x->hasDesc ? x->v.s.Format : -1, x->hasDesc ? x->v.s.ViewDimension : -1,
                 (unsigned long long)(x->hasDesc && x->v.s.ViewDimension == 1 ? x->v.s.Buffer.FirstElement : 0),
                 x->hasDesc && x->v.s.ViewDimension == 1 ? x->v.s.Buffer.NumElements : 0,
                 x->hasDesc && x->v.s.ViewDimension == 1 ? x->v.s.Buffer.StructureByteStride : 0,
                 x->hasDesc && x->v.s.ViewDimension == 1 ? x->v.s.Buffer.Flags : 0,
                 x->hasDesc && x->v.s.ViewDimension == 4 ? x->v.s.Texture2D.MostDetailedMip : 0);
    else
        snprintf(o, n, "uav r%d fmt=%d dim=%d first=%llu n=%u stride=%u fl=%x mip=%u", x->r ? x->r->id : -1,
                 x->hasDesc ? x->v.u.Format : -1, x->hasDesc ? x->v.u.ViewDimension : -1,
                 (unsigned long long)(x->hasDesc && x->v.u.ViewDimension == 1 ? x->v.u.Buffer.FirstElement : 0),
                 x->hasDesc && x->v.u.ViewDimension == 1 ? x->v.u.Buffer.NumElements : 0,
                 x->hasDesc && x->v.u.ViewDimension == 1 ? x->v.u.Buffer.StructureByteStride : 0,
                 x->hasDesc && x->v.u.ViewDimension == 1 ? x->v.u.Buffer.Flags : 0,
                 x->hasDesc && x->v.u.ViewDimension == 4 ? x->v.u.Texture2D.MipSlice : 0);
    if (x->r) {
        if (!seen[x->r->id]) {
            seen[x->r->id] = 1;
            char t[40];
            snprintf(t, 40, "pre%03d", call);
            grab(l, x->r, t);
        }
        if (x->kind == 2) {
            int k;
            for (k = 0; k < *nw; k++)
                if (w[k] == x->r)
                    break;
            if (k == *nw && k < 60)
                w[(*nw)++] = x->r;
        }
    }
}
static void(STDMETHODCALLTYPE *oDispatch)(ID3D12GraphicsCommandList *, UINT, UINT, UINT);
static void STDMETHODCALLTYPE hDispatch(ID3D12GraphicsCommandList *l, UINT x, UINT y, UINT z) {
    List *s = lst(l);
    if (!capture || !s->s) {
        oDispatch(l, x, y, z);
        return;
    }
    LOG("dispatch %d pso=%016llx rootsig=%d groups=%u,%u,%u list=%d", call, (unsigned long long)s->pso, s->s->id, x, y,
        z, (int)(s - L));
    Res *w[64];
    int nw = 0;
    char o[1200];
    for (UINT k = 0; k < s->s->d.NumParameters && k < 64; k++) {
        const D3D12_ROOT_PARAMETER1 *p = s->s->d.pParameters + k;
        if (p->ParameterType == 0) {
            Heap *h = 0;
            for (int i = 0; i < nH; i++)
                if (H[i].gpu && s->arg[k] >= H[i].gpu && s->arg[k] < H[i].gpu + (uint64_t)H[i].n * H[i].inc)
                    h = H + i;
            UINT run = 0;
            for (UINT r = 0; r < p->DescriptorTable.NumDescriptorRanges; r++) {
                const D3D12_DESCRIPTOR_RANGE1 *g = p->DescriptorTable.pDescriptorRanges + r;
                UINT off =
                    g->OffsetInDescriptorsFromTableStart == 0xffffffffu ? run : g->OffsetInDescriptorsFromTableStart;
                UINT n = g->NumDescriptors > 64 ? 64 : g->NumDescriptors;
                run = off + n;
                for (UINT q = 0; q < n; q++) {
                    Desc *e = h ? dm(h->cpu + (s->arg[k] - h->gpu) + (SIZE_T)(off + q) * h->inc, 0) : 0;
                    if (g->RangeType == 3)
                        continue;
                    describe(l, e, o, 1200, 0, w, &nw);
                    LOG("  %c%u,%u %s", "tubs"[g->RangeType], g->BaseShaderRegister + q, g->RegisterSpace, o);
                }
            }
        } else if (p->ParameterType == 1) {
            char *q = o;
            for (UINT i = 0; i < p->Constants.Num32BitValues && i < 96; i++)
                q += snprintf(q, 1200 - (q - o), "%08x ", s->con[k][i]);
            LOG("  b%u,%u const %s", p->Constants.ShaderRegister, p->Constants.RegisterSpace, o);
        } else {
            Res *r = atVA(s->arg[k]);
            uint64_t off = r ? s->arg[k] - r->va : 0;
            LOG("  %c%u,%u root r%d+%llu", "??btu"[p->ParameterType], p->Descriptor.ShaderRegister,
                p->Descriptor.RegisterSpace, r ? r->id : -1, (unsigned long long)off);
            if (p->ParameterType == 2)
                C[nC++] = (Cb){s->arg[k], r && r->d.Width - off < 4096 ? r->d.Width - off : 4096, call,
                               (int)p->Descriptor.ShaderRegister};
            else if (r) {
                if (!seen[r->id]) {
                    seen[r->id] = 1;
                    char t[40];
                    snprintf(t, 40, "pre%03d", call);
                    grab(l, r, t);
                }
                if (p->ParameterType == 4)
                    w[nw++] = r;
            }
        }
    }
    oDispatch(l, x, y, z);
    char t[40];
    snprintf(t, 40, "post%03d", call);
    for (int i = 0; i < nw; i++)
        grab(l, w[i], t);
    call++;
}
#define V(name, ret, args)                                                                                             \
    static ret(STDMETHODCALLTYPE *o##name) args;                                                                       \
    static ret STDMETHODCALLTYPE h##name args
V(SetPSO, void, (ID3D12GraphicsCommandList * l, ID3D12PipelineState *p)) {
    oSetPSO(l, p);
    List *s = lst(l);
    s->pso = 0;
    for (int i = nP - 1; i >= 0; i--)
        if (P[i].p == p) {
            s->pso = P[i].hash;
            break;
        }
}
V(SetRS, void, (ID3D12GraphicsCommandList * l, ID3D12RootSignature *r)) {
    oSetRS(l, r);
    List *s = lst(l);
    RS *n = rs(r);
    if (n != s->s)
        memset(s->arg, 0, sizeof s->arg);
    s->s = n;
}
V(Table, void, (ID3D12GraphicsCommandList * l, UINT i, D3D12_GPU_DESCRIPTOR_HANDLE h)) {
    oTable(l, i, h);
    if (i < 64)
        lst(l)->arg[i] = h.ptr;
}
V(RCBV, void, (ID3D12GraphicsCommandList * l, UINT i, D3D12_GPU_VIRTUAL_ADDRESS a)) {
    oRCBV(l, i, a);
    if (i < 64)
        lst(l)->arg[i] = a;
}
V(RSRV, void, (ID3D12GraphicsCommandList * l, UINT i, D3D12_GPU_VIRTUAL_ADDRESS a)) {
    oRSRV(l, i, a);
    if (i < 64)
        lst(l)->arg[i] = a;
}
V(RUAV, void, (ID3D12GraphicsCommandList * l, UINT i, D3D12_GPU_VIRTUAL_ADDRESS a)) {
    oRUAV(l, i, a);
    if (i < 64)
        lst(l)->arg[i] = a;
}
V(Con1, void, (ID3D12GraphicsCommandList * l, UINT i, UINT v, UINT o)) {
    oCon1(l, i, v, o);
    if (i < 64 && o < 96)
        lst(l)->con[i][o] = v;
}
V(ConN, void, (ID3D12GraphicsCommandList * l, UINT i, UINT n, const void *v, UINT o)) {
    oConN(l, i, n, v, o);
    if (i < 64 && o + n <= 96)
        memcpy(lst(l)->con[i] + o, v, n * 4);
}
V(Indirect, void,
  (ID3D12GraphicsCommandList * l, ID3D12CommandSignature *s, UINT n, ID3D12Resource *a, UINT64 ao, ID3D12Resource *c,
   UINT64 co)) {
    oIndirect(l, s, n, a, ao, c, co);
    LOG("INDIRECT capture=%d", capture);
}
V(CopyBuf, void,
  (ID3D12GraphicsCommandList * l, ID3D12Resource *d, UINT64 doff, ID3D12Resource *s, UINT64 so, UINT64 n)) {
    oCopyBuf(l, d, doff, s, so, n);
    if (!busy) {
        Res *a = res(d), *b = res(s);
        LOG("copybuffer r%d+%llu <- r%d+%llu n=%llu capture=%d", a ? a->id : -1, (unsigned long long)doff,
            b ? b->id : -1, (unsigned long long)so, (unsigned long long)n, capture);
    }
}
V(CopyTex, void,
  (ID3D12GraphicsCommandList * l, const D3D12_TEXTURE_COPY_LOCATION *d, UINT x, UINT y, UINT z,
   const D3D12_TEXTURE_COPY_LOCATION *s, const D3D12_BOX *b)) {
    oCopyTex(l, d, x, y, z, s, b);
    if (!busy) {
        Res *a = res(d->pResource), *c = res(s->pResource);
        LOG("copytexture r%d <- r%d capture=%d", a ? a->id : -1, c ? c->id : -1, capture);
    }
}
V(CopyRes, void, (ID3D12GraphicsCommandList * l, ID3D12Resource *d, ID3D12Resource *s)) {
    oCopyRes(l, d, s);
    Res *a = res(d), *b = res(s);
    LOG("copyresource r%d <- r%d capture=%d", a ? a->id : -1, b ? b->id : -1, capture);
}
V(ClearU, void,
  (ID3D12GraphicsCommandList * l, D3D12_GPU_DESCRIPTOR_HANDLE g, D3D12_CPU_DESCRIPTOR_HANDLE c, ID3D12Resource *r,
   const UINT v[4], UINT n, const D3D12_RECT *q)) {
    oClearU(l, g, c, r, v, n, q);
    Res *a = res(r);
    LOG("clearuint r%d %u", a ? a->id : -1, v[0]);
}
V(ClearF, void,
  (ID3D12GraphicsCommandList * l, D3D12_GPU_DESCRIPTOR_HANDLE g, D3D12_CPU_DESCRIPTOR_HANDLE c, ID3D12Resource *r,
   const float v[4], UINT n, const D3D12_RECT *q)) {
    oClearF(l, g, c, r, v, n, q);
    Res *a = res(r);
    LOG("clearfloat r%d %g", a ? a->id : -1, v[0]);
}
V(Execute, void, (ID3D12CommandQueue * q, UINT n, ID3D12CommandList *const *l)) {
    for (int i = 0; i < nC; i++) {
        Res *r = atVA(C[i].va);
        void *p = 0;
        if (r && r->heap == D3D12_HEAP_TYPE_UPLOAD && SUCCEEDED(ID3D12Resource_Map(r->r, 0, 0, &p))) {
            char f[64];
            snprintf(f, 64, "cb%03d-%d.bin", C[i].call, C[i].slot);
            save(f, (char *)p + (C[i].va - r->va), C[i].n);
            ID3D12Resource_Unmap(r->r, 0, 0);
        } else
            LOG("constants of %d not readable: r%d heap %d", C[i].call, r ? r->id : -1, r ? r->heap : -1);
    }
    nC = 0;
    oExecute(q, n, l);
    LOG("execute %u", n);
}
static void flushReadbacks(void) {
    busy = 1;
    for (int i = 0; i < nB; i++) {
        void *p = 0;
        if (SUCCEEDED(ID3D12Resource_Map(B[i].b, 0, 0, &p))) {
            save(B[i].name, p, B[i].n);
            ID3D12Resource_Unmap(B[i].b, 0, 0);
        }
        ID3D12Resource_Release(B[i].b);
    }
    nB = 0;
    busy = 0;
}
#define HK(obj, m, f) hook(obj, (void **)&(obj)->lpVtbl->m, (void *)h##f, (void **)&o##f)
static void traceInit(const char *dir, ID3D12Device *d, ID3D12CommandQueue *q) {
    InitializeCriticalSection(&CS);
    strcpy(DIR_, dir);
    char f[400];
    snprintf(f, 400, "%s/trace.txt", dir);
    T = fopen(f, "w");
    DM = calloc(NDESC, sizeof *DM);
    D = d;
    Q = q;
    HK(d, CreateCommittedResource, Committed);
    HK(d, CreatePlacedResource, Placed);
    HK(d, CreateDescriptorHeap, Heap);
    HK(d, CreateShaderResourceView, SRV);
    HK(d, CreateUnorderedAccessView, UAV);
    HK(d, CreateConstantBufferView, CBV);
    HK(d, CopyDescriptorsSimple, CopyS);
    HK(d, CopyDescriptors, CopyD);
    HK(d, CreateRootSignature, RS);
    HK(d, CreateComputePipelineState, PSO);
    ID3D12CommandAllocator *a;
    ID3D12GraphicsCommandList *l;
    ID3D12Device_CreateCommandAllocator(d, 0, &IID_ID3D12CommandAllocator, (void **)&a);
    ID3D12Device_CreateCommandList(d, 0, 0, a, 0, &IID_ID3D12GraphicsCommandList, (void **)&l);
    HK(l, Dispatch, Dispatch);
    HK(l, SetPipelineState, SetPSO);
    HK(l, SetComputeRootSignature, SetRS);
    HK(l, SetComputeRootDescriptorTable, Table);
    HK(l, SetComputeRootConstantBufferView, RCBV);
    HK(l, SetComputeRootShaderResourceView, RSRV);
    HK(l, SetComputeRootUnorderedAccessView, RUAV);
    HK(l, SetComputeRoot32BitConstant, Con1);
    HK(l, SetComputeRoot32BitConstants, ConN);
    HK(l, ExecuteIndirect, Indirect);
    HK(l, CopyBufferRegion, CopyBuf);
    HK(l, CopyTextureRegion, CopyTex);
    HK(l, CopyResource, CopyRes);
    HK(l, ClearUnorderedAccessViewUint, ClearU);
    HK(l, ClearUnorderedAccessViewFloat, ClearF);
    HK(q, ExecuteCommandLists, Execute);
    ID3D12GraphicsCommandList_Close(l);
    ID3D12GraphicsCommandList_Release(l);
    ID3D12CommandAllocator_Release(a);
}
