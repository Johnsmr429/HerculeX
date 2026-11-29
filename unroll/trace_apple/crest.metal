#include <metal_stdlib>
using namespace metal;
#pragma METAL fp contract(off)

static inline int clampd(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

kernel void fused(device const uchar *tile [[buffer(0)]], device float *out [[buffer(1)]],
    constant uint &n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= n)
        return;
    float s = tile[i] * (1.0f / 255.0f);
    out[i] = s < 0.02f ? 0.0f : s;
}

kernel void blur_x(device const float *in [[buffer(0)]], device float *out [[buffer(1)]],
    constant int4 &d [[buffer(2)]], device const float *k [[buffer(3)]],
    uint i [[thread_position_in_grid]]) {
    int Z = d.x, Y = d.y, X = d.z, r = d.w;
    if (i >= (uint)Z * Y * X)
        return;
    int x = (int)(i % X);
    device const float *src = in + (i - x);
    float s = 0.0f;
    for (int e = -r; e <= r; e++)
        s += k[e + r] * src[clampd(x + e, 0, X - 1)];
    out[i] = s;
}

kernel void blur_y(device const float *in [[buffer(0)]], device float *out [[buffer(1)]],
    constant int4 &d [[buffer(2)]], device const float *k [[buffer(3)]],
    uint i [[thread_position_in_grid]]) {
    int Z = d.x, Y = d.y, X = d.z, r = d.w;
    uint pl = (uint)Y * X;
    if (i >= (uint)Z * pl)
        return;
    int x = (int)(i % X), y = (int)((i / X) % Y);
    device const float *plane = in + (i / pl) * pl;
    float acc = 0.0f;
    for (int e = -r; e <= r; e++)
        acc += k[e + r] * plane[(uint)clampd(y + e, 0, Y - 1) * X + x];
    out[i] = acc;
}

kernel void blur_z(device const float *in [[buffer(0)]], device float *out [[buffer(1)]],
    constant int4 &d [[buffer(2)]], device const float *k [[buffer(3)]],
    uint i [[thread_position_in_grid]]) {
    int Z = d.x, Y = d.y, X = d.z, r = d.w;
    uint pl = (uint)Y * X;
    if (i >= (uint)Z * pl)
        return;
    int z = (int)(i / pl);
    uint in_plane = i - (uint)z * pl;
    float acc = 0.0f;
    for (int e = -r; e <= r; e++)
        acc += k[e + r] * in[(uint)clampd(z + e, 0, Z - 1) * pl + in_plane];
    out[i] = acc;
}

kernel void half_accum(device const float *s_sm [[buffer(0)]], constant CrestTile &t [[buffer(1)]],
    device float *hs [[buffer(2)]], device float *j0 [[buffer(3)]], device float *j1 [[buffer(4)]],
    device float *j2 [[buffer(5)]], device float *j3 [[buffer(6)]], device float *j4 [[buffer(7)]],
    device float *j5 [[buffer(8)]], uint hi [[thread_position_in_grid]]) {
    uint hplane = (uint)t.hY * t.hX;
    if (hi >= (uint)t.hZ * hplane)
        return;
    int Z = t.tZ, Y = t.tY, X = t.tX;
    int hz = (int)(hi / hplane), hy = (int)((hi / t.hX) % t.hY), hx = (int)(hi % t.hX);
    uint plane = (uint)Y * X;
    int z_lo = 2 * hz, z_hi = z_lo + 2 < Z ? z_lo + 2 : Z;
    int y_lo = 2 * hy, y_hi = y_lo + 2 < Y ? y_lo + 2 : Y;
    int x_lo = 2 * hx, x_hi = x_lo + 2 < X ? x_lo + 2 : X;
    float a00 = 0, a11 = 0, a22 = 0, a01 = 0, a02 = 0, a12 = 0, sv = 0;
    int cnt = 0;
    for (int z = z_lo; z < z_hi; z++) {
        int zm = z > 0 ? z - 1 : 0, zp = z + 1 < Z ? z + 1 : Z - 1;
        float zsc = (z > 0 && z + 1 < Z) ? 0.5f : 1.0f;
        for (int y = y_lo; y < y_hi; y++) {
            int ym = y > 0 ? y - 1 : 0, yp = y + 1 < Y ? y + 1 : Y - 1;
            float ysc = (y > 0 && y + 1 < Y) ? 0.5f : 1.0f;
            for (int x = x_lo; x < x_hi; x++) {
                int xm = x > 0 ? x - 1 : 0, xp = x + 1 < X ? x + 1 : X - 1;
                float xsc = (x > 0 && x + 1 < X) ? 0.5f : 1.0f;
                uint i = (uint)z * plane + (uint)y * X + x;
                sv += s_sm[i];
                float gz = (s_sm[(uint)zp * plane + (uint)y * X + x] -
                               s_sm[(uint)zm * plane + (uint)y * X + x]) *
                    zsc;
                float gy = (s_sm[(uint)z * plane + (uint)yp * X + x] -
                               s_sm[(uint)z * plane + (uint)ym * X + x]) *
                    ysc;
                float gx = (s_sm[(uint)z * plane + (uint)y * X + xp] -
                               s_sm[(uint)z * plane + (uint)y * X + xm]) *
                    xsc;
                a00 += gx * gx;
                a11 += gy * gy;
                a22 += gz * gz;
                a01 += gx * gy;
                a02 += gx * gz;
                a12 += gy * gz;
                cnt++;
            }
        }
    }
    float inv = cnt > 0 ? 1.0f / (float)cnt : 0.0f;
    hs[hi] = sv * inv;
    j0[hi] = a00 * inv;
    j1[hi] = a11 * inv;
    j2[hi] = a22 * inv;
    j3[hi] = a01 * inv;
    j4[hi] = a02 * inv;
    j5[hi] = a12 * inv;
}

struct Corners {
    uint ids[8];
    float wts[8];
};

static Corners corners(constant CrestTile &t, int z, int y, int x) {
    int hZ = t.hZ, hY = t.hY, hX = t.hX;
    uint hplane = (uint)hY * hX;
    float gz = 0.5f * ((float)z - 0.5f);
    if (gz < 0.0f)
        gz = 0.0f;
    else if (gz > hZ - 1.0001f)
        gz = hZ - 1.0001f;
    int iz0 = (int)gz, iz1 = iz0 + (iz0 + 1 < hZ);
    float fz = gz - iz0;
    float gy = 0.5f * ((float)y - 0.5f);
    if (gy < 0.0f)
        gy = 0.0f;
    else if (gy > hY - 1.0001f)
        gy = hY - 1.0001f;
    int iy0 = (int)gy, iy1 = iy0 + (iy0 + 1 < hY);
    float fy = gy - iy0;
    float gx = 0.5f * ((float)x - 0.5f);
    if (gx < 0.0f)
        gx = 0.0f;
    else if (gx > hX - 1.0001f)
        gx = hX - 1.0001f;
    int ix0 = (int)gx, ix1 = ix0 + (ix0 + 1 < hX);
    float fx = gx - ix0;
    Corners c;
    c.ids[0] = (uint)iz0 * hplane + (uint)iy0 * hX + ix0;
    c.ids[1] = (uint)iz0 * hplane + (uint)iy0 * hX + ix1;
    c.ids[2] = (uint)iz0 * hplane + (uint)iy1 * hX + ix0;
    c.ids[3] = (uint)iz0 * hplane + (uint)iy1 * hX + ix1;
    c.ids[4] = (uint)iz1 * hplane + (uint)iy0 * hX + ix0;
    c.ids[5] = (uint)iz1 * hplane + (uint)iy0 * hX + ix1;
    c.ids[6] = (uint)iz1 * hplane + (uint)iy1 * hX + ix0;
    c.ids[7] = (uint)iz1 * hplane + (uint)iy1 * hX + ix1;
    c.wts[0] = (1.0f - fz) * (1.0f - fy) * (1.0f - fx);
    c.wts[1] = (1.0f - fz) * (1.0f - fy) * fx;
    c.wts[2] = (1.0f - fz) * fy * (1.0f - fx);
    c.wts[3] = (1.0f - fz) * fy * fx;
    c.wts[4] = fz * (1.0f - fy) * (1.0f - fx);
    c.wts[5] = fz * (1.0f - fy) * fx;
    c.wts[6] = fz * fy * (1.0f - fx);
    c.wts[7] = fz * fy * fx;
    return c;
}

kernel void score(constant CrestTile &t [[buffer(0)]], device const float *s_sm [[buffer(1)]],
    device const float *hs [[buffer(2)]], device float *s_crest [[buffer(3)]],
    uint i [[thread_position_in_grid]]) {
    uint plane = (uint)t.tY * t.tX;
    if (i >= (uint)t.tZ * plane)
        return;
    int z = (int)(i / plane), y = (int)((i / t.tX) % t.tY), x = (int)(i % t.tX);
    Corners c = corners(t, z, y, x);
    float sw = 0;
    for (int k = 0; k < 8; k++)
        sw += c.wts[k] * hs[c.ids[k]];
    s_crest[i] = 0.72f * s_sm[i] + 0.28f * sw;
}

static inline uint core_voxel(
    constant CrestTile &t, uint i, thread int &z, thread int &y, thread int &x) {
    uint cy_n = (uint)(t.cy1 - t.cy0), cx_n = (uint)(t.cx1 - t.cx0);
    z = t.cz0 + (int)(i / (cy_n * cx_n));
    y = t.cy0 + (int)((i / cx_n) % cy_n);
    x = t.cx0 + (int)(i % cx_n);
    return ((uint)z * t.tY + (uint)y) * t.tX + (uint)x;
}

static inline uint core_count(constant CrestTile &t) {
    return (uint)(t.cz1 - t.cz0) * (uint)(t.cy1 - t.cy0) * (uint)(t.cx1 - t.cx0);
}

static inline bool candidate(
    constant CrestTile &t, device const float *s, uint ti, int z, int y, int x) {
    if (z <= 0 || z >= t.tZ - 1)
        return false;
    int gz = t.pz0 + z;
    if (gz <= 0 || gz >= t.gZ - 1)
        return false;
    if (y < 1 || y >= t.tY - 1 || x < 1 || x >= t.tX - 1)
        return false;
    int gy = t.py0 + y;
    if (gy <= 0 || gy >= t.gY - 1)
        return false;
    int gx = t.px0 + x;
    if (gx <= 0 || gx >= t.gX - 1)
        return false;
    return s[ti] >= t.s_min;
}

kernel void prepare(constant CrestTile &t [[buffer(0)]], device const float *s [[buffer(1)]],
    device uchar *need [[buffer(2)]], device uchar *cand [[buffer(3)]],
    uint i [[thread_position_in_grid]]) {
    if (i >= core_count(t))
        return;
    int z, y, x;
    uint ti = core_voxel(t, i, z, y, x);
    if (!candidate(t, s, ti, z, y, x)) {
        cand[i] = 0;
        return;
    }
    cand[i] = 1;
    Corners c = corners(t, z, y, x);
    for (int k = 0; k < 8; k++)
        need[c.ids[k]] = 1;
}

kernel void gather_need(device const uchar *need [[buffer(0)]], device uint *list [[buffer(1)]],
    device atomic_uint *count [[buffer(2)]], constant uint &n [[buffer(3)]],
    uint i [[thread_position_in_grid]]) {
    if (i >= n || !need[i])
        return;
    list[atomic_fetch_add_explicit(count, 1u, memory_order_relaxed)] = i;
}

kernel void core_normal(constant CrestTile &t [[buffer(0)]], device const uchar *cand [[buffer(1)]],
    device const float *hnx [[buffer(2)]], device const float *hny [[buffer(3)]],
    device const float *hnz [[buffer(4)]], device const float *centre [[buffer(5)]],
    device float *nx [[buffer(6)]], device float *ny [[buffer(7)]], device float *nz [[buffer(8)]],
    device uint *flags [[buffer(9)]], device atomic_uint *nflag [[buffer(10)]],
    uint i [[thread_position_in_grid]]) {
    if (i >= core_count(t) || !cand[i])
        return;
    int z, y, x;
    core_voxel(t, i, z, y, x);
    Corners c = corners(t, z, y, x);
    float rnx = hnx[c.ids[0]], rny = hny[c.ids[0]], rnz = hnz[c.ids[0]];
    float sx = 0, sy = 0, sz = 0;
    for (int k = 0; k < 8; k++) {
        float knx = hnx[c.ids[k]], kny = hny[c.ids[k]], knz = hnz[c.ids[k]];
        float sgn = (knx * rnx + kny * rny + knz * rnz) < 0.0f ? -1.0f : 1.0f;
        sx += c.wts[k] * sgn * knx;
        sy += c.wts[k] * sgn * kny;
        sz += c.wts[k] * sgn * knz;
    }
    float l = sqrt(sx * sx + sy * sy + sz * sz) + 1e-6f;
    sx /= l;
    sy /= l;
    sz /= l;
    float cx = centre[2 * z], cy = centre[2 * z + 1];
    float X = (float)(t.x0 + x), Y = (float)(t.y0 + y);
    float e = sx * (X - cx) + sy * (Y - cy);
    float bound =
        8.0f * 5.9604645e-8f * (fabs(sx) * (fabs(X) + fabs(cx)) + fabs(sy) * (fabs(Y) + fabs(cy)));
    if (bound > 0.0f && fabs(e) <= bound)
        flags[atomic_fetch_add_explicit(nflag, 1u, memory_order_relaxed)] = i;
    else if (e < 0.0f) {
        sx = -sx;
        sy = -sy;
        sz = -sz;
    }
    nx[i] = sx;
    ny[i] = sy;
    nz[i] = sz;
}

static float trilinear(device const float *vol, int Z, int Y, int X, float z, float y, float x) {
    if (z < 0.0f)
        z = 0.0f;
    else if (z > Z - 1.0001f)
        z = Z - 1.0001f;
    if (y < 0.0f)
        y = 0.0f;
    else if (y > Y - 1.0001f)
        y = Y - 1.0001f;
    if (x < 0.0f)
        x = 0.0f;
    else if (x > X - 1.0001f)
        x = X - 1.0001f;
    int iz = (int)z, iy = (int)y, ix = (int)x;
    float fz = z - iz, fy = y - iy, fx = x - ix;
    int iz1 = iz + (iz + 1 < Z), iy1 = iy + (iy + 1 < Y), ix1 = ix + (ix + 1 < X);
    uint pl = (uint)Y * X;
    uint i000 = (uint)iz * pl + (uint)iy * X + ix;
    uint i001 = (uint)iz * pl + (uint)iy * X + ix1;
    uint i010 = (uint)iz * pl + (uint)iy1 * X + ix;
    uint i011 = (uint)iz * pl + (uint)iy1 * X + ix1;
    uint i100 = (uint)iz1 * pl + (uint)iy * X + ix;
    uint i101 = (uint)iz1 * pl + (uint)iy * X + ix1;
    uint i110 = (uint)iz1 * pl + (uint)iy1 * X + ix;
    uint i111 = (uint)iz1 * pl + (uint)iy1 * X + ix1;
    float c00 = vol[i000] * (1.0f - fx) + vol[i001] * fx;
    float c01 = vol[i010] * (1.0f - fx) + vol[i011] * fx;
    float c10 = vol[i100] * (1.0f - fx) + vol[i101] * fx;
    float c11 = vol[i110] * (1.0f - fx) + vol[i111] * fx;
    float c0 = c00 * (1.0f - fy) + c01 * fy;
    float c1 = c10 * (1.0f - fy) + c11 * fy;
    return c0 * (1.0f - fz) + c1 * fz;
}

static inline CrestPt crest_point(constant CrestTile &t, uint i, float delta, device const float *s,
    device const float *nxv, device const float *nyv, device const float *nzv) {
    int z, y, x;
    uint ti = core_voxel(t, i, z, y, x);
    float nxi = nxv[i], nyi = nyv[i], nzi = nzv[i];
    CrestPt p;
    p.x = (float)(t.px0 + x) + delta * nxi;
    p.y = (float)(t.py0 + y) + delta * nyi;
    p.z = (float)(t.pz0 + z) + delta * nzi;
    p.nx = nxi;
    p.ny = nyi;
    p.nz = nzi;
    p.score = s[ti];
    p.depth = 0.0f;
    p.key = i;
    return p;
}

static inline int cell_of(constant CrestTile &t, CrestPt p) {
    int cz = clampd((int)(p.z / t.stride), t.lz, t.lz + t.nz - 1);
    int cy = clampd((int)(p.y / t.stride), t.ly, t.ly + t.ny - 1);
    int cx = clampd((int)(p.x / t.stride), t.lx, t.lx + t.nx - 1);
    return ((cz - t.lz) * t.ny + (cy - t.ly)) * t.nx + (cx - t.lx);
}

kernel void crest_mark(constant CrestTile &t [[buffer(0)]], device const float *s [[buffer(1)]],
    device const uchar *cand [[buffer(2)]], device const float *nxv [[buffer(3)]],
    device const float *nyv [[buffer(4)]], device const float *nzv [[buffer(5)]],
    device float *mark [[buffer(6)]], device atomic_int *cnt [[buffer(7)]],
    uint i [[thread_position_in_grid]]) {
    if (i >= core_count(t))
        return;
    mark[i] = 2.0f;
    if (!cand[i])
        return;
    int z, y, x;
    uint ti = core_voxel(t, i, z, y, x);
    float v0 = s[ti];
    float nxi = nxv[i], nyi = nyv[i], nzi = nzv[i];
    float vp1 = trilinear(s, t.tZ, t.tY, t.tX, z + nzi, y + nyi, x + nxi);
    float vm1 = trilinear(s, t.tZ, t.tY, t.tX, z - nzi, y - nyi, x - nxi);
    if (v0 < vp1 || v0 < vm1)
        return;
    float curv = 2.0f * v0 - vp1 - vm1;
    if (curv < t.curv_min)
        return;
    float denom = vm1 - 2.0f * v0 + vp1;
    float delta = fabs(denom) > 1e-6f ? 0.5f * (vm1 - vp1) / denom : 0.0f;
    if (delta < -0.5f)
        delta = -0.5f;
    else if (delta > 0.5f)
        delta = 0.5f;
    mark[i] = delta;
    atomic_fetch_add_explicit(
        cnt + cell_of(t, crest_point(t, i, delta, s, nxv, nyv, nzv)), 1, memory_order_relaxed);
}

kernel void crest_fill(constant CrestTile &t [[buffer(0)]], device const float *s [[buffer(1)]],
    device const float *nxv [[buffer(2)]], device const float *nyv [[buffer(3)]],
    device const float *nzv [[buffer(4)]], device const float *mark [[buffer(5)]],
    device const int *first [[buffer(6)]], device atomic_int *fill [[buffer(7)]],
    device CrestPt *pts [[buffer(8)]], uint i [[thread_position_in_grid]]) {
    if (i >= core_count(t))
        return;
    float delta = mark[i];
    if (delta > 1.0f)
        return;
    CrestPt p = crest_point(t, i, delta, s, nxv, nyv, nzv);
    int lc = cell_of(t, p);
    pts[first[lc] + atomic_fetch_add_explicit(fill + lc, 1, memory_order_relaxed)] = p;
}

struct Df {
    float hi, lo;
};

static inline Df df_of(float a) { return Df{a, 0.0f}; }

static inline Df quick_sum(float a, float b) {
    float s = a + b;
    return Df{s, b - (s - a)};
}

static inline Df two_sum(float a, float b) {
    float s = a + b;
    float bb = s - a;
    return Df{s, (a - (s - bb)) + (b - bb)};
}

static inline Df df_add(Df a, Df b) {
    Df s = two_sum(a.hi, b.hi);
    Df t = two_sum(a.lo, b.lo);
    s.lo += t.hi;
    s = quick_sum(s.hi, s.lo);
    s.lo += t.lo;
    return quick_sum(s.hi, s.lo);
}

static inline Df df_neg(Df a) { return Df{-a.hi, -a.lo}; }

static inline Df df_sub(Df a, Df b) { return df_add(a, df_neg(b)); }

static inline Df df_mul(Df a, Df b) {
    float p = a.hi * b.hi;
    float e = fma(a.hi, b.hi, -p);
    e += a.hi * b.lo + a.lo * b.hi;
    return quick_sum(p, e);
}

static inline Df df_mulf(Df a, float b) {
    float p = a.hi * b;
    float e = fma(a.hi, b, -p);
    e += a.lo * b;
    return quick_sum(p, e);
}

static inline Df df_div(Df a, Df b) {
    float q1 = a.hi / b.hi;
    Df r = df_sub(a, df_mulf(b, q1));
    float q2 = r.hi / b.hi;
    r = df_sub(r, df_mulf(b, q2));
    float q3 = r.hi / b.hi;
    return df_add(quick_sum(q1, q2), df_of(q3));
}

static inline Df df_sqrt(Df a) {
    if (a.hi <= 0.0f)
        return df_of(0.0f);
    float s = sqrt(a.hi);
    Df r = df_sub(a, df_mul(df_of(s), df_of(s)));
    return quick_sum(s, r.hi / (2.0f * s));
}

static inline Df df_abs(Df a) { return a.hi < 0.0f ? df_neg(a) : a; }

static inline float df_value(Df a) { return a.hi + a.lo; }

static inline bool rounds_clean(Df q, float margin, float slop) {
    float f = q.hi;
    float up = nextafter(fabs(f), INFINITY) - fabs(f);
    return 0.5f * up - fabs(q.lo) > fabs(f) * margin + slop;
}

kernel void eig(device const uint *list [[buffer(0)]], device const uint *count [[buffer(1)]],
    device const float *j0 [[buffer(2)]], device const float *j1 [[buffer(3)]],
    device const float *j2 [[buffer(4)]], device const float *j3 [[buffer(5)]],
    device const float *j4 [[buffer(6)]], device const float *j5 [[buffer(7)]],
    device float *hnx [[buffer(8)]], device float *hny [[buffer(9)]],
    device float *hnz [[buffer(10)]], device const float4 *hcentre [[buffer(11)]],
    constant CrestTile &t [[buffer(12)]], device uint *flags [[buffer(13)]],
    device atomic_uint *nflag [[buffer(14)]], uint g [[thread_position_in_grid]]) {
    if (g >= count[0])
        return;
    uint i = list[g];
    uint hplane = (uint)t.hY * t.hX;
    int hz = (int)(i / hplane), hy = (int)((i / t.hX) % t.hY), hx = (int)(i % t.hX);
    Df m[3][3] = {{df_of(j0[i]), df_of(j3[i]), df_of(j4[i])},
        {df_of(j3[i]), df_of(j1[i]), df_of(j5[i])}, {df_of(j4[i]), df_of(j5[i]), df_of(j2[i])}};
    Df v[3][3] = {{df_of(1), df_of(0), df_of(0)}, {df_of(0), df_of(1), df_of(0)},
        {df_of(0), df_of(0), df_of(1)}};
    float scale = fabs(j0[i]) + fabs(j1[i]) + fabs(j2[i]);
    float slack = scale * 9.1e-13f;
    float risk = 0.0f;
    bool unsure = false;
    for (int sw = 0; sw < 16 && !unsure; sw++) {
        float off =
            df_value(df_abs(m[0][1])) + df_value(df_abs(m[0][2])) + df_value(df_abs(m[1][2]));
        if (fabs(off - 1e-18f) <= slack + 3e-24f)
            risk = fmax(risk, 1e-18f + slack);
        if (off < 1e-18f)
            break;
        for (int p = 0; p < 2; p++)
            for (int q = p + 1; q < 3; q++) {
                float mpq = fabs(df_value(m[p][q]));
                if (fabs(mpq - 1e-20f) <= slack + 3e-26f)
                    risk = fmax(risk, 1e-20f + slack);
                if (mpq < 1e-20f)
                    continue;
                Df diff = df_sub(m[q][q], m[p][p]);
                if (fabs(df_value(diff)) <= slack)
                    unsure = true;
                Df th = df_div(diff, df_mulf(m[p][q], 2.0f));
                float sg = th.hi >= 0.0f ? 1.0f : -1.0f;
                Df tt = df_div(
                    df_of(sg), df_add(df_abs(th), df_sqrt(df_add(df_mul(th, th), df_of(1.0f)))));
                Df c = df_div(df_of(1.0f), df_sqrt(df_add(df_mul(tt, tt), df_of(1.0f))));
                Df s = df_mul(tt, c);
                for (int k = 0; k < 3; k++) {
                    Df x = m[k][p], y = m[k][q];
                    m[k][p] = df_sub(df_mul(c, x), df_mul(s, y));
                    m[k][q] = df_add(df_mul(s, x), df_mul(c, y));
                }
                for (int k = 0; k < 3; k++) {
                    Df x = m[p][k], y = m[q][k];
                    m[p][k] = df_sub(df_mul(c, x), df_mul(s, y));
                    m[q][k] = df_add(df_mul(s, x), df_mul(c, y));
                }
                for (int k = 0; k < 3; k++) {
                    Df x = v[k][p], y = v[k][q];
                    v[k][p] = df_sub(df_mul(c, x), df_mul(s, y));
                    v[k][q] = df_add(df_mul(s, x), df_mul(c, y));
                }
            }
    }
    float d0 = df_value(m[0][0]), d1 = df_value(m[1][1]), d2 = df_value(m[2][2]);
    int top = 0;
    if (d1 > d0)
        top = 1;
    float dt = top ? d1 : d0;
    if (d2 > dt)
        top = 2;
    float dtop = top == 0 ? d0 : (top == 1 ? d1 : d2);
    float second = top == 0 ? fmax(d1, d2) : (top == 1 ? fmax(d0, d2) : fmax(d0, d1));
    float gap = dtop - second;
    if (!(gap > scale * 2.44e-4f) || !(scale > 0.0f) || risk / fmax(gap, 1e-30f) > 2.3e-10f)
        unsure = true;
    Df nx = v[0][top], ny = v[1][top], nz = v[2][top];
    Df l = df_sqrt(df_add(df_add(df_mul(nx, nx), df_mul(ny, ny)), df_mul(nz, nz)));
    Df ox = df_div(nx, l), oy = df_div(ny, l), oz = df_div(nz, l);
    float margin = 2.4e-10f;
    float slop = 9.2e-13f * scale / fmax(gap, 1e-30f);
    if (ox.hi == 0.0f || oy.hi == 0.0f || oz.hi == 0.0f)
        unsure = true;
    if (!(df_value(l) > 1e-6f) || !rounds_clean(ox, margin, slop) ||
        !rounds_clean(oy, margin, slop) || !rounds_clean(oz, margin, slop))
        unsure = true;
    float n0 = ox.hi, n1 = oy.hi, n2 = oz.hi;
    float4 cc = hcentre[hz];
    Df ry = df_sub(df_add(df_of((float)(t.y0 + 2 * hy)), df_of(0.5f)), Df{cc.z, cc.w});
    Df rx = df_sub(df_add(df_of((float)(t.x0 + 2 * hx)), df_of(0.5f)), Df{cc.x, cc.y});
    Df e = df_add(df_mulf(rx, n0), df_mulf(ry, n1));
    float bound =
        (fabs(n0) * (fabs(rx.hi) + fabs(cc.x)) + fabs(n1) * (fabs(ry.hi) + fabs(cc.z))) * 1e-11f;
    if (fabs(df_value(e)) <= bound)
        unsure = true;
    if (unsure) {
        flags[atomic_fetch_add_explicit(nflag, 1u, memory_order_relaxed)] = i;
        return;
    }
    if (df_value(e) < 0.0f) {
        n0 = -n0;
        n1 = -n1;
        n2 = -n2;
    }
    hnx[i] = n0;
    hny[i] = n1;
    hnz[i] = n2;
}
