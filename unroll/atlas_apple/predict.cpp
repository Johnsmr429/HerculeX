#include "net.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace mx = mlx::core;

#include "../volume_u8.h"

static std::vector<int64_t> positions(int64_t length, int tile, int stride) {
    std::vector<int64_t> p;
    if (length <= tile) {
        p.push_back(0);
        return p;
    }
    for (int64_t s = 0; s + tile <= length; s += stride)
        p.push_back(s);
    if (p.back() != length - tile)
        p.push_back(length - tile);
    return p;
}

int main(int argc, char **argv) {
    const char *weights = nullptr, *rope = nullptr, *ct_path = nullptr, *out_path = nullptr,
               *mask_path = nullptr;
    int64_t box[6] = {0}, mdims[3] = {0};
    int tile = 128, stride = 120, batch = 2;
    bool half = true, have_box = false;
    bool valid = true;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() { return i + 1 < argc ? argv[++i] : (char *)""; };
        if (a == "--weights")
            weights = next();
        else if (a == "--rope")
            rope = next();
        else if (a == "--ct")
            ct_path = next();
        else if (a == "--out")
            out_path = next();
        else if (a == "--mask")
            mask_path = next();
        else if (a == "--mask-dims")
            sscanf(next(), "%lld,%lld,%lld", (long long *)&mdims[0], (long long *)&mdims[1],
                (long long *)&mdims[2]);
        else if (a == "--box") {
            have_box = sscanf(next(), "%lld:%lld,%lld:%lld,%lld:%lld", (long long *)&box[0],
                           (long long *)&box[1], (long long *)&box[2], (long long *)&box[3],
                           (long long *)&box[4], (long long *)&box[5]) == 6;
            valid = valid && have_box;
        } else if (a == "--stride")
            stride = atoi(next());
        else if (a == "--batch")
            batch = atoi(next());
        else if (a == "--fp32")
            half = false;
        else
            valid = false;
    }
    if (!valid || !weights || !rope || !ct_path || !out_path || stride < 1 || stride > tile ||
        batch < 1 || batch > 64) {
        fprintf(stderr,
            "usage: atlas-predict --weights W --rope R --ct CT.npy --out SURFACE.npy [--box "
            "z0:z1,y0:y1,x0:x1 --mask MASK.u8 --mask-dims Z,Y,X] [--stride 120] [--batch 2] "
            "[--fp32]\n");
        return 2;
    }
    VolumeU8 ct = {}, out = {};
    if (!volume_u8_open(ct_path, &ct, false)) {
        fprintf(stderr, "atlas: cannot read %s\n", ct_path);
        return 1;
    }
    if ((have_box &&
            (box[0] < 0 || box[2] < 0 || box[4] < 0 || box[1] - box[0] != ct.shape[0] ||
                box[3] - box[2] != ct.shape[1] || box[5] - box[4] != ct.shape[2])) ||
        (mask_path && (!have_box || mdims[0] < 1 || mdims[1] < 1 || mdims[2] < 1))) {
        fprintf(stderr, "atlas: invalid box or mask dimensions\n");
        return 2;
    }
    if (!volume_u8_create(out_path, ct.shape) || !volume_u8_open(out_path, &out, true)) {
        fprintf(stderr, "atlas: cannot create %s\n", out_path);
        return 1;
    }
    std::vector<uint8_t> mask;
    if (mask_path && have_box && mdims[0] > 0) {
        FILE *f = fopen(mask_path, "rb");
        mask.resize((size_t)(mdims[0] * mdims[1] * mdims[2]));
        if (!f || fread(mask.data(), 1, mask.size(), f) != mask.size()) {
            fprintf(stderr, "atlas: cannot read mask %s\n", mask_path);
            return 1;
        }
        fclose(f);
    }
    auto masked = [&](int64_t z, int64_t y, int64_t x) -> bool {
        if (mask.empty())
            return true;
        int64_t mz = std::min((box[0] + z) / 16, mdims[0] - 1),
                my = std::min((box[2] + y) / 16, mdims[1] - 1),
                mx_ = std::min((box[4] + x) / 16, mdims[2] - 1);
        return mask[(size_t)((mz * mdims[1] + my) * mdims[2] + mx_)] != 0;
    };
    auto tile_needed = [&](int64_t z0, int64_t y0, int64_t x0) -> bool {
        if (mask.empty())
            return true;
        int64_t z1 = std::min(z0 + tile, ct.shape[0]), y1 = std::min(y0 + tile, ct.shape[1]),
                x1 = std::min(x0 + tile, ct.shape[2]);
        for (int64_t z = z0; z < z1; z += 16 - (z + box[0]) % 16)
            for (int64_t y = y0; y < y1; y += 16 - (y + box[2]) % 16)
                for (int64_t x = x0; x < x1; x += 16 - (x + box[4]) % 16)
                    if (masked(z, y, x))
                        return true;
        return false;
    };
    std::vector<float> ramp(tile, 1.0f);
    int overlap = tile - stride;
    for (int i = 0; i < overlap; i++) {
        float t = ((float)i + 0.5f) / (float)overlap;
        float e = 0.5f - 0.5f * cosf((float)M_PI * t);
        ramp[i] = e;
        ramp[tile - 1 - i] = e;
    }
    mx::set_cache_limit((size_t)256 << 20);
    atlas::Net net(weights, rope, half ? mx::float16 : mx::float32);
    auto forward =
        mx::compile(std::function<std::vector<mx::array>(const std::vector<mx::array> &)>(
            [&](const std::vector<mx::array> &in) {
                return std::vector<mx::array>{mx::sigmoid(net.band(in[0]))};
            }));
    auto zs = positions(ct.shape[0], tile, stride), ys = positions(ct.shape[1], tile, stride),
         xs = positions(ct.shape[2], tile, stride);
    int64_t Y = ct.shape[1], T = tile;
    size_t band = (size_t)T * Y * T;
    std::vector<float> acc(band), wacc(band), zacc(band), zw(band);
    int64_t CW = 1;
    for (size_t i = 0; i + 1 < xs.size(); i++)
        CW = std::max<int64_t>(CW, xs[i] + T - xs[i + 1]);
    std::vector<float> xacc((size_t)ct.shape[0] * Y * CW, 0.0f),
        xw((size_t)ct.shape[0] * Y * CW, 0.0f);
    std::vector<uint8_t> crops((size_t)batch * T * T * T);
    int64_t done = 0, skipped = 0, total = (int64_t)(zs.size() * ys.size() * xs.size());
    auto started = std::chrono::steady_clock::now();
    for (size_t xi = 0; xi < xs.size(); xi++) {
        int64_t x0 = xs[xi], nx = xi + 1 < xs.size() ? xs[xi + 1] : x0 + T;
        int64_t prev_x_end = xi ? xs[xi - 1] + T : x0;
        int64_t zcarry = 0;
        for (size_t zi = 0; zi < zs.size(); zi++) {
            int64_t z0 = zs[zi], nz = zi + 1 < zs.size() ? zs[zi + 1] : z0 + T;
            std::fill(acc.begin(), acc.end(), 0.0f);
            std::fill(wacc.begin(), wacc.end(), 0.0f);
            if (zcarry > 0) {
                memcpy(acc.data(), zacc.data(), (size_t)zcarry * Y * T * sizeof(float));
                memcpy(wacc.data(), zw.data(), (size_t)zcarry * Y * T * sizeof(float));
            }
            int64_t final_z = std::min(nz, std::min(z0 + T, ct.shape[0]));
            int64_t carry_x = std::max<int64_t>(0, prev_x_end - x0);
            for (int64_t z = z0; z < final_z; z++)
                for (int64_t y = 0; y < Y; y++)
                    for (int64_t c = 0; c < carry_x; c++) {
                        size_t from = ((size_t)z * Y + y) * CW + c,
                               to = ((size_t)(z - z0) * Y + y) * T + c;
                        acc[to] += xacc[from];
                        wacc[to] += xw[from];
                        xacc[from] = xw[from] = 0.0f;
                    }
            std::vector<int64_t> pending;
            std::vector<int64_t> waiting;
            mx::array inflight = mx::array(0.0f);
            auto settle = [&]() {
                if (waiting.empty())
                    return;
                mx::eval(inflight);
                const float *p = inflight.data<float>();
                for (size_t k = 0; k < waiting.size(); k++) {
                    int64_t y0 = waiting[k];
                    const float *q = p + k * T * T * T;
                    int64_t zl = std::min(T, ct.shape[0] - z0), yl = std::min(T, Y - y0),
                            xl = std::min(T, ct.shape[2] - x0);
                    dispatch_apply((size_t)zl,
                        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t dz) {
                          for (int64_t dy = 0; dy < yl; dy++) {
                              float wzy = ramp[dz] * ramp[dy];
                              float *a = acc.data() + ((size_t)dz * Y + y0 + dy) * T;
                              float *w = wacc.data() + ((size_t)dz * Y + y0 + dy) * T;
                              const float *src = q + ((size_t)dz * T + dy) * T;
                              for (int64_t dx = 0; dx < xl; dx++) {
                                  float wt = wzy * ramp[dx];
                                  a[dx] += wt * src[dx];
                                  w[dx] += wt;
                              }
                          }
                        });
                }
                done += (int64_t)waiting.size();
                waiting.clear();
            };
            auto flush = [&]() {
                if (pending.empty())
                    return;
                int n = (int)pending.size();
                mx::array in = mx::array(crops.data(), {n, (int)T, (int)T, (int)T}, mx::uint8);
                mx::array next = mx::astype(forward({in})[0], mx::float32);
                mx::async_eval(next);
                settle();
                inflight = next;
                waiting = pending;
                pending.clear();
            };
            for (size_t yi = 0; yi < ys.size(); yi++) {
                int64_t y0 = ys[yi];
                if (!tile_needed(z0, y0, x0)) {
                    skipped++;
                    continue;
                }
                uint8_t *dst = crops.data() + pending.size() * T * T * T;
                dispatch_apply((size_t)T, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                    ^(size_t dz) {
                      int64_t z = std::min<int64_t>(z0 + (int64_t)dz, ct.shape[0] - 1);
                      for (int64_t dy = 0; dy < T; dy++) {
                          int64_t y = std::min(y0 + dy, Y - 1);
                          const uint8_t *row = ct.data + ((size_t)z * Y + y) * ct.shape[2];
                          uint8_t *o = dst + ((size_t)dz * T + dy) * T;
                          int64_t xl = std::min(T, ct.shape[2] - x0);
                          memcpy(o, row + x0, (size_t)xl);
                          for (int64_t dx = xl; dx < T; dx++)
                              o[dx] = row[ct.shape[2] - 1];
                      }
                    });
                pending.push_back(y0);
                if ((int)pending.size() == batch)
                    flush();
            }
            flush();
            settle();
            int64_t final_x = std::min(nx, std::min(x0 + T, ct.shape[2]));
            for (int64_t z = z0; z < final_z; z++)
                for (int64_t y = 0; y < Y; y++) {
                    size_t base = ((size_t)(z - z0) * Y + y) * T;
                    uint8_t *o = out.data + ((size_t)z * Y + y) * ct.shape[2];
                    for (int64_t x = x0; x < final_x; x++) {
                        float wv = wacc[base + (x - x0)];
                        float v = wv > 0.0f ? acc[base + (x - x0)] / wv : 0.0f;
                        v = rintf(fminf(fmaxf(v * 255.0f, 0.0f), 255.0f));
                        o[x] = masked(z, y, x) ? (uint8_t)v : 0;
                    }
                    for (int64_t x = final_x; x < std::min(x0 + T, ct.shape[2]); x++) {
                        size_t to = ((size_t)z * Y + y) * CW + (x - nx);
                        xacc[to] += acc[base + (x - x0)];
                        xw[to] += wacc[base + (x - x0)];
                    }
                }
            zcarry = std::max<int64_t>(0, std::min(z0 + T, ct.shape[0]) - nz);
            if (zcarry > 0) {
                memcpy(zacc.data(), acc.data() + (size_t)(nz - z0) * Y * T,
                    (size_t)zcarry * Y * T * sizeof(float));
                memcpy(zw.data(), wacc.data() + (size_t)(nz - z0) * Y * T,
                    (size_t)zcarry * Y * T * sizeof(float));
            }
            double el =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
            fprintf(stderr,
                "atlas: column %zu/%zu band %zu/%zu: %lld tiles (%lld skipped of %lld) %.0fs\n",
                xi + 1, xs.size(), zi + 1, zs.size(), (long long)done, (long long)skipped,
                (long long)total, el);
        }
    }
    msync(out.data - out.offset, out.bytes, MS_SYNC);
    double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    printf("atlas: %lld tiles (%lld skipped) in %.1fs, %.2fs per tile -> %s\n", (long long)done,
        (long long)skipped, el, done ? el / (double)done : 0.0, out_path);
    return 0;
}
