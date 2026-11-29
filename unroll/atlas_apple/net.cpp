#include "net.h"

#include <cmath>
#include <stdexcept>
#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace atlas {

static const int HEADS = 10, DIM = 480, HEAD = 48, PREFIX = 5, HIDDEN = 3456;

Net::Net(const std::string &weights, const std::string &rope, mx::Dtype dtype) : dtype_(dtype) {
    auto loaded = mx::load_safetensors(weights).first;
    for (auto &[name, value] : loaded) {
        mx::array v = value;
        bool is_up = name.find("decoder.up") == 0 && name.size() > 7 &&
            name.substr(name.size() - 7) == ".weight";
        if (is_up) {
            int in = v.shape(0), out = v.shape(1);
            v = mx::reshape(mx::transpose(v, {0, 2, 3, 4, 1}), {in, 8 * out});
        } else if (v.ndim() == 5) {
            v = mx::transpose(v, {0, 2, 3, 4, 1});
        }
        weights_.emplace(name, mx::astype(v, dtype_));
    }
    auto tables = mx::load_safetensors(rope).first;
    for (int i = 0; i < 10; i++) {
        mx::array sin = tables.at("block" + std::to_string(i) + ".sin");
        mx::array cos = tables.at("block" + std::to_string(i) + ".cos");
        mx::array half = mx::split(sin, 2, -1)[0];
        mx::array signed_sin = mx::concatenate({mx::negative(half), mx::split(sin, 2, -1)[1]}, -1);
        weights_.emplace("rope" + std::to_string(i) + ".cos", mx::astype(cos, mx::float32));
        weights_.emplace("rope" + std::to_string(i) + ".sin", mx::astype(signed_sin, mx::float32));
    }
    std::vector<mx::array> all;
    for (auto &[name, value] : weights_)
        all.push_back(value);
    mx::eval(all);
}

mx::array Net::w(const std::string &name) const {
    auto it = weights_.find(name);
    if (it == weights_.end())
        throw std::runtime_error("atlas: missing weight " + name);
    return it->second;
}

mx::array Net::conv(const mx::array &x, const std::string &name, int stride, bool bias) const {
    mx::array k = w(name + ".weight");
    int pad = k.shape(1) / 2;
    mx::array y = mx::conv3d(x, k, {stride, stride, stride}, {pad, pad, pad});
    if (bias)
        y = mx::add(y, w(name + ".bias"));
    return y;
}

mx::array Net::channel_norm(const mx::array &x, const std::string &name) const {
    return mx::fast::layer_norm(x, w(name + ".weight"), w(name + ".bias"), 1e-6f);
}

mx::array Net::group_norm(const mx::array &x, const std::string &name) const {
    auto s = x.shape();
    int c = s.back();
    mx::array f = mx::reshape(mx::astype(x, mx::float32), {s[0], -1, 8, c / 8});
    mx::array mean = mx::mean(f, std::vector<int>{1, 3}, true);
    mx::array centered = mx::subtract(f, mean);
    mx::array var = mx::mean(mx::square(centered), std::vector<int>{1, 3}, true);
    mx::array y = mx::multiply(centered, mx::rsqrt(mx::add(var, mx::array(1e-5f))));
    y = mx::reshape(y, s);
    y = mx::add(mx::multiply(y, mx::astype(w(name + ".weight"), mx::float32)),
        mx::astype(w(name + ".bias"), mx::float32));
    return mx::astype(y, dtype_);
}

static mx::array relu(const mx::array &x) { return mx::maximum(x, mx::array(0.0f, x.dtype())); }

static mx::array silu(const mx::array &x) { return mx::multiply(x, mx::sigmoid(x)); }

mx::array Net::basic(const mx::array &x, const std::string &name, int stride, bool project) const {
    mx::array residual = x;
    if (project) {
        auto s = x.shape();
        mx::array pooled =
            mx::mean(mx::reshape(x, {s[0], s[1] / 2, 2, s[2] / 2, 2, s[3] / 2, 2, s[4]}),
                std::vector<int>{2, 4, 6});
        residual =
            channel_norm(conv(pooled, name + ".skip.1.conv", 1, false), name + ".skip.1.norm");
    }
    mx::array y =
        relu(channel_norm(conv(x, name + ".conv1.conv", stride, false), name + ".conv1.norm"));
    y = channel_norm(conv(y, name + ".conv2.conv", 1, false), name + ".conv2.norm");
    return relu(mx::add(y, residual));
}

mx::array Net::block(const mx::array &x, const std::string &name, bool project) const {
    mx::array y = silu(group_norm(conv(x, name + ".first", 1, false), name + ".norm_first"));
    y = group_norm(conv(y, name + ".second", 1, false), name + ".norm_second");
    mx::array residual = project ? conv(x, name + ".skip", 1, false) : x;
    return silu(mx::add(y, residual));
}

mx::array Net::reduce(const mx::array &x, const std::string &name) const {
    return silu(group_norm(conv(x, name + ".0", 1, false), name + ".1"));
}

mx::array Net::up(const mx::array &x, const std::string &name) const {
    auto s = x.shape();
    mx::array b = w(name + ".bias");
    int out = b.shape(0);
    mx::array y = mx::matmul(x, w(name + ".weight"));
    y = mx::reshape(y, {s[0], s[1], s[2], s[3], 2, 2, 2, out});
    y = mx::transpose(y, {0, 1, 4, 2, 5, 3, 6, 7});
    y = mx::reshape(y, {s[0], 2 * s[1], 2 * s[2], 2 * s[3], out});
    return mx::add(y, b);
}

mx::array Net::embed(const mx::array &x) {
    const std::string p = "backbone.down_projection.";
    mx::array y =
        relu(channel_norm(conv(x, p + "stem.convs.0.conv", 1, true), p + "stem.convs.0.norm"));
    skips.clear();
    y = basic(y, p + "stages.0.blocks.0", 1, false);
    skips.push_back(y);
    y = basic(y, p + "stages.1.blocks.0", 2, true);
    y = basic(y, p + "stages.1.blocks.1", 1, false);
    skips.push_back(y);
    y = basic(y, p + "stages.2.blocks.0", 2, true);
    y = basic(y, p + "stages.2.blocks.1", 1, false);
    skips.push_back(y);
    y = basic(y, p + "stages.3.blocks.0", 2, true);
    return conv(y, p + "final_proj", 1, true);
}

mx::array Net::transformer(const mx::array &x, int index) const {
    const std::string p = "backbone.blocks." + std::to_string(index) + ".";
    int b = x.shape(0), n = x.shape(1);
    mx::array h = mx::fast::layer_norm(x, w(p + "norm1.weight"), w(p + "norm1.bias"), 1e-5f);
    mx::array qkv = mx::matmul(h, mx::transpose(w(p + "attn.qkv.weight")));
    qkv = mx::transpose(mx::reshape(qkv, {b, n, 3, HEADS, HEAD}), {2, 0, 3, 1, 4});
    auto parts = mx::split(qkv, 3, 0);
    mx::array q = mx::squeeze(parts[0], 0), k = mx::squeeze(parts[1], 0),
              v = mx::squeeze(parts[2], 0);
    q = mx::fast::rms_norm(q, w(p + "attn.q_norm.weight"), 1e-6f);
    k = mx::fast::rms_norm(k, w(p + "attn.k_norm.weight"), 1e-6f);
    mx::array cos = w("rope" + std::to_string(index) + ".cos");
    mx::array sin = w("rope" + std::to_string(index) + ".sin");
    auto rotate = [&](const mx::array &t) {
        auto pieces = mx::split(t, mx::Shape{PREFIX}, 2);
        mx::array body = mx::astype(pieces[1], mx::float32);
        auto halves = mx::split(body, 2, -1);
        mx::array turned = mx::concatenate({halves[1], halves[0]}, -1);
        mx::array spun = mx::add(mx::multiply(body, cos), mx::multiply(turned, sin));
        return mx::concatenate({pieces[0], mx::astype(spun, dtype_)}, 2);
    };
    q = rotate(q);
    k = rotate(k);
    mx::array a = mx::fast::scaled_dot_product_attention(q, k, v, 1.0f / std::sqrt((float)HEAD));
    a = mx::reshape(mx::transpose(a, {0, 2, 1, 3}), {b, n, DIM});
    a = mx::add(mx::matmul(a, mx::transpose(w(p + "attn.proj.weight"))), w(p + "attn.proj.bias"));
    mx::array y = mx::add(x, mx::multiply(w(p + "gamma_1"), a));
    h = mx::fast::layer_norm(y, w(p + "norm2.weight"), w(p + "norm2.bias"), 1e-5f);
    mx::array m =
        mx::add(mx::matmul(h, mx::transpose(w(p + "mlp.fc1.weight"))), w(p + "mlp.fc1.bias"));
    auto gate = mx::split(m, mx::Shape{HIDDEN}, -1);
    m = mx::multiply(silu(gate[0]), gate[1]);
    m = mx::add(mx::matmul(m, mx::transpose(w(p + "mlp.fc2.weight"))), w(p + "mlp.fc2.bias"));
    return mx::add(y, mx::multiply(w(p + "gamma_2"), m));
}

static mx::array standardise(const mx::array &ct) {
    int b = ct.shape(0);
    mx::array f = mx::astype(ct, mx::float32);
    mx::array flat = mx::reshape(f, {b, -1});
    mx::array mean = mx::mean(flat, 1, true);
    mx::array var = mx::var(flat, 1, true, 1);
    mx::array std = mx::maximum(mx::sqrt(var), mx::array(1.0f));
    mx::array y = mx::divide(mx::subtract(flat, mean), std);
    return mx::reshape(y, {ct.shape(0), ct.shape(1), ct.shape(2), ct.shape(3), 1});
}

mx::array Net::transform(const mx::array &e) {
    int b = e.shape(0);
    mx::array t = mx::reshape(e, {b, -1, DIM});
    mx::array prefix = mx::concatenate({w("backbone.cls_token"), w("backbone.reg_token")}, 1);
    prefix = mx::broadcast_to(prefix, {b, PREFIX, DIM});
    mx::array y = mx::concatenate({prefix, t}, 1);
    for (int i = 0; i < 10; i++)
        y = transformer(y, i);
    mx::array patches = mx::split(y, mx::Shape{PREFIX}, 1)[1];
    return mx::fast::layer_norm(patches, w("backbone.norm.weight"), w("backbone.norm.bias"), 1e-5f);
}

static void stage(const char *name, std::vector<mx::array> xs) {
    static bool on = getenv("ATLAS_PROFILE") != nullptr;
    static auto last = std::chrono::steady_clock::now();
    if (!on)
        return;
    mx::eval(xs);
    auto now = std::chrono::steady_clock::now();
    fprintf(stderr, "atlas: %s %.3fs\n", name, std::chrono::duration<double>(now - last).count());
    last = now;
}

mx::array Net::band(const mx::array &ct) {
    stage("start", {ct});
    mx::array x = mx::astype(standardise(ct), dtype_);
    mx::array e0 = embed(x);
    stage("embed", {e0, skips[0], skips[1], skips[2]});
    mx::array t = transform(e0);
    stage("transformer", {t});
    int b = t.shape(0), side = ct.shape(1) / 8;
    t = mx::reshape(t, {b, side, ct.shape(2) / 8, ct.shape(3) / 8, DIM});
    mx::array y = block(reduce(t, "decoder.tokens"), "decoder.bottom", false);
    y = block(mx::concatenate({up(y, "decoder.up2"), reduce(skips[2], "decoder.skip2")}, -1),
        "decoder.block2", true);
    y = block(mx::concatenate({up(y, "decoder.up1"), reduce(skips[1], "decoder.skip1")}, -1),
        "decoder.block1", true);
    stage("decoder 64", {y});
    mx::array cat0 =
        mx::concatenate({up(y, "decoder.up0"), reduce(skips[0], "decoder.skip0"), x}, -1);
    stage("decoder cat0", {cat0});
    y = block(cat0, "decoder.block0", true);
    stage("decoder low", {y});
    y = block(y, "decoder.refine", false);
    mx::array out = mx::astype(conv(y, "decoder.band", 1, true), mx::float32);
    stage("decoder full", {out});
    return out;
}

}
