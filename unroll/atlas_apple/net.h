#pragma once

#include <mlx/mlx.h>

#include <string>
#include <unordered_map>
#include <vector>

namespace atlas {

namespace mx = mlx::core;

class Net {
  public:
    Net(const std::string &weights, const std::string &rope, mx::Dtype dtype);
    mx::array band(const mx::array &ct);

  private:
    mx::array transform(const mx::array &e);
    std::vector<mx::array> skips;
    mx::array w(const std::string &name) const;
    mx::array conv(const mx::array &x, const std::string &name, int stride, bool bias) const;
    mx::array channel_norm(const mx::array &x, const std::string &name) const;
    mx::array group_norm(const mx::array &x, const std::string &name) const;
    mx::array basic(const mx::array &x, const std::string &name, int stride, bool project) const;
    mx::array block(const mx::array &x, const std::string &name, bool project) const;
    mx::array reduce(const mx::array &x, const std::string &name) const;
    mx::array up(const mx::array &x, const std::string &name) const;

  private:
    mx::array transformer(const mx::array &x, int index) const;
    mx::array embed(const mx::array &x);
    std::unordered_map<std::string, mx::array> weights_;
    mx::Dtype dtype_;
};

}
