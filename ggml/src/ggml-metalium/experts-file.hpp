// SPDX-License-Identifier: MIT

#pragma once

// An experts file: expert stacks of one GGUF model as device tiles, optionally with two scale factors per expert.
// A GGUF container (general.architecture "card-experts"); depends on ggml only. The layout:
//   card_experts.version u32 1, .source and .model strings, and per covered stack one entry of .names, .formats
//   ("BFLOAT4_B" or "BFLOAT8_B", one for a layer), .fingerprints (u64: FNV-1a over the first MiB of the model's own tensor data) and three of .shapes
//   (i64: K inputs, N outputs, E experts)
//   per stack a tensor of its name, I8 [tile bytes * N/32, K/32, E]: tile (e, k, n) in that order, rows are inputs
//   blk.N.ffn_exps.scale, F32 [2, E]: per expert the factor of gate and up before the activation, then its output's

#include "policy-storage.hpp"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

struct ggml_metalium_experts_stack {
    std::string name;
    ggml_metalium_store store = ggml_metalium_store::bfloat4_b;
    int64_t k = 0, n = 0, experts = 0;
    uint64_t fingerprint = 0;
    const uint8_t * tiles = nullptr;   // mapped, [E, K, N] tiles
    size_t bytes = 0;
    const float * scales = nullptr;    // mapped, two per expert, or nullptr
};

class ggml_metalium_experts_file {
public:
    // nullptr with the path and the reason in `error` unless the whole file is sound
    static std::unique_ptr<ggml_metalium_experts_file> open(const std::string & path, std::string & error);
    ~ggml_metalium_experts_file();
    ggml_metalium_experts_file(const ggml_metalium_experts_file &) = delete;
    ggml_metalium_experts_file & operator=(const ggml_metalium_experts_file &) = delete;

    const ggml_metalium_experts_stack * find(std::string_view name) const;
    const std::vector<ggml_metalium_experts_stack> & stacks() const { return stacks_; }
    const std::string & path() const { return path_; }
    const std::string & source() const { return source_; }
    const std::string & model() const { return model_; }

    // Why `stack` does not belong to the model's tensor of shape `ne` and bytes `data`, or nullopt.
    std::optional<std::string> refusal(const ggml_metalium_experts_stack & stack, const int64_t * ne, const void * data, size_t size) const;

private:
    ggml_metalium_experts_file() = default;
    std::string load();   // the reason it is refused, or empty

    std::string path_, source_, model_;
    std::vector<ggml_metalium_experts_stack> stacks_;
    void * map_ = nullptr;
    size_t map_bytes_ = 0;
};
