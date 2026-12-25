// SPDX-License-Identifier: MIT

#include "experts-file.hpp"

#include "gguf.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <map>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace {

constexpr uint32_t kVersion = 1;
constexpr size_t kFingerprintBytes = 1 << 20;
constexpr const char * kStackSuffix = "_exps.weight";
constexpr const char * kScaleSuffix = ".ffn_exps.scale";

uint64_t fnv1a(const uint8_t * data, size_t size)
{
    uint64_t hash = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < size; ++i) {
        hash = (hash ^ data[i]) * 0x100000001b3ull;
    }
    return hash;
}

// "blk.N" of "blk.N.ffn_<part>_exps.weight" and the part, or empty strings
std::pair<std::string, std::string> layer_and_part(const std::string & name)
{
    const size_t dot = name.find(".ffn_"), end = name.rfind(kStackSuffix);
    if (name.compare(0, 4, "blk.") != 0 || dot == std::string::npos || end == std::string::npos || end < dot + 5 ||
        end + std::strlen(kStackSuffix) != name.size()) {
        return {};
    }
    return { name.substr(0, dot), name.substr(dot + 5, end - dot - 5) };
}

struct gguf_file {
    ggml_context * tensors = nullptr;
    gguf_context * gguf = nullptr;
    ~gguf_file()
    {
        if (gguf != nullptr) {
            gguf_free(gguf);
        }
        if (tensors != nullptr) {
            ggml_free(tensors);
        }
    }
    // the key's id if it has this type (an array's elements: `element`), else -1
    int64_t key(const char * name, gguf_type type, gguf_type element = GGUF_TYPE_COUNT) const
    {
        const int64_t id = gguf_find_key(gguf, name);
        const bool ok = id >= 0 && gguf_get_kv_type(gguf, id) == type &&
                        (type != GGUF_TYPE_ARRAY || gguf_get_arr_type(gguf, id) == element);
        return ok ? id : -1;
    }
    std::string text(const char * name) const
    {
        const int64_t id = key(name, GGUF_TYPE_STRING);
        return id < 0 ? std::string() : gguf_get_val_str(gguf, id);
    }
};

}  // namespace

std::unique_ptr<ggml_metalium_experts_file> ggml_metalium_experts_file::open(const std::string & path, std::string & error)
{
    std::unique_ptr<ggml_metalium_experts_file> file(new ggml_metalium_experts_file());
    file->path_ = path;
    const std::string reason = file->load();
    if (!reason.empty()) {
        error = "experts file " + path + ": " + reason;
        return nullptr;
    }
    return file;
}

ggml_metalium_experts_file::~ggml_metalium_experts_file()
{
    if (map_ != nullptr) {
        munmap(map_, map_bytes_);
    }
}

std::string ggml_metalium_experts_file::load()
{
    const int fd = ::open(path_.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        return std::strerror(errno);
    }
    struct stat status = {};
    if (fstat(fd, &status) == 0 && S_ISREG(status.st_mode) && status.st_size > 0) {
        void * map = mmap(nullptr, (size_t) status.st_size, PROT_READ, MAP_SHARED, fd, 0);
        if (map != MAP_FAILED) {
            map_ = map;
            map_bytes_ = (size_t) status.st_size;
        }
    }
    ::close(fd);
    if (map_ == nullptr) {
        return "not a readable file";
    }

    gguf_file in;
    in.gguf = gguf_init_from_file(path_.c_str(), { /*no_alloc=*/true, &in.tensors });
    if (in.gguf == nullptr) {
        return "not a GGUF file, or a damaged one";
    }
    const std::string arch = in.text("general.architecture");
    if (arch != "card-experts") {
        return "not an experts file (general.architecture is '" + arch + "')";
    }
    const int64_t version = in.key("card_experts.version", GGUF_TYPE_UINT32);
    if (version < 0) {
        return "no version";
    }
    if (gguf_get_val_u32(in.gguf, version) != kVersion) {
        return "version " + std::to_string(gguf_get_val_u32(in.gguf, version)) + ", this build reads " + std::to_string(kVersion);
    }
    source_ = in.text("card_experts.source");
    model_ = in.text("card_experts.model");

    const int64_t names = in.key("card_experts.names", GGUF_TYPE_ARRAY, GGUF_TYPE_STRING);
    const size_t count = names < 0 ? 0 : gguf_get_arr_n(in.gguf, names);
    if (count == 0) {
        return "no expert stacks (card_experts.names)";
    }
    struct { const char * name; gguf_type type; size_t each; int64_t id; } arrays[] = {
        { "card_experts.formats", GGUF_TYPE_STRING, 1, -1 },
        { "card_experts.fingerprints", GGUF_TYPE_UINT64, 1, -1 },
        { "card_experts.shapes", GGUF_TYPE_INT64, 3, -1 },
    };
    for (auto & array : arrays) {
        array.id = in.key(array.name, GGUF_TYPE_ARRAY, array.type);
        if (array.id < 0 || gguf_get_arr_n(in.gguf, array.id) != array.each * count) {
            return std::string(array.name) + " does not have " + std::to_string(array.each) + " per stack";
        }
    }

    // a tensor's bytes in the map, or nullptr past its end
    const auto bytes_of = [&](int64_t id) -> const uint8_t * {
        const size_t start = gguf_get_data_offset(in.gguf) + gguf_get_tensor_offset(in.gguf, id), size = gguf_get_tensor_size(in.gguf, id);
        return start <= map_bytes_ && size <= map_bytes_ - start ? static_cast<const uint8_t *>(map_) + start : nullptr;
    };
    std::map<std::string, std::vector<std::string>> parts;   // of each layer
    std::map<std::string, int64_t> layer_experts;
    std::map<std::string, ggml_metalium_store> layer_store;
    for (size_t i = 0; i < count; ++i) {
        ggml_metalium_experts_stack stack;
        stack.name = gguf_get_arr_str(in.gguf, names, i);
        const auto [layer, part] = layer_and_part(stack.name);
        if (layer.empty() || (part != "gate_up" && part != "gate" && part != "up" && part != "down") || find(stack.name) != nullptr) {
            return "'" + stack.name + "' is not an expert stack's name, or is there twice";
        }
        const std::string format = gguf_get_arr_str(in.gguf, arrays[0].id, i);
        if (format == ggml_metalium_store_name(ggml_metalium_store::bfloat8_b)) {
            stack.store = ggml_metalium_store::bfloat8_b;
        } else if (format != ggml_metalium_store_name(ggml_metalium_store::bfloat4_b)) {
            return stack.name + ": format " + format + ", this build reads BFLOAT4_B and BFLOAT8_B";
        }
        stack.fingerprint = static_cast<const uint64_t *>(gguf_get_arr_data(in.gguf, arrays[1].id))[i];
        const int64_t * shape = static_cast<const int64_t *>(gguf_get_arr_data(in.gguf, arrays[2].id)) + 3 * i;
        stack.k = shape[0];
        stack.n = shape[1];
        stack.experts = shape[2];
        const int64_t id = gguf_find_tensor(in.gguf, stack.name.c_str());
        if (id < 0) {
            return stack.name + ": no tiles";
        }
        const int64_t * ne = gguf_get_tensor_ne(in.gguf, id);
        const int64_t tile_bytes = (int64_t) ggml_metalium_store_tile_bytes(stack.store);
        if (stack.k <= 0 || stack.n <= 0 || stack.experts <= 0 || stack.k % 32 != 0 || stack.n % 32 != 0 ||
            gguf_get_tensor_type(in.gguf, id) != GGML_TYPE_I8 || ne[0] % tile_bytes != 0 || ne[0] / tile_bytes != stack.n / 32 ||
            ne[1] != stack.k / 32 || ne[2] != stack.experts || ne[3] != 1) {
            return stack.name + ": its tiles do not have the size of its shape";
        }
        stack.tiles = bytes_of(id);
        stack.bytes = gguf_get_tensor_size(in.gguf, id);
        if (stack.tiles == nullptr) {
            return "cut short: " + stack.name + " ends past the file's end";
        }
        const auto [known, first] = layer_experts.emplace(layer, stack.experts);
        if (!first && known->second != stack.experts) {
            return layer + ": its stacks have different numbers of experts";
        }
        if (layer_store.emplace(layer, stack.store).first->second != stack.store) {
            return layer + ": its stacks have different formats";
        }
        parts[layer].push_back(part);
        stacks_.push_back(std::move(stack));
    }
    for (auto & [layer, have] : parts) {
        std::sort(have.begin(), have.end());
        if (have != std::vector<std::string>{ "down", "gate_up" } && have != std::vector<std::string>{ "down", "gate", "up" }) {
            return layer + ": not all of the layer's expert stacks are in the file";
        }
    }

    for (int64_t id = 0; id < gguf_get_n_tensors(in.gguf); ++id) {
        const std::string name = gguf_get_tensor_name(in.gguf, id);
        if (find(name) != nullptr) {
            continue;
        }
        const size_t suffix = name.rfind(kScaleSuffix);
        const std::string layer = suffix == std::string::npos ? std::string() : name.substr(0, suffix);
        const auto experts = layer_experts.find(layer);
        if (experts == layer_experts.end() || suffix + std::strlen(kScaleSuffix) != name.size()) {
            return "'" + name + "' belongs to no expert stack of the file";
        }
        const int64_t * ne = gguf_get_tensor_ne(in.gguf, id);
        if (gguf_get_tensor_type(in.gguf, id) != GGML_TYPE_F32 || ne[0] != 2 || ne[1] != experts->second || ne[2] != 1 || ne[3] != 1) {
            return name + ": not two factors for each of " + std::to_string(experts->second) + " experts";
        }
        const float * scales = reinterpret_cast<const float *>(bytes_of(id));
        if (scales == nullptr) {
            return "cut short: " + name + " ends past the file's end";
        }
        for (int64_t i = 0; i < 2 * experts->second; ++i) {
            if (!std::isfinite(scales[i]) || scales[i] <= 0.0f) {
                return name + ": expert " + std::to_string(i / 2) + " has a factor that is not a positive number";
            }
        }
        for (auto & stack : stacks_) {
            if (layer_and_part(stack.name).first == layer) {
                stack.scales = scales;
            }
        }
    }
    return {};
}

const ggml_metalium_experts_stack * ggml_metalium_experts_file::find(std::string_view name) const
{
    const auto it = std::find_if(stacks_.begin(), stacks_.end(), [&](const auto & stack) { return stack.name == name; });
    return it == stacks_.end() ? nullptr : &*it;
}

std::optional<std::string> ggml_metalium_experts_file::refusal(const ggml_metalium_experts_stack & stack, const int64_t * ne,
                                                               const void * data, size_t size) const
{
    if (ne[0] != stack.k || ne[1] != stack.n || ne[2] != stack.experts || ne[3] != 1) {
        return "experts file " + path_ + ": the model's " + stack.name + " has shape " + std::to_string(ne[0]) + " x " +
               std::to_string(ne[1]) + " x " + std::to_string(ne[2]) + ", the file's " + std::to_string(stack.k) + " x " +
               std::to_string(stack.n) + " x " + std::to_string(stack.experts) + " (it was made for " + model_ + ")";
    }
    if (fnv1a(static_cast<const uint8_t *>(data), std::min(size, kFingerprintBytes)) != stack.fingerprint) {
        return "experts file " + path_ + " was made for another model file, " + model_ + ": this model's " + stack.name +
               " has other contents";
    }
    return std::nullopt;
}
