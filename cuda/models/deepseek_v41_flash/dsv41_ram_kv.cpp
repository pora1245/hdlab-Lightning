#include "dsv41_ram_kv.hpp"
#include "dsv41_snapshot.hpp"
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <system_error>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/vfs.h>
#include <linux/magic.h>
#include <unistd.h>

namespace hdlab::dsv41 {

RamKvWarehouse::RamKvWarehouse(KvVariant variant, size_t budget_bytes, size_t page_bytes, int root_pages,
                               std::span<uint8_t> hot, std::span<uint8_t> staging, Copy copy, void* context, Sync sync)
    : variant_(variant), bytes_(page_bytes), roots_(root_pages), cold_cursor_(roots_), hot_cursor_(roots_),
      hot_(hot), ring_(staging), copy_(copy), context_(context), sync_(sync) {
    const long granularity = sysconf(_SC_PAGESIZE);
    if (granularity <= 0 || !bytes_ || !copy_ || ring_.size() < bytes_ ||
        ring_.size() > max_staging_bytes || roots_ < 0 || roots_ > max_physical_pages ||
        variant.tokens < 0 || variant.tokens > max_physical_pages * tokens_per_page)
        throw std::invalid_argument("invalid RAM KV configuration");
    // Align each frame so a hole punch cannot affect either neighbor.
    const size_t unit = size_t(granularity);
    stride_ = (bytes_ + unit - 1) / unit * unit;
    const int cold_count = int(std::min<size_t>(budget_bytes / stride_, max_physical_pages));
    const int hot_count = int(std::min<size_t>(hot_.size() / bytes_, cold_count));
    if (!cold_count || (!hot_.empty() && !hot_count) || roots_ > cold_count || (hot_count && roots_ > hot_count))
        throw std::invalid_argument("insufficient RAM KV or hot frame budget");
    extent_ = size_t(cold_count) * stride_;
    locations_.resize(variant.tokens ? (variant.tokens + 63) / 64 : max_logical_pages);
    cold_ids_.assign(cold_count, -1);
    hot_ids_.assign(hot_count, -1);
    for (int i = cold_count; i > roots_;) free_cold_.push_back(--i);
    for (int i = hot_count; i > roots_;) free_hot_.push_back(--i);

    fd_ = memfd_create("dsv41-ram-kv", MFD_CLOEXEC);
    if (fd_ < 0) throw std::system_error(errno, std::generic_category(), "memfd_create");
    void* mapping = MAP_FAILED;
    if (ftruncate(fd_, off_t(extent_)) == 0)
        mapping = mmap(nullptr, extent_, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, 0);
    if (mapping == MAP_FAILED) {
        int error = errno;
        close(fd_);
        throw std::system_error(error, std::generic_category(), "RAM KV mapping");
    }
    pool_ = static_cast<uint8_t*>(mapping);
}

RamKvWarehouse::~RamKvWarehouse() {
    munmap(pool_, extent_);
    close(fd_);
}

bool RamKvWarehouse::is_ram_backed() const {
    struct statfs fs{};
    return fd_ >= 0 && !fstatfs(fd_, &fs) && fs.f_type == TMPFS_MAGIC && fcntl(fd_, F_GET_SEALS) >= 0;
}

size_t RamKvWarehouse::allocated_bytes() const {
    struct stat state{};
    if (fstat(fd_, &state)) throw std::system_error(errno, std::generic_category(), "RAM KV fstat");
    return size_t(state.st_blocks) * 512;
}

bool RamKvWarehouse::valid(const KvVariant& key, int page) const {
    return key == variant_ && page >= 0 && size_t(page) < locations_.size();
}

uint8_t* RamKvWarehouse::bounce() {
    if (ring_offset_ + bytes_ > ring_.size()) ring_offset_ = 0;
    auto* bank = ring_.data() + ring_offset_;
    ring_offset_ += bytes_;
    return bank;
}

int RamKvWarehouse::next_victim(int& cursor, int capacity) const {
    if (capacity == roots_) return -1;
    if (cursor == capacity) cursor = roots_;
    return cursor++;
}

void RamKvWarehouse::drop_hot(int page) {
    int& frame = locations_[page].hot;
    if (frame < 0) return;
    hot_ids_[frame] = -1;
    free_hot_.push_back(frame);
    frame = -1;
    ++stats_.hot_evictions;
}

bool RamKvWarehouse::evict(const KvVariant& key, int page) {
    if (!valid(key, page) || page < roots_) return false;
    int& frame = locations_[page].cold;
    if (frame < 0 || fallocate(fd_, FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE,
                               off_t(frame) * stride_, stride_) != 0) return false;
    index_.reset();
    drop_hot(page);
    cold_ids_[frame] = -1;
    free_cold_.push_back(frame);
    frame = -1;
    ++stats_.cold_evictions;
    stats_.punched_bytes += stride_;
    return true;
}

bool RamKvWarehouse::store(const KvVariant& key, int page, const void* device_src) {
    if (!valid(key, page) || !device_src || locations_[page].cold >= 0) return false;
    auto* bank = bounce();
    if (!copy_(context_, Direction::D2H, bank, device_src, bytes_) || !drain()) return false;
    index_.reset();
    stats_.d2h_bytes += bytes_;
    int frame = page;
    if (page >= roots_) {
        if (free_cold_.empty()) {
            int victim = next_victim(cold_cursor_, int(cold_ids_.size()));
            if (victim < 0 || !evict(key, cold_ids_[victim])) return false;
        }
        frame = free_cold_.back();
        free_cold_.pop_back();
    }
    std::memcpy(pool_ + size_t(frame) * stride_, bank, bytes_);
    cold_ids_[frame] = page;
    locations_[page].cold = frame;
    return true;
}

bool RamKvWarehouse::restore(const KvVariant& key, int page, void* device_dst) {
    if (!valid(key, page) || !device_dst) return false;
    int frame = locations_[page].cold;
    if (frame < 0) return false;
    auto* bank = bounce();
    std::memcpy(bank, pool_ + size_t(frame) * stride_, bytes_);
    if (!copy_(context_, Direction::H2D, device_dst, bank, bytes_) || !drain()) return false;
    stats_.h2d_bytes += bytes_;
    return true;
}

int RamKvWarehouse::mount(const KvVariant& key, int page) {
    if (hot_.empty() || !valid(key, page) || locations_[page].cold < 0) return -1;
    if (locations_[page].hot >= 0) {
        ++stats_.hot_hits;
        return locations_[page].hot;
    }
    int frame = page;
    if (page >= roots_) {
        if (free_hot_.empty()) {
            int victim = next_victim(hot_cursor_, int(hot_ids_.size()));
            if (victim < 0) return -1;
            drop_hot(hot_ids_[victim]);
        }
        frame = free_hot_.back();
    }
    // A failed copy may have partially overwritten the victim. Publish only on success.
    if (!restore(key, page, hot_.data() + size_t(frame) * bytes_)) return -1;
    if (page >= roots_) free_hot_.pop_back();
    hot_ids_[frame] = page;
    locations_[page].hot = frame;
    return frame;
}

bool RamKvWarehouse::park(const KvVariant& key, std::span<void* const> sources) {
    if (!matches(key) || !key.tokens || bytes_ != snapshot_page || sources.size() != locations_.size() ||
        sources.size() > cold_ids_.size() || std::find(sources.begin(), sources.end(), nullptr) != sources.end() ||
        std::any_of(locations_.begin(), locations_.end(), [](Location loc) { return loc.cold >= 0; }))
        return false;
    const auto batch = ring_.size() / bytes_;
    for (size_t first = 0; first < sources.size(); first += batch) {
        const auto count = std::min(batch, sources.size() - first);
        for (size_t j = 0; j < count; ++j)
            if (!copy_(context_, Direction::D2H, ring_.data() + j * bytes_, sources[first+j], bytes_)) {
                drain();
                return false;
            }
        if (!drain()) return false;
        for (size_t j = 0; j < count; ++j) {
            const int page = int(first+j);
            std::memcpy(pool_ + size_t(page) * stride_, ring_.data() + j * bytes_, bytes_);
            cold_ids_[page] = locations_[page].cold = page;
            if (page >= roots_) free_cold_.pop_back();
        }
        stats_.d2h_bytes += count * bytes_;
    }
    index_.reset(); // Path B builds on the first query only.
    return true;
}

bool RamKvWarehouse::mount(const KvVariant& key, std::span<const int> logical,
                           std::span<void* const> destinations) {
    if (!matches(key) || logical.size() != destinations.size()) return false;
    for (size_t j = 0; j < logical.size(); ++j)
        if (!valid(key, logical[j]) || locations_[logical[j]].cold < 0 || !destinations[j]) return false;
    const auto batch = ring_.size() / bytes_;
    for (size_t first = 0; first < logical.size(); first += batch) {
        const auto count = std::min(batch, logical.size() - first);
        for (size_t j = 0; j < count; ++j) {
            const int frame = locations_[logical[first+j]].cold;
            auto* bank = ring_.data() + j * bytes_;
            std::memcpy(bank, pool_ + size_t(frame) * stride_, bytes_);
            if (!copy_(context_, Direction::H2D, destinations[first+j], bank, bytes_)) {
                drain();
                return false;
            }
        }
        if (!drain()) return false;
        stats_.h2d_bytes += count * bytes_;
    }
    return true;
}

void RamKvWarehouse::build_index() {
    // The final plane has one 128-channel E2M1 key per original token.
    // Decode one block at a time, both for summaries and exact refinement.
    index_ = std::make_unique<FlatPseudoIndex>(variant_.tokens, 128, [this](int page, float* keys) {
        const int frame = locations_[page].cold;
        if (frame < 0) return false;
        const auto* data = pool_ + size_t(frame) * stride_ + snapshot_page - 64 * index_stride;
        const auto* scales = data + 64 * index_payload;
        const int rows = std::min(64, variant_.tokens - 64 * page);
        constexpr float levels[]{0, .5f, 1, 1.5f, 2, 3, 4, 6};
        for (int r = 0; r < rows; ++r)
            for (int g = 0; g < 4; ++g) {
                const int exponent = scales[r*4 + g];
                if (exponent == 255) throw std::invalid_argument("nonfinite RAM KV index scale");
                const float scale = std::ldexp(1.f, std::min(exponent, 231) - 127);
                for (int j = 0; j < 32; ++j) {
                    const int d = r*128 + g*32 + j;
                    const unsigned code = data[d/2] >> (4 * (d & 1));
                    keys[d] = (code & 8 ? -scale : scale) * levels[code & 7];
                }
            }
        return true;
    });
}

std::vector<KvInterval> RamKvWarehouse::retrieve_halo_window(const KvVariant& key,
                                                            std::span<const float> query, int k, int budget) {
    if (!matches(key) || key.tokens <= 0 || bytes_ != snapshot_page || k <= 0)
        throw std::invalid_argument("invalid RAM KV query or stale bundle");
    if (!index_) build_index();
    std::vector<KvHit> hits(std::min(k, key.tokens));
    hits.resize(index_->top_k(query, hits));
    auto window = index_->halo32(hits, budget);
    return {window.begin(), window.end()};
}

RamKvWarehouse* RamKvCatalog::find(const KvVariant& key) {
    auto it = entries_.find({key.bundle_id, key.bundle_generation, key.rank});
    if (it == entries_.end() || !it->second.pages->matches(key)) return nullptr;
    if (!it->second.protected_root)
        lru_.splice(lru_.end(), lru_, it->second.position);
    return it->second.pages.get();
}

static size_t snapshot_stride() {
    const auto unit = size_t(sysconf(_SC_PAGESIZE));
    return (snapshot_page + unit - 1) / unit * unit;
}

size_t RamKvCatalog::bundle_bytes(size_t page_count) {
    // Reserve bounds, four pseudo rows, halo flags and refinement scratch
    // even while the index is dormant.
    return page_count * (snapshot_stride() + 2048) + 32768;
}

bool RamKvCatalog::can_park(const KvVariant& key, uint64_t start, size_t extent) const {
    if (!key.bundle_id || !key.bundle_generation || key.tokens <= 0 ||
        key.tokens > max_physical_pages * tokens_per_page || !extent || extent > UINT64_MAX - start)
        return false;
    auto it = entries_.find({key.bundle_id, key.bundle_generation, key.rank});
    if (it != entries_.end() && (!it->second.pages->matches(key) || !it->second.overlaps(start, extent)))
        return false;
    const size_t charge = bundle_bytes((key.tokens + 63) / 64);
    if (charge > budget_) return false;
    if (can_fit_or_evict(charge)) return true;
    // A replacement may reuse the charge of roots it explicitly retires.
    size_t retained = protected_bytes_;
    for (const auto& [id, entry] : entries_)
        if (entry.protected_root && std::get<2>(id) == key.rank && entry.overlaps(start, extent))
            retained -= entry.charge;
    return charge <= budget_ - retained;
}

bool RamKvCatalog::park(const KvVariant& key, uint64_t start, size_t extent,
                        std::span<void* const> sources, std::span<uint8_t> staging,
                        RamKvWarehouse::Copy copy, void* context, RamKvWarehouse::Sync sync,
                        bool protect_root) {
    if (!can_park(key, start, extent) || sources.size() != size_t(key.tokens + 63) / 64 ||
        std::find(sources.begin(), sources.end(), nullptr) != sources.end()) return false;
    const size_t charge = bundle_bytes(sources.size());
    std::erase_if(entries_, [&](const auto& item) {
        const auto& [id, entry] = item;
        if (std::get<2>(id) != key.rank || !entry.overlaps(start, extent)) return false;
        used_ -= entry.charge;
        if (entry.protected_root) protected_bytes_ -= entry.charge;
        else lru_.erase(entry.position);
        return true;
    });
    while (charge > budget_ - used_) {
        auto victim = entries_.find(lru_.front());
        auto& pages = *victim->second.pages;
        if (fallocate(pages.fd_, FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE, 0, pages.extent_) != 0)
            throw std::system_error(errno, std::generic_category(), "RAM KV bundle reclaim");
        stats_.punched_bytes += pages.extent_;
        ++stats_.cold_evictions;
        used_ -= victim->second.charge;
        lru_.pop_front();
        entries_.erase(victim);
    }
    // Root pages are protected from individual replacement for the lifetime
    // of every bundle. Whole-bundle protection is a separate catalog policy.
    auto pages = std::make_unique<RamKvWarehouse>(key, sources.size() * snapshot_stride(), snapshot_page,
                                                 int(std::min<size_t>(root_pages_, sources.size())),
                                                 std::span<uint8_t>{}, staging, copy, context, sync);
    if (!pages->park(key, sources)) return false;
    const Id id{key.bundle_id, key.bundle_generation, key.rank};
    auto position = lru_.end();
    if (protect_root) protected_bytes_ += charge;
    else position = lru_.insert(position, id);
    entries_.emplace(id, Entry{start, start + extent, charge, std::move(pages), protect_root, position});
    used_ += charge;
    return true;
}

namespace {
template <class T>
double quantize(const T* values, int dims, int8_t* out) {
    double peak = 0;
    for (int d = 0; d < dims; ++d) peak = std::max(peak, std::abs(double(values[d])));
    const double scale = peak ? peak / 127 : 1;
    for (int d = 0; d < dims; ++d) out[d] = int8_t(std::round(values[d] / scale));
    return scale;
}

bool better(KvHit a, KvHit b) {
    return a.score > b.score || (a.score == b.score && a.token < b.token);
}
} // namespace

FlatPseudoIndex::FlatPseudoIndex(std::span<const float> keys, int dimensions, int block_tokens)
    : keys_(keys), dims_(dimensions), block_tokens_(block_tokens) {
    constexpr int limit = max_logical_pages * tokens_per_page;
    if (dims_ <= 0 || keys.empty() || keys.size() % dims_ || keys.size() / dims_ > limit ||
        block_tokens_ < m || block_tokens_ > limit)
        throw std::invalid_argument("invalid pseudo index shape");
    tokens_ = int(keys.size() / dims_);
    build();
}

FlatPseudoIndex::FlatPseudoIndex(int tokens, int dimensions, ReadBlock read)
    : read_(std::move(read)), dims_(dimensions), block_tokens_(tokens_per_page), tokens_(tokens) {
    if (!read_ || tokens <= 0 || tokens > max_physical_pages * tokens_per_page || dimensions <= 0)
        throw std::invalid_argument("invalid paged pseudo index");
    block_.resize(size_t(block_tokens_) * dims_);
    build();
}

const float* FlatPseudoIndex::read_block(int b) {
    if (!read_) return keys_.data() + size_t(b) * block_tokens_ * dims_;
    return read_(b, block_.data()) ? block_.data() : nullptr;
}

void FlatPseudoIndex::build() {
    const size_t blocks = (tokens_ + block_tokens_ - 1) / block_tokens_;
    k_min_.resize(blocks * dims_);
    k_max_.resize(blocks * dims_);
    scales_.resize(blocks * m);
    pseudo_.resize(blocks * m * dims_);
    present_.resize(blocks);
    order_.reserve(blocks);
    query_.resize(dims_);
    selected_.resize(tokens_);
    intervals_.reserve(tokens_ / 33 + 1);
    std::vector<double> mean(dims_);
    for (size_t b = 0; b < blocks; ++b) {
        int start = int(b) * block_tokens_, rows = std::min(block_tokens_, tokens_ - start);
        float* lo = k_min_.data() + b * dims_;
        float* hi = k_max_.data() + b * dims_;
        const float* first = read_block(b);
        if (!first) continue;
        present_[b] = true;
        order_.push_back({0, int(b)});
        std::copy_n(first, dims_, lo);
        std::copy_n(first, dims_, hi);
        // Four chronological subrange means per block, independently scaled.
        // Repeat a row for empty quarters of the final partial block.
        for (int j = 0; j < m; ++j) {
            const int begin = j * rows / m;
            const int end = std::max(begin + 1, (j + 1) * rows / m);
            std::fill(mean.begin(), mean.end(), 0.);
            for (int i = begin; i < end; ++i) {
                const float* key = first + size_t(i) * dims_;
                for (int d = 0; d < dims_; ++d) {
                    if (!std::isfinite(key[d])) throw std::invalid_argument("nonfinite index key");
                    lo[d] = std::min(lo[d], key[d]);
                    hi[d] = std::max(hi[d], key[d]);
                    mean[d] += key[d];
                }
            }
            for (double& v : mean) v /= end - begin;
            size_t row = b * m + j;
            scales_[row] = quantize(mean.data(), dims_, pseudo_.data() + row * dims_);
        }
    }
}

size_t FlatPseudoIndex::top_k(std::span<const float> query, std::span<KvHit> output) {
    if (query.size() != size_t(dims_) ||
        !std::all_of(query.begin(), query.end(), [](float x) { return std::isfinite(x); }))
        throw std::invalid_argument("invalid index query");
    pruned_ = 0;
    const size_t k = std::min(output.size(), size_t(tokens_));
    if (!k) return 0;
    double scale = quantize(query.data(), dims_, query_.data());
    for (auto& candidate : order_) {
        const size_t b = candidate.block;
        double score = 0;
        for (int j = 0; j < m; ++j) {
            size_t row = b * m + j;
            const auto* key = pseudo_.data() + row * dims_;
            int64_t dot = 0;
            for (int d = 0; d < dims_; ++d) dot += int(query_[d]) * key[d];
            double s = double(dot) * scales_[row] * scale;
            if (!j || s > score) score = s;
        }
        candidate.score = score;
    }
    // Seed the exact threshold from the most promising blocks. A poor INT8
    // approximation can cost extra refinements, never exclude a result.
    std::partial_sort(order_.begin(), order_.begin() + std::min(k, order_.size()), order_.end(),
                      [](Candidate a, Candidate b) { return a.score > b.score; });
    size_t used = 0;
    for (auto candidate : order_) {
        const size_t base = size_t(candidate.block) * dims_;
        if (used == k) {
            // Same summation order as exact dots. float x float products are
            // exact in double. Preserve ties for the smaller token ID.
            double bound = 0;
            for (int d = 0; d < dims_; ++d) {
                float extremum = query[d] < 0 ? k_min_[base + d] : k_max_[base + d];
                bound += double(query[d]) * extremum;
            }
            if (bound < output.front().score) {
                ++pruned_;
                continue;
            }
        }
        int start = candidate.block * block_tokens_;
        int end = std::min(start + block_tokens_, tokens_);
        const float* first = read_block(candidate.block);
        if (!first) throw std::logic_error("index invalidated during query");
        for (int i = start; i < end; ++i) {
            const float* key = first + size_t(i - start) * dims_;
            double score = 0;
            for (int d = 0; d < dims_; ++d) score += double(query[d]) * key[d];
            KvHit hit{i, score};
            if (used == k) {
                if (!better(hit, output.front())) continue;
                std::pop_heap(output.begin(), output.begin() + used, better);
                --used;
            }
            output[used++] = hit;
            std::push_heap(output.begin(), output.begin() + used, better);
        }
    }
    std::sort_heap(output.begin(), output.begin() + used, better);
    return used;
}

static void select_halos(std::span<const KvHit> hits, int budget, int block_tokens,
                         std::span<const uint8_t> present, std::span<uint8_t> selected,
                         std::vector<KvInterval>& intervals) {
    const int tokens = int(selected.size());
    if (budget < 0) throw std::invalid_argument("negative window budget");
    int remaining = std::min(budget, FlatPseudoIndex::max_window);
    std::fill(selected.begin(), selected.end(), 0);
    for (auto hit : hits) {
        if (hit.token < 0 || hit.token >= tokens) throw std::invalid_argument("invalid halo token");
        const int lo = std::max(0, hit.token - 32) / block_tokens;
        const int hi = std::min(tokens - 1, hit.token + 32) / block_tokens;
        if (std::find(present.begin() + lo, present.begin() + hi + 1, 0) != present.begin() + hi + 1)
            continue;
        auto first = selected.begin() + std::max(0, hit.token - 32);
        auto last = selected.begin() + std::min(tokens, hit.token + 33);
        int added = int(std::count(first, last, 0));
        if (added > remaining) continue;
        std::fill(first, last, 1);
        remaining -= added;
    }
    intervals.clear();
    for (int i = 0; i < tokens;) {
        if (!selected[i]) {
            ++i;
            continue;
        }
        int start = i;
        while (i < tokens && selected[i]) ++i;
        intervals.push_back({start, i});
    }
}

std::span<const KvInterval> FlatPseudoIndex::halo32(std::span<const KvHit> hits, int budget) {
    select_halos(hits, budget, block_tokens_, present_, selected_, intervals_);
    return intervals_;
}

std::vector<KvInterval> RamKvCatalog::retrieve_halo_window(std::span<const KvVariant> parts,
                                                         std::span<const float> query, int k, int budget) {
    if (parts.empty() || k <= 0) throw std::invalid_argument("invalid archive query");
    std::vector<KvHit> best;
    std::vector<uint8_t> present;
    int offset = 0;
    for (const auto& part : parts) {
        auto* pages = find(part);
        if (!pages || offset % tokens_per_page || part.rank != parts.front().rank ||
            part.namespace_epoch != parts.front().namespace_epoch || part.cache_salt != parts.front().cache_salt ||
            part.tokens > max_physical_pages * tokens_per_page - offset)
            throw std::invalid_argument("invalid or stale RAM KV archive");
        if (parts.size() == 1) return pages->retrieve_halo_window(part, query, k, budget);
        if (!pages->index_) pages->build_index();
        for (auto loc : pages->locations_) present.push_back(loc.cold >= 0);
        // Every global top-k hit is in its own part's top-k. Merge by
        // exact score and global token ID before expanding any halos.
        const size_t first = best.size();
        best.resize(first + std::min(k, part.tokens));
        auto local = std::span(best).subspan(first);
        auto used = pages->index_->top_k(query, local);
        for (auto& hit : local.first(used)) hit.token += offset;
        best.resize(first + used);
        std::inplace_merge(best.begin(), best.begin() + first, best.end(), better);
        if (best.size() > size_t(k)) best.resize(k);
        offset += part.tokens;
    }
    std::vector<uint8_t> selected(offset);
    std::vector<KvInterval> intervals;
    select_halos(best, budget, tokens_per_page, present, selected, intervals);
    return intervals;
}
} // namespace hdlab::dsv41
