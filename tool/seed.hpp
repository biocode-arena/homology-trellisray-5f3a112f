#pragma once

#include "protein.hpp"

#include <immintrin.h>

namespace tr {

// Codes group like residues at two resolutions. High bits distinguish
// aliphatic, aromatic, charged/polar, and small or turn-favoring residues.
inline constexpr std::array<uint8_t, 21> seed_letter{
    7, 10, 9, 8, 2, 9, 8, 13, 6, 0, 1, 10, 1, 4, 14, 12, 12, 5, 4, 0, 15
};
constexpr int seed_span = 13;
constexpr int standard_shapes = 4;
constexpr int seed_shapes = 6;
using Shape = std::array<uint8_t, seed_span>;
inline constexpr std::array<Shape, seed_shapes> shapes{{
    {3, 0, 2, 3, 0, 3, 2, 0, 2, 3, 0, 2, 2},
    {3, 3, 0, 2, 2, 0, 2, 3, 0, 2, 2, 3, 0},
    {2, 3, 2, 0, 2, 3, 0, 3, 2, 0, 2, 0, 3},
    {0, 2, 3, 3, 0, 2, 3, 0, 3, 2, 0, 2, 2},
    {3, 0, 3, 0, 3, 2, 0, 3, 0, 3, 0, 3, 0},
    {0, 3, 0, 3, 2, 0, 3, 0, 3, 0, 3, 0, 3}
}};

struct Projection {
    uint64_t mask;
    unsigned bits;
};
inline constexpr auto projections = [] {
    std::array<Projection, seed_shapes> result{};
    for (int m = 0; m < seed_shapes; ++m) {
        for (int i = 0; i < seed_span; ++i) {
            const unsigned width = shapes[m][i];
            result[m].mask = (result[m].mask << 4) | ((15 << (4 - width)) & 15);
            result[m].bits += width;
        }
    }
    return result;
}();

inline uint32_t project(uint64_t window, int shape) {
    uint32_t out = 0;
    for (int i = 0; i < seed_span; ++i) {
        const unsigned bits = shapes[shape][i];
        const uint32_t nibble = (window >> (4 * (seed_span - 1 - i))) & 15;
        out = (out << bits) | (nibble >> (4 - bits));
    }
    return out;
}

constexpr uint32_t fitted_seed = 1u << 31;

struct Seed {
    uint32_t query, position;
    uint64_t window;
};

struct SeedRange {
    const Seed* begin = nullptr;
    const Seed* end = nullptr;
};

class SeedIndex {
    struct Record { uint32_t key; Seed seed; };
    std::vector<uint64_t> occupied_;
    std::vector<uint32_t> rank_;
    std::vector<uint32_t> offsets_;
    std::vector<Seed> postings_;

public:
    void build(int shape, const std::vector<Protein>& queries,
               const std::vector<Residues>* alternatives = nullptr,
               const std::vector<uint8_t>* sensitivity = nullptr) {
        std::vector<Record> records;
        size_t estimated = 0;
        for (const auto& q : queries) estimated += q.seq.size();
        records.reserve(estimated);

        for (uint32_t q = 0; q < queries.size(); ++q) {
            if (sensitivity && !(*sensitivity)[q]) continue;
            const auto& seq = queries[q].seq;
            const auto* alternate = alternatives ? &(*alternatives)[q] : nullptr;
            if (alternate && alternate->size() != seq.size()) alternate = nullptr;
            uint64_t window = 0, alt_window = 0;
            uint32_t invalid = 0;
            for (size_t pos = 0; pos < seq.size(); ++pos) {
                const auto aa = seq[pos];
                window = (window << 4) | seed_letter[aa];
                invalid = (invalid << 1) | (aa >= unknown);
                if (alternate) alt_window = (alt_window << 4) | seed_letter[(*alternate)[pos]];
                if (pos + 1 < seed_span || (invalid & ((1u << seed_span) - 1))) continue;
                uint32_t diversity = 0;
                for (size_t j = pos + 1 - seed_span; j <= pos; ++j) {
                    diversity |= 1u << seed_letter[seq[j]];
                }
                if (__builtin_popcount(diversity) < 4) continue;
                const uint32_t start = pos + 1 - seed_span;
                const uint32_t key = project(window, shape);
                records.push_back({key, {q, start, window}});
                if (alternate) {
                    const uint32_t alt_key = project(alt_window, shape);
                    if (alt_key != key) records.push_back({alt_key, {q | fitted_seed, start, alt_window}});
                }
            }
        }
        std::sort(records.begin(), records.end(), [](const auto& a, const auto& b) {
            return a.key < b.key;
        });
        const unsigned words = 1u << (projections[shape].bits - 6);
        occupied_.assign(words, 0);
        rank_.resize(words);
        offsets_.reserve(records.size() + 1);
        postings_.reserve(records.size());
        for (size_t first = 0, last; first < records.size(); first = last) {
            const uint32_t key = records[first].key;
            for (last = first + 1; last < records.size() && records[last].key == key; ++last) {}
            const size_t max_frequency = shape < standard_shapes ? 80 : 12;
            if (last - first > max_frequency) continue;
            occupied_[key >> 6] |= uint64_t{1} << (key & 63);
            offsets_.push_back(postings_.size());
            for (size_t i = first; i < last; ++i) postings_.push_back(records[i].seed);
        }
        offsets_.push_back(postings_.size());
        uint32_t total = 0;
        for (size_t block = 0; block < words; ++block) {
            rank_[block] = total;
            total += __builtin_popcountll(occupied_[block]);
        }
    }

    SeedRange find(uint32_t key) const {
        const uint64_t bits = occupied_[key >> 6];
        const uint64_t bit = uint64_t{1} << (key & 63);
        if (!(bits & bit)) return {};
        const uint32_t rank = rank_[key >> 6] + __builtin_popcountll(bits & (bit - 1));
        return {postings_.data() + offsets_[rank], postings_.data() + offsets_[rank + 1]};
    }
};

} // namespace tr
