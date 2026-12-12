#pragma once

#include "protein.hpp"
#include <immintrin.h>
#include <numeric>

namespace tr {

constexpr int gap_open = 11;
constexpr int gap_extend = 1;

struct alignas(64) ScoreRow {
    int8_t score[64]{};
};

inline const auto substitution = [] {
    std::array<ScoreRow, 21> rows;
    for (int a = 0; a < 21; ++a) std::copy_n(blosum[a], 21, rows[a].score);
    return rows;
}();

using Profile = std::vector<ScoreRow>;

inline Profile sequence_profile(const Residues& seq) {
    Profile profile;
    profile.reserve(seq.size());
    for (uint8_t aa : seq) profile.push_back(substitution[aa]);
    return profile;
}

struct ScalarSW {
    std::vector<int> h, e;

    template<class Iterator>
    int local_rows(Iterator begin, Iterator end, const uint8_t* target, size_t length) {
        h.assign(length + 1, 0);
        e.assign(length + 1, 0);
        int best = 0;
        for (; begin != end; ++begin) {
            int diagonal = 0;
            int gap = 0;
            const auto& matrix_row = *begin;
            for (size_t i = 1; i <= length; ++i) {
                const int previous = h[i];
                const int value = std::max({0, diagonal + matrix_row.score[target[i - 1]], gap, e[i]});
                h[i] = value;
                const int open = value - gap_open;
                e[i] = std::max(e[i] - gap_extend, open);
                gap = std::max(gap - gap_extend, open);
                best = std::max(best, value);
                diagonal = previous;
            }
        }
        return best;
    }

    int local(const Profile& query, const Residues& target) {
        return local_rows(query.begin(), query.end(), target.data(), target.size());
    }

    int local(const Residues& query, const Residues& target) {
        return local(sequence_profile(query), target);
    }
};

constexpr int packet_width = 64;

struct alignas(64) ByteRow {
    uint8_t aa[packet_width];
    ByteRow() { std::fill_n(aa, packet_width, unknown); }
};

struct Packet {
    std::array<uint32_t, packet_width> ids;
    std::vector<ByteRow> rows;
    int count;
};

inline Packet make_packet(const std::vector<Protein>& targets, const uint32_t* ids, int count) {
    Packet packet;
    packet.count = count;
    int length = 0;
    for (int i = 0; i < count; ++i) {
        packet.ids[i] = ids[i];
        length = std::max(length, int(targets[ids[i]].seq.size()));
    }
    packet.rows.resize(length);
    for (int i = 0; i < count; ++i) {
        const auto& seq = targets[ids[i]].seq;
        for (size_t j = 0; j < seq.size(); ++j) packet.rows[j].aa[i] = seq[j];
    }
    return packet;
}

struct alignas(64) SIMDColumn {
    uint8_t h[64], e[64];
};

struct PacketSW {
    std::vector<SIMDColumn> work;
    ScalarSW exact;

    __attribute__((target("avx2")))
    void avx2(const Profile& query, const Packet& packet, int offset, uint8_t* scores) {
        const auto zero = _mm256_set1_epi8(-128);
        const auto bias = _mm256_set1_epi8(-128);
        const auto open = _mm256_set1_epi8(gap_open), extend = _mm256_set1_epi8(gap_extend);
        const auto split = _mm256_set1_epi8(15);
        auto best = zero;
        work.resize(packet.rows.size());
        for (auto& col : work) {
            _mm256_store_si256(reinterpret_cast<__m256i*>(col.h), zero);
            _mm256_store_si256(reinterpret_cast<__m256i*>(col.e), zero);
        }
        for (const auto& weights : query) {
            const auto* matrix = reinterpret_cast<const __m128i*>(weights.score);
            const auto low = _mm256_broadcastsi128_si256(_mm_load_si128(matrix));
            const auto high = _mm256_broadcastsi128_si256(_mm_load_si128(matrix + 1));
            auto diagonal = zero, gap = zero;
            for (size_t j = 0; j < packet.rows.size(); ++j) {
                const auto residues = _mm256_load_si256(
                    reinterpret_cast<const __m256i*>(packet.rows[j].aa + offset));
                const auto lo_scores = _mm256_shuffle_epi8(low, residues);
                const auto hi_scores = _mm256_shuffle_epi8(high, residues);
                const auto score = _mm256_blendv_epi8(lo_scores, hi_scores, _mm256_cmpgt_epi8(residues, split));
                auto& column = work[j];
                auto* h = reinterpret_cast<__m256i*>(column.h);
                auto* e = reinterpret_cast<__m256i*>(column.e);
                const auto vertical = _mm256_load_si256(e);
                const auto value = _mm256_max_epi8(
                    _mm256_adds_epi8(diagonal, score), _mm256_max_epi8(gap, vertical));
                diagonal = _mm256_load_si256(h);
                _mm256_store_si256(h, value);
                const auto opening = _mm256_subs_epi8(value, open);
                _mm256_store_si256(e, _mm256_max_epi8(_mm256_subs_epi8(vertical, extend), opening));
                gap = _mm256_max_epi8(_mm256_subs_epi8(gap, extend), opening);
                best = _mm256_max_epi8(best, value);
            }
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(scores), _mm256_xor_si256(best, bias));
    }

    __attribute__((target("avx512f,avx512bw,avx512vbmi")))
    void avx512(const Profile& query, const Packet& packet, uint8_t* scores) {
        const auto zero = _mm512_set1_epi8(-128);
        const auto open = _mm512_set1_epi8(gap_open), extend = _mm512_set1_epi8(gap_extend);
        auto best = zero;
        work.resize(packet.rows.size());
        for (auto& col : work) {
            _mm512_store_si512(col.h, zero);
            _mm512_store_si512(col.e, zero);
        }
        for (const auto& weights : query) {
            const auto matrix = _mm512_load_si512(weights.score);
            auto diagonal = zero, gap = zero;
            for (size_t j = 0; j < packet.rows.size(); ++j) {
                const auto score = _mm512_permutexvar_epi8(_mm512_load_si512(packet.rows[j].aa), matrix);
                auto& column = work[j];
                const auto vertical = _mm512_load_si512(column.e);
                const auto value = _mm512_max_epi8(
                    _mm512_adds_epi8(diagonal, score), _mm512_max_epi8(gap, vertical));
                diagonal = _mm512_load_si512(column.h);
                _mm512_store_si512(column.h, value);
                const auto opening = _mm512_subs_epi8(value, open);
                _mm512_store_si512(column.e, _mm512_max_epi8(_mm512_subs_epi8(vertical, extend), opening));
                gap = _mm512_max_epi8(_mm512_subs_epi8(gap, extend), opening);
                best = _mm512_max_epi8(best, value);
            }
        }
        _mm512_storeu_si512(scores, _mm512_xor_si512(best, zero));
    }

    void bounded(const Profile& query, const Packet& packet, uint8_t* output) {
        static const bool vbmi = __builtin_cpu_supports("avx512vbmi") && __builtin_cpu_supports("avx512bw");
        static const bool avx = __builtin_cpu_supports("avx2");
        if (vbmi) {
            avx512(query, packet, output);
        } else if (avx) {
            avx2(query, packet, 0, output);
            if (packet.count > 32) avx2(query, packet, 32, output + 32);
        } else {
            std::fill_n(output, packet.count, 255);
        }
    }

    void scores(const Profile& query, const Packet& packet, const std::vector<Protein>& targets,
                int* scores) {
        uint8_t narrow[packet_width];
        bounded(query, packet, narrow);
        for (int lane = 0; lane < packet.count; ++lane) {
            scores[lane] = narrow[lane] != 255 ? narrow[lane]
                : exact.local(query, targets[packet.ids[lane]].seq);
        }
    }
};

inline std::vector<Packet> pack_ordered(const std::vector<Protein>& targets,
                                        const std::vector<uint32_t>& order) {
    std::vector<Packet> packets;
    for (size_t start = 0; start < order.size(); start += packet_width) {
        packets.push_back(make_packet(targets, &order[start], std::min(order.size() - start, size_t(packet_width))));
    }
    return packets;
}

inline void sort_by_length(const std::vector<Protein>& targets, std::vector<uint32_t>& order) {
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        if (targets[a].seq.size() != targets[b].seq.size()) return targets[a].seq.size() < targets[b].seq.size();
        return a < b;
    });
}

inline std::vector<Packet> make_packets(const std::vector<Protein>& targets,
                                        std::vector<uint32_t> order) {
    sort_by_length(targets, order);
    return pack_ordered(targets, order);
}

inline int pair_score(const Residues& q, int i, uint8_t aa) { return blosum[q[i]][aa]; }
inline int pair_score(const Profile& q, int i, uint8_t aa) { return q[i].score[aa]; }

template<class Query>
inline int ungapped(const Query& q, const Residues& t, int qi, int ti, int span) {
    int score = 0, left = 0, right = 0;
    for (int i = 0; i < span; ++i) score += pair_score(q, qi + i, t[ti + i]);
    for (int i = 1, run = 0; i <= 48 && qi >= i && ti >= i; ++i) {
        run += pair_score(q, qi - i, t[ti - i]);
        left = std::max(left, run);
        if (left - run > 13) break;
    }
    for (int i = span, run = 0; i < span + 48 && qi + i < int(q.size()) && ti + i < int(t.size()); ++i) {
        run += pair_score(q, qi + i, t[ti + i]);
        right = std::max(right, run);
        if (right - run > 13) break;
    }
    return score + left + right;
}

} // namespace tr
