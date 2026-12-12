#pragma once

#include "align.hpp"

namespace tr {

inline bool wide_stripes() {
    return __builtin_cpu_supports("avx512vbmi") && __builtin_cpu_supports("avx512bw");
}

struct alignas(64) Stripe {
    int8_t scores[64];
};

struct StripedProfile {
    const Profile* regular = nullptr;
    size_t segments = 0;
    std::vector<Stripe> weights;

    void build(const Profile& profile) {
        regular = &profile;
        const int width = wide_stripes() ? 64 : 32;
        segments = (profile.size() + width - 1) / width;
        weights.resize(21 * segments);
        for (int a = 0; a < 21; ++a) {
            for (size_t strip = 0; strip < segments; ++strip) {
                auto& row = weights[a * segments + strip];
                for (int lane = 0; lane < width; ++lane) {
                    const size_t pos = strip + lane * segments;
                    row.scores[lane] = pos < profile.size() ? profile[pos].score[a] : -20;
                }
            }
        }
    }
};

struct StripedSW {
    std::vector<Stripe> h, e;
    ScalarSW exact;

    __attribute__((target("avx2")))
    static __m256i shift(__m256i x) {
        const auto previous = _mm256_permute2x128_si256(x, x, 0x08);
        const auto shifted = _mm256_alignr_epi8(x, previous, 15);
        return _mm256_or_si256(shifted, _mm256_set_epi64x(0, 0, 0, 128));
    }

    __attribute__((target("avx2")))
    int avx2(const StripedProfile& profile, const uint8_t* target, size_t len) {
        const size_t segments = profile.segments;
        const auto floor = _mm256_set1_epi8(-128);
        const auto opening = _mm256_set1_epi8(gap_open), extension = _mm256_set1_epi8(gap_extend);
        h.resize(segments);
        e.resize(segments);
        auto ptr = [](Stripe& s) { return reinterpret_cast<__m256i*>(s.scores); };
        for (size_t j = 0; j < segments; ++j) {
            _mm256_store_si256(ptr(h[j]), floor);
            _mm256_store_si256(ptr(e[j]), floor);
        }
        __m256i best = floor;
        for (size_t i = 0; i < len; ++i) {
            const auto* weights = profile.weights.data() + size_t(target[i]) * segments;
            auto diag = shift(_mm256_load_si256(ptr(h.back())));
            auto gap = floor;
            for (size_t j = 0; j < segments; ++j) {
                const auto vertical = _mm256_load_si256(ptr(e[j]));
                const auto score = _mm256_load_si256(reinterpret_cast<const __m256i*>(weights[j].scores));
                const auto value = _mm256_max_epi8(_mm256_adds_epi8(diag, score), _mm256_max_epi8(vertical, gap));
                diag = _mm256_load_si256(ptr(h[j]));
                _mm256_store_si256(ptr(h[j]), value);
                best = _mm256_max_epi8(best, value);
                const auto open = _mm256_subs_epi8(value, opening);
                _mm256_store_si256(ptr(e[j]), _mm256_max_epi8(_mm256_subs_epi8(vertical, extension), open));
                gap = _mm256_max_epi8(_mm256_subs_epi8(gap, extension), open);
            }
            // Carry vertical gaps across the boundary between striped lanes.
            for (int lane = 1; lane < 32; ++lane) {
                gap = shift(gap);
                bool done = false;
                for (size_t j = 0; j < segments; ++j) {
                    const auto old = _mm256_load_si256(ptr(h[j]));
                    if (!_mm256_movemask_epi8(_mm256_cmpgt_epi8(gap, _mm256_subs_epi8(old, opening)))) {
                        done = true;
                        break;
                    }
                    const auto value = _mm256_max_epi8(old, gap);
                    _mm256_store_si256(ptr(h[j]), value);
                    const auto open = _mm256_subs_epi8(value, opening);
                    _mm256_store_si256(ptr(e[j]), _mm256_max_epi8(_mm256_load_si256(ptr(e[j])), open));
                    gap = _mm256_subs_epi8(gap, extension);
                }
                if (done) break;
            }
        }
        alignas(32) int8_t lanes[32];
        _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), best);
        return 128 + *std::max_element(lanes, lanes + 32);
    }

    __attribute__((target("avx512f,avx512bw,avx512vbmi")))
    int avx512(const StripedProfile& profile, const uint8_t* target, size_t len) {
        static const auto indices = [] {
            std::array<uint8_t, 64> bytes{};
            for (int i = 1; i < 64; ++i) bytes[i] = i - 1;
            return bytes;
        }();
        const auto shift_back = _mm512_loadu_si512(indices.data());
        constexpr uint64_t skip_first = ~uint64_t{1};
        const size_t segments = profile.segments;
        const auto floor = _mm512_set1_epi8(-128);
        const auto opening = _mm512_set1_epi8(gap_open), extension = _mm512_set1_epi8(gap_extend);
        h.resize(segments);
        e.resize(segments);
        for (size_t j = 0; j < segments; ++j) {
            _mm512_store_si512(h[j].scores, floor);
            _mm512_store_si512(e[j].scores, floor);
        }
        __m512i best = floor;
        for (size_t i = 0; i < len; ++i) {
            const auto* weights = profile.weights.data() + size_t(target[i]) * segments;
            auto diag = _mm512_mask_permutexvar_epi8(floor, skip_first, shift_back, _mm512_load_si512(h.back().scores));
            auto gap = floor;
            for (size_t j = 0; j < segments; ++j) {
                const auto vertical = _mm512_load_si512(e[j].scores);
                const auto score = _mm512_load_si512(weights[j].scores);
                const auto value = _mm512_max_epi8(_mm512_adds_epi8(diag, score), _mm512_max_epi8(vertical, gap));
                diag = _mm512_load_si512(h[j].scores);
                _mm512_store_si512(h[j].scores, value);
                best = _mm512_max_epi8(best, value);
                const auto open = _mm512_subs_epi8(value, opening);
                _mm512_store_si512(e[j].scores, _mm512_max_epi8(_mm512_subs_epi8(vertical, extension), open));
                gap = _mm512_max_epi8(_mm512_subs_epi8(gap, extension), open);
            }
            for (int lane = 1; lane < 64; ++lane) {
                gap = _mm512_mask_permutexvar_epi8(floor, skip_first, shift_back, gap);
                bool done = false;
                for (size_t j = 0; j < segments; ++j) {
                    const auto old = _mm512_load_si512(h[j].scores);
                    if (!_mm512_cmpgt_epi8_mask(gap, _mm512_subs_epi8(old, opening))) {
                        done = true;
                        break;
                    }
                    const auto value = _mm512_max_epi8(old, gap);
                    _mm512_store_si512(h[j].scores, value);
                    const auto open = _mm512_subs_epi8(value, opening);
                    _mm512_store_si512(e[j].scores, _mm512_max_epi8(_mm512_load_si512(e[j].scores), open));
                    gap = _mm512_subs_epi8(gap, extension);
                }
                if (done) break;
            }
        }
        alignas(64) int8_t lanes[64];
        _mm512_store_si512(lanes, best);
        return 128 + *std::max_element(lanes, lanes + 64);
    }

    int local(const StripedProfile& profile, const uint8_t* target, size_t len) {
        if (profile.segments == 0 || len == 0) return 0;
        int raw = 255;
        if (wide_stripes()) raw = avx512(profile, target, len);
        else if (__builtin_cpu_supports("avx2")) raw = avx2(profile, target, len);
        if (raw < 255) return raw;
        return exact.local_rows(profile.regular->begin(), profile.regular->end(), target, len);
    }
};

} // namespace tr
