#pragma once

#include "align.hpp"

#include <cmath>

namespace tr {

inline constexpr std::array<double, 20> background{
    .074, .052, .045, .054, .025, .034, .054, .074, .026, .068,
    .099, .058, .025, .047, .039, .057, .051, .013, .032, .067
};

inline const auto substitution_odds = [] {
    std::array<std::array<double, 20>, 21> odds;
    for (int a = 0; a < 21; ++a) {
        double total = 0;
        for (int b = 0; b < 20; ++b) total += background[b] * std::exp2(blosum[a][b] * 0.5);
        for (int b = 0; b < 20; ++b) odds[a][b] = std::exp2(blosum[a][b] * 0.5) / total;
    }
    return odds;
}();

struct Trace {
    Residues aligned;
    int query_span = 0;
    int target_span = 0;
    int matches = 0;
    int paired = 0;
    int score = 0;
};

struct TraceSW {
    std::vector<int> h, e;
    std::vector<uint8_t> direction;

    Trace local(const Profile& query, const Residues& target) {
        const size_t stride = target.size() + 1;
        h.assign(stride, 0);
        e.assign(stride, 0);
        direction.resize((query.size() + 1) * stride);
        int best = 0;
        size_t end_q = 0, end_t = 0;
        for (size_t i = 1; i <= query.size(); ++i) {
            int diagonal = 0, gap = 0;
            uint8_t horizontal_extension = 0;
            const auto& weights = query[i - 1];
            for (size_t j = 1; j <= target.size(); ++j) {
                int value = std::max(0, diagonal + weights.score[target[j - 1]]);
                uint8_t move = value > 0 ? 1 : 0;
                if (gap > value) {
                    value = gap;
                    move = 2;
                }
                if (e[j] > value) {
                    value = e[j];
                    move = 3;
                }
                const int opening = value - gap_open;
                const uint8_t vertical_extension = e[j] - gap_extend > opening ? 8 : 0;
                direction[i * stride + j] = move | horizontal_extension;
                direction[i * stride + j] |= vertical_extension;
                e[j] = std::max(e[j] - gap_extend, opening);
                horizontal_extension = gap - gap_extend > opening ? 4 : 0;
                gap = std::max(gap - gap_extend, opening);
                diagonal = h[j];
                h[j] = value;
                if (value > best) {
                    best = value;
                    end_q = i;
                    end_t = j;
                }
            }
        }

        Trace trace;
        trace.score = best;
        trace.aligned.assign(query.size(), unknown);
        size_t i = end_q, j = end_t;
        uint8_t state = 0;
        while (i && j) {
            const uint8_t cell = direction[i * stride + j];
            if (state == 0) state = cell & 3;
            if (state == 0) break;
            if (state == 1) {
                --i;
                --j;
                trace.aligned[i] = target[j];
                trace.paired += target[j] < unknown;
                state = 0;
            } else if (state == 2) {
                --j;
                // This cell recorded whether the arriving horizontal gap extended.
                state = (cell & 4) ? 2 : 0;
            } else {
                --i;
                state = (i && (direction[i * stride + j] & 8)) ? 3 : 0;
            }
        }
        trace.query_span = end_q - i;
        trace.target_span = end_t - j;
        return trace;
    }
};

struct ProfileBuilder {
    const Residues& query;
    std::vector<Trace> samples;
    std::vector<double> weights;

    explicit ProfileBuilder(const Residues& input) : query(input) {}

    bool add(Trace trace, size_t subject_length, bool domain_only) {
        const size_t paired = trace.paired;
        if (paired < 12 || paired * 10 < query.size() * 4
            || (domain_only && paired * 10 < subject_length * 3)) return false;
        for (size_t i = 0; i < query.size(); ++i) {
            trace.matches += trace.aligned[i] < unknown && trace.aligned[i] == query[i];
        }
        if (trace.matches * 100 >= trace.paired * 94) return false;
        for (const auto& member : samples) {
            int overlap = 0, same = 0;
            for (size_t i = 0; i < query.size(); ++i) {
                if (trace.aligned[i] >= unknown || member.aligned[i] >= unknown) continue;
                ++overlap;
                same += trace.aligned[i] == member.aligned[i];
            }
            if (overlap * 5 >= 4 * trace.paired && same * 100 >= overlap * 83) return false;
        }
        weights.push_back(std::sqrt(double(trace.paired) / query.size()));
        samples.push_back(std::move(trace));
        return true;
    }

    Profile make(double prior = 2.0, double empirical = 0) const {
        auto result = sequence_profile(query);
        const double normalization = std::max(1.0, std::accumulate(weights.begin(), weights.end(), 0.0) / 6.0);
        for (size_t i = 0; i < query.size(); ++i) {
            auto odds = substitution_odds[query[i]];
            for (double& n : odds) n *= prior * normalization;
            double mass = prior * normalization;
            for (size_t m = 0; m < samples.size(); ++m) {
                const uint8_t aa = samples[m].aligned[i];
                if (aa >= unknown) continue;
                mass += weights[m];
                for (int j = 0; j < 20; ++j) {
                    odds[j] += (1 - empirical) * weights[m] * substitution_odds[aa][j];
                }
                odds[aa] += empirical * weights[m] / background[aa];
            }
            if (mass == prior * normalization) continue;
            for (int j = 0; j < 20; ++j) {
                result[i].score[j] = std::lround(2 * std::log2(odds[j] / mass));
            }
        }
        return result;
    }

    Residues representative() const {
        if (samples.empty()) return {};
        auto match = std::max_element(samples.begin(), samples.end(), [](const Trace& a, const Trace& b) {
            return a.paired - a.matches < b.paired - b.matches;
        });
        auto result = match->aligned;
        for (size_t i = 0; i < query.size(); ++i) {
            if (result[i] >= unknown) result[i] = query[i];
        }
        return result;
    }

    Residues consensus() const {
        if (samples.empty()) return {};
        auto result = query;
        for (size_t i = 0; i < query.size(); ++i) {
            std::array<double, 21> votes{};
            votes[query[i]] = 1.2;
            for (size_t m = 0; m < samples.size(); ++m) votes[samples[m].aligned[i]] += weights[m];
            result[i] = std::max_element(votes.begin(), votes.begin() + 20) - votes.begin();
            if (votes[result[i]] <= 0) result[i] = query[i];
        }
        return result;
    }
};

inline double expected_reverse(size_t q, size_t t) {
    const double area = double(std::max<size_t>(q, 1)) * std::max<size_t>(t, 1);
    return std::max(12.0, (std::log(0.041 * area) + 0.5772) / .267);
}

} // namespace tr
