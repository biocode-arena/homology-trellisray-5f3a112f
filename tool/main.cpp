#include "refine.hpp"
#include "seed.hpp"
#include "stripe.hpp"

#include <atomic>
#include <cmath>
#include <chrono>
#include <exception>
#include <iterator>
#include <limits>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>

namespace tr {

struct Hit {
    std::string target;
    float bits;
};
using Results = std::vector<std::vector<Hit>>;
constexpr size_t hit_limit = 4000;

template<class Function>
void parallel(size_t count, int threads, Function fn) {
    if (count == 0) return;
    threads = std::min(size_t(threads), count);
    std::atomic<size_t> next{0};
    std::atomic<bool> failed{false};
    std::vector<std::exception_ptr> errors(threads);
    auto worker = [&](int tid) {
        try {
            while (!failed.load(std::memory_order_relaxed)) {
                const size_t item = next.fetch_add(1, std::memory_order_relaxed);
                if (item >= count) break;
                fn(tid, item);
            }
        } catch (...) {
            errors[tid] = std::current_exception();
            failed.store(true, std::memory_order_relaxed);
        }
    };
    std::vector<std::thread> pool;
    pool.reserve(threads - 1);
    try {
        for (int t = 1; t < threads; ++t) pool.emplace_back(worker, t);
    } catch (...) {
        failed.store(true, std::memory_order_relaxed);
        for (auto& thread : pool) thread.join();
        throw;
    }
    worker(0);
    for (auto& thread : pool) thread.join();
    for (const auto& error : errors) if (error) std::rethrow_exception(error);
}

inline float bit_score(float raw) {
    return (0.267 * raw - std::log(0.041)) / std::log(2.0);
}

bool better(const Hit& a, const Hit& b) {
    if (a.bits != b.bits) return a.bits > b.bits;
    return a.target < b.target;
}

void limit_hits(std::vector<Hit>& hits) {
    std::sort(hits.begin(), hits.end(), better);
    std::unordered_set<std::string_view> seen;
    const size_t scan = hits.size();
    seen.reserve(std::min(hit_limit, scan));
    size_t kept = 0;
    for (size_t i = 0; i < scan && kept < hit_limit; ++i) {
        if (seen.find(hits[i].target) != seen.end()) continue;
        if (i != kept) hits[kept] = std::move(hits[i]);
        seen.insert(hits[kept].target);
        ++kept;
    }
    hits.resize(kept);
}

struct Peer {
    uint32_t query;
    float bits;
};
using PeerGraph = std::vector<std::vector<Peer>>;

float peer_quality(int raw, size_t q, size_t t) {
    if (raw < 57 || q == 0 || t == 0) return 0;
    const double qnorm = std::log2(q / 155.), tnorm = std::log2(t / 155.);
    return bit_score(raw - 2.8 * (qnorm + tnorm) - 5. * std::abs(qnorm - tnorm));
}

void retain_peers(std::vector<Peer>& peers) {
    std::sort(peers.begin(), peers.end(), [](Peer a, Peer b) {
        if (a.bits != b.bits) return a.bits > b.bits;
        return a.query < b.query;
    });
    if (peers.size() > 24) peers.resize(24);
}

void transfer_hits(const PeerGraph& graph, float minimum_edge, int threads, Results& results) {
    Results borrowed(results.size());
    parallel(results.size(), threads, [&](int, size_t q) {
        const auto& peers = graph[q];
        if (peers.empty() || peers.front().bits < minimum_edge) return;
        const auto& original = results[q];
        const float floor = original.size() == hit_limit ? std::max(27.f, original.back().bits) : 27.f;
        struct Evidence {
            float direct;
            float best;
        };
        std::unordered_map<std::string_view, Evidence> scores;
        scores.reserve(original.size() + 128);
        for (const auto& hit : original) scores.emplace(hit.target, Evidence{hit.bits, hit.bits});
        for (const auto& edge : peers) {
            if (edge.bits < minimum_edge || edge.bits - .55f < floor) break;
            const auto& other = results[edge.query];
            const size_t limit = std::min(other.size(), size_t(512));
            for (size_t i = 0; i < limit; ++i) {
                const auto& hit = other[i];
                if (hit.bits < 29 || hit.bits - .55f < floor) break;
                const float weak = std::min(hit.bits, edge.bits);
                const float spread = std::abs(hit.bits - edge.bits);
                // Add the two null-tail proxies, then charge an extra step penalty.
                const float bits = weak - std::log2(1.f + std::exp2(-spread)) - .55f;
                if (bits < floor) continue;
                auto [entry, inserted] = scores.try_emplace(hit.target, Evidence{0, bits});
                if (!inserted) entry->second.best = std::max(entry->second.best, bits);
            }
        }
        auto& expansion = borrowed[q];
        for (const auto& [target, score] : scores) {
            if (score.best > score.direct) expansion.push_back({std::string(target), score.best});
        }
        if (expansion.size() > hit_limit) limit_hits(expansion);
    });
    parallel(results.size(), threads, [&](int, size_t q) {
        auto& hits = results[q];
        auto& extra = borrowed[q];
        if (extra.empty()) return;
        hits.insert(hits.end(), std::make_move_iterator(extra.begin()), std::make_move_iterator(extra.end()));
        limit_hits(hits);
    });
}

struct TrainingTarget {
    uint32_t id;
    float quality;
};

void train(ProfileBuilder& model, TraceSW& trace, const Profile& profile,
           const std::vector<Protein>& targets, std::vector<TrainingTarget>& selected,
           size_t add_limit) {
    std::sort(selected.begin(), selected.end(), [](auto a, auto b) {
        if (a.quality != b.quality) return a.quality > b.quality;
        return a.id < b.id;
    });
    const size_t goal = model.samples.size() + add_limit;
    size_t attempted = 0;
    for (const auto& match : selected) {
        const auto& target = targets[match.id].seq;
        if (target.size() > 12000000 / std::max<size_t>(1, profile.size())) continue;
        if (++attempted > 120 || model.samples.size() >= goal) break;
        model.add(trace.local(profile, target), target.size(), true);
    }
}

float length_penalty(size_t length) {
    return 4.f * std::log2(std::max(1.0, double(length)) / 155.);
}

float fit_rank(float direct, float fitted) {
    return std::min(fitted + 8.f, direct + 68.f + .25f * std::max(0.f, direct - 40));
}

struct ExhaustiveWorkspace {
    PacketSW sw;
    TraceSW trace;
    StripedSW striped;
    std::vector<int> direct;
    std::vector<int> fitted;
};

void packet_scan(const Profile& profile, const std::vector<Packet>& packets,
                 const std::vector<Protein>& targets, PacketSW& sw,
                 std::vector<int>& output) {
    for (const auto& packet : packets) {
        int score[packet_width];
        sw.scores(profile, packet, targets, score);
        for (int lane = 0; lane < packet.count; ++lane) {
            output[packet.ids[lane]] = score[lane];
        }
    }
}

std::vector<TrainingTarget> direct_examples(const Protein& query, const Profile& profile,
               const std::vector<Protein>& targets, const std::vector<float>& length,
               const std::vector<int>& scores, ExhaustiveWorkspace& work) {
    std::vector<TrainingTarget> training;
    Profile reversed(profile.rbegin(), profile.rend());
    StripedProfile reverse_profile;
    reverse_profile.build(reversed);
    for (uint32_t t = 0; t < targets.size(); ++t) {
        if (targets[t].id == query.id) continue;
        const auto& target = targets[t].seq;
        const float quality = scores[t] - .7f * length[t];
        if (quality < 69 || target.size() * 3 < query.seq.size() || query.seq.size() * 3 < target.size()) continue;
        float adjusted = quality;
        if (quality < 115) {
            const int control = work.striped.local(reverse_profile, target.data(), target.size());
            adjusted -= .65f * std::max(0., control - expected_reverse(query.seq.size(), target.size()) - 4);
        }
        if (adjusted >= 69) training.push_back({t, adjusted});
    }
    return training;
}

std::vector<uint32_t> sequence_ids(size_t count) {
    std::vector<uint32_t> order(count);
    std::iota(order.begin(), order.end(), 0);
    return order;
}

std::vector<float> target_penalties(const std::vector<Protein>& targets) {
    std::vector<float> penalties;
    penalties.reserve(targets.size());
    for (const auto& target : targets) penalties.push_back(length_penalty(target.seq.size()));
    return penalties;
}

class SymmetricScan {
    std::vector<uint16_t> triangle_;
    std::vector<uint32_t> order_;
    std::vector<uint32_t> position_;
    std::vector<Packet> remainder_;

    static size_t row(size_t i) { return i * (i + 1) / 2; }

public:
    SymmetricScan(const std::vector<Protein>& queries, const std::vector<Protein>& targets, int threads) {
        if (queries.size() < 512 || queries.size() > 22000 || queries.size() > targets.size()) return;
        std::vector<uint32_t> match(targets.size(), UINT32_MAX);
        if (&queries == &targets) {
            std::iota(match.begin(), match.end(), 0);
        } else {
            std::unordered_map<std::string_view, uint32_t> index;
            index.reserve(targets.size());
            for (uint32_t i = 0; i < targets.size(); ++i) index.emplace(targets[i].id, i);
            for (uint32_t q = 0; q < queries.size(); ++q) {
                const auto hit = index.find(queries[q].id);
                if (hit == index.end() || targets[hit->second].seq != queries[q].seq) return;
                match[hit->second] = q;
            }
        }
        std::vector<uint32_t> others;
        for (uint32_t t = 0; t < targets.size(); ++t) {
            if (match[t] == UINT32_MAX) others.push_back(t);
            else order_.push_back(t);
        }
        sort_by_length(targets, order_);
        position_.resize(queries.size());
        for (size_t i = 0; i < order_.size(); ++i) position_[match[order_[i]]] = i;
        const auto packets = pack_ordered(targets, order_);
        remainder_ = make_packets(targets, std::move(others));
        triangle_.resize(row(order_.size()));
        std::vector<PacketSW> workspace(threads);
        parallel(order_.size(), threads, [&](int tid, size_t item) {
            const size_t i = order_.size() - 1 - item;
            auto& sw = workspace[tid];
            auto* output = triangle_.data() + row(i);
            const auto profile = sequence_profile(targets[order_[i]].seq);
            for (size_t j = 0; j <= i / packet_width; ++j) {
                int scores[packet_width];
                const auto& packet = packets[j];
                sw.scores(profile, packet, targets, scores);
                const int count = std::min(size_t(packet.count), i - j * packet_width + 1);
                for (int lane = 0; lane < count; ++lane) {
                    output[j * packet_width + lane] = std::min(scores[lane], int(UINT16_MAX));
                }
            }
        });
    }

    bool available() const { return !triangle_.empty(); }

    void scores(size_t qi, const Profile& profile, const std::vector<Protein>& targets,
                PacketSW& sw, std::vector<int>& output) const {
        const size_t i = position_[qi];
        for (size_t j = 0; j < order_.size(); ++j) {
            const uint32_t t = order_[j];
            const int score = j <= i ? triangle_[row(i) + j] : triangle_[row(j) + i];
            output[t] = score != UINT16_MAX ? score : sw.exact.local(profile, targets[t].seq);
        }
        packet_scan(profile, remainder_, targets, sw, output);
    }
};

Results exhaustive(const std::vector<Protein>& queries, const std::vector<Protein>& targets, int threads) {
    Results results(queries.size());
    const auto length = target_penalties(targets);
    PeerGraph graph(queries.size());
    std::vector<uint32_t> peer_target(queries.size(), UINT32_MAX);
    {
        std::unordered_map<std::string_view, uint32_t> by_name;
        for (uint32_t t = 0; t < targets.size(); ++t) by_name.emplace(targets[t].id, t);
        for (uint32_t p = 0; p < queries.size(); ++p) {
            const auto match = by_name.find(queries[p].id);
            if (match != by_name.end() && targets[match->second].seq == queries[p].seq) {
                peer_target[p] = match->second;
            }
        }
    }
    {
        const SymmetricScan symmetric(queries, targets, threads);
        const auto packets = make_packets(targets, sequence_ids(targets.size()));
        std::vector<ExhaustiveWorkspace> workspace(threads);
        parallel(queries.size(), threads, [&](int tid, size_t qi) {
            auto& work = workspace[tid];
            const auto& query = queries[qi];
            const auto profile = sequence_profile(query.seq);
            auto& direct = work.direct;
            direct.resize(targets.size());
            if (symmetric.available()) symmetric.scores(qi, profile, targets, work.sw, direct);
            else packet_scan(profile, packets, targets, work.sw, direct);
            for (uint32_t p = 0; p < queries.size(); ++p) {
                const uint32_t t = peer_target[p];
                if (p == qi || t == UINT32_MAX) continue;
                const float bits = peer_quality(direct[t], query.seq.size(), queries[p].seq.size());
                if (bits >= 28) graph[qi].push_back({p, bits});
            }
            retain_peers(graph[qi]);
            auto training = direct_examples(query, profile, targets, length, direct, work);
            ProfileBuilder model(query.seq);
            train(model, work.trace, profile, targets, training, 28);

            auto& fitted = work.fitted;
            fitted.assign(targets.size(), 0);
            if (!model.samples.empty()) {
                auto first = model.make(2., .25);
                std::vector<uint32_t> plausible;
                plausible.reserve(targets.size() / 2);
                for (const auto& packet : packets) {
                    for (int lane = 0; lane < packet.count; ++lane) {
                        const uint32_t id = packet.ids[lane];
                        if (direct[id] >= 27) plausible.push_back(id);
                    }
                }
                const auto candidates = pack_ordered(targets, plausible);
                packet_scan(first, candidates, targets, work.sw, fitted);

                training.clear();
                for (uint32_t t = 0; t < targets.size(); ++t) {
                    if (targets[t].id == query.id || direct[t] < 46) continue;
                    const float quality = fitted[t] - .7f * length[t];
                    if (quality >= 69) training.push_back({t, quality});
                }
                const size_t initial = model.samples.size();
                train(model, work.trace, first, targets, training, 12);
                if (model.samples.size() > initial) {
                    auto second = model.make(2., .25);
                    std::vector<uint32_t> eligible;
                    for (const auto& packet : candidates) {
                        for (int lane = 0; lane < packet.count; ++lane) {
                            const uint32_t id = packet.ids[lane];
                            if (fitted[id] >= 30 || direct[id] >= 40) eligible.push_back(id);
                        }
                    }
                    std::vector<int> iteration(targets.size());
                    packet_scan(second, pack_ordered(targets, eligible), targets, work.sw, iteration);
                    for (size_t t = 0; t < targets.size(); ++t) {
                        fitted[t] = std::max(fitted[t], std::min(iteration[t], std::max(fitted[t], direct[t]) + 25));
                    }
                }
            }

            auto& hits = results[qi];
            uint32_t best = 0;
            float max_rank = -std::numeric_limits<float>::infinity();
            for (uint32_t t = 0; t < targets.size(); ++t) {
                const float plain = direct[t] - length[t];
                const float learned = fitted[t] - length[t];
                float rank = plain;
                if (fitted[t] > 0 && learned >= 53) rank = std::max(rank, fit_rank(plain, learned));
                if (rank > max_rank) {
                    max_rank = rank;
                    best = t;
                }
                if (rank >= 58) hits.push_back({targets[t].id, bit_score(rank)});
            }
            if (hits.empty()) hits.push_back({targets[best].id, bit_score(max_rank)});
            limit_hits(hits);
        });
    }
    {
        std::unordered_map<std::string_view, uint32_t> by_query;
        for (uint32_t q = 0; q < queries.size(); ++q) {
            if (peer_target[q] != UINT32_MAX) by_query.emplace(queries[q].id, q);
        }
        Results reciprocal(queries.size());
        for (size_t q = 0; q < queries.size(); ++q) {
            if (peer_target[q] == UINT32_MAX) continue;
            for (const auto& hit : results[q]) {
                const auto match = by_query.find(hit.target);
                if (match == by_query.end() || match->second == q) continue;
                const uint32_t other = match->second;
                const float direction_bias = .267f / std::log(2.f)
                    * (length[peer_target[other]] - length[peer_target[q]]);
                const float bits = hit.bits + direction_bias - 1.25f;
                if (bits >= bit_score(58)) reciprocal[other].push_back({queries[q].id, bits});
            }
        }
        parallel(results.size(), threads, [&](int, size_t q) {
            auto& extra = reciprocal[q];
            if (extra.empty()) return;
            results[q].insert(results[q].end(), std::make_move_iterator(extra.begin()), std::make_move_iterator(extra.end()));
            limit_hits(results[q]);
        });
    }
    transfer_hits(graph, 28, threads, results);
    transfer_hits(graph, 32, threads, results);
    return results;
}

struct Window {
    uint32_t query, target, first, last;
    uint32_t size() const { return last - first; }
};

class StreamSearch {
    struct State {
        uint32_t epoch = 0;
        int best, diagonal, recent_diagonal, recent_position;
    };
    struct Worker {
        std::vector<State> states;
        std::vector<uint32_t> active;
        std::vector<Window> windows;
        PacketSW packets;
        StripedSW alignment;
#ifdef TR_COUNTS
        uint64_t n_seeds = 0, n_ungapped = 0, n_aligned = 0;
#endif
    };
    const std::vector<Protein>& queries_;
    int threads_;
    std::array<SeedIndex, seed_shapes> index_;
    struct QueryModel {
        Profile direct, fitted;
        StripedProfile striped, fitted_striped;
    };
    std::vector<QueryModel> models_;
    std::vector<Worker> workers_;
    PeerGraph graph_;

    void seed_matches(const Residues& target, uint32_t epoch, Worker& worker) const {
        constexpr int ungapped_threshold = 29;
        uint64_t window = 0;
        uint32_t invalid = 0;
        for (size_t end = 0; end < target.size(); ++end) {
            const auto aa = target[end];
            window = (window << 4) | seed_letter[aa];
            invalid = (invalid << 1) | (aa >= unknown);
            if (end + 1 < seed_span || (invalid & ((1u << seed_span) - 1))) continue;
            const int tpos = end + 1 - seed_span;
            for (int i = 0; i < seed_shapes; ++i) {
#ifdef __BMI2__
                const uint32_t code = _pext_u64(window, projections[i].mask);
#else
                const uint32_t code = project(window, i);
#endif
                const auto range = index_[i].find(code);
                for (const Seed* seed = range.begin; seed != range.end; ++seed) {
#ifdef TR_COUNTS
                    ++worker.n_seeds;
#endif
                    constexpr uint64_t nibbles = 0x1111111111111ULL;
                    const uint64_t diff = window ^ seed->window;
                    const uint64_t coarse = (diff >> 2) | (diff >> 3);
                    const uint64_t fine = coarse | diff | (diff >> 1);
                    const int context = __builtin_popcountll(~coarse & nibbles)
                        + 2 * __builtin_popcountll(~fine & nibbles);
                    if (context < 16) continue;
                    const uint32_t q = seed->query & ~fitted_seed;
                    const int diag = tpos - int(seed->position);
                    auto& state = worker.states[q];
                    if (state.epoch != epoch) {
                        state = {epoch, 0, 0, diag, tpos - 30};
                    }
                    if (diag == state.recent_diagonal && tpos - state.recent_position < 12) continue;
                    if (state.best >= 45 && std::abs(diag - state.diagonal) < 30) continue;
                    state.recent_diagonal = diag;
                    state.recent_position = tpos;
#ifdef TR_COUNTS
                    ++worker.n_ungapped;
#endif
                    const int strength = (seed->query & fitted_seed)
                        ? ungapped(models_[q].fitted, target, seed->position, tpos, seed_span)
                        : ungapped(queries_[q].seq, target, seed->position, tpos, seed_span);
                    if (strength > state.best) {
                        if (state.best < ungapped_threshold && strength >= ungapped_threshold) worker.active.push_back(q);
                        state.best = strength;
                        state.diagonal = diag;
                    }
                }
            }
        }
    }

public:
    StreamSearch(const std::vector<Protein>& queries, int threads)
        : queries_(queries), threads_(threads), models_(queries.size()), workers_(threads), graph_(queries.size()) {
        std::vector<Residues> consensuses(queries.size()), representatives(queries.size());
        {
            std::vector<ExhaustiveWorkspace> workspace(threads);
            const SymmetricScan symmetric(queries, queries, threads);
            const auto peers = symmetric.available() ? std::vector<Packet>{}
                : make_packets(queries, sequence_ids(queries.size()));
            const auto length = target_penalties(queries);
            parallel(queries.size(), threads, [&](int tid, size_t q) {
                auto& model = models_[q];
                model.direct = sequence_profile(queries[q].seq);
                model.striped.build(model.direct);
                auto& work = workspace[tid];
                auto& scores = work.direct;
                scores.resize(queries.size());
                if (symmetric.available()) symmetric.scores(q, model.direct, queries, work.sw, scores);
                else packet_scan(model.direct, peers, queries, work.sw, scores);
                for (uint32_t p = 0; p < queries.size(); ++p) {
                    if (p == q) continue;
                    const float bits = peer_quality(scores[p], queries[q].seq.size(), queries[p].seq.size());
                    if (bits >= 28) graph_[q].push_back({p, bits});
                }
                retain_peers(graph_[q]);
                ProfileBuilder builder(queries[q].seq);
                auto examples = direct_examples(queries[q], model.direct, queries, length, scores, work);
                train(builder, work.trace, model.direct, queries, examples, 24);
                if (!builder.samples.empty()) {
                    model.fitted = builder.make(2.2, .24);
                    model.fitted_striped.build(model.fitted);
                    consensuses[q] = builder.consensus();
                    representatives[q] = builder.representative();
                }
            });
        }
        std::vector<uint8_t> sensitivity(queries.size());
        for (size_t q = 0; q < queries.size(); ++q) {
            const auto& peers = graph_[q];
            sensitivity[q] = peers.size() < 5 || peers[3].bits < 36;
        }
        parallel(seed_shapes, std::min(threads, seed_shapes), [&](int, size_t i) {
            if (i < standard_shapes) index_[i].build(i, queries, i % 2 ? &representatives : &consensuses);
            else index_[i].build(i, queries, nullptr, &sensitivity);
        });
        for (auto& worker : workers_) worker.states.resize(queries.size());
    }

    void batch(const std::vector<Protein>& targets, Results& results) {
        for (auto& worker : workers_) {
            std::fill(worker.states.begin(), worker.states.end(), State{});
            worker.windows.clear();
        }
        constexpr size_t chunk = 16;
        parallel((targets.size() + chunk - 1) / chunk, threads_, [&](int tid, size_t group) {
            auto& worker = workers_[tid];
            for (size_t ti = group * chunk; ti < std::min((group + 1) * chunk, targets.size()); ++ti) {
                const auto& target = targets[ti].seq;
                worker.active.clear();
                seed_matches(target, ti + 1, worker);
                for (uint32_t q : worker.active) {
                    const auto& state = worker.states[q];
                    const int qlen = queries_[q].seq.size();
                    const int edge = 36 + qlen / 4;
                    const int first = std::max(0, state.diagonal - edge);
                    const int last = std::min(int(target.size()), state.diagonal + qlen + edge);
                    worker.windows.push_back({q, uint32_t(ti), uint32_t(first), uint32_t(last)});
                }
            }
        });

        std::vector<size_t> offsets(queries_.size() + 1);
        for (auto& worker : workers_) {
            for (const auto& window : worker.windows) ++offsets[window.query + 1];
#ifdef TR_COUNTS
            worker.n_aligned += worker.windows.size();
#endif
        }
        std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
        if (offsets.back() == 0) return;
        std::vector<Window> jobs(offsets.back());
        auto next = offsets;
        for (const auto& worker : workers_) {
            for (const auto& window : worker.windows) jobs[next[window.query]++] = window;
        }
        const auto penalties = target_penalties(targets);
        parallel(queries_.size(), threads_, [&](int tid, size_t q) {
            auto& work = workers_[tid];
            auto* windows = jobs.data() + offsets[q];
            const size_t n_windows = offsets[q + 1] - offsets[q];
            auto& hits = results[q];
            const auto& model = models_[q];
            auto accept = [&](const Window& window, int raw, int fitted) {
                const float plain = raw - .75f * penalties[window.target];
                const float learned = fitted - .75f * penalties[window.target];
                float rank = plain;
                if (fitted != 0 && plain < 140 && learned >= 51) rank = std::max(rank, fit_rank(plain, learned));
                if (rank >= 56) hits.push_back({targets[window.target].id, bit_score(rank)});
            };
            if (n_windows < 16) {
                for (size_t i = 0; i < n_windows; ++i) {
                    const auto& w = windows[i];
                    const auto* sequence = targets[w.target].seq.data() + w.first;
                    const int raw = work.alignment.local(model.striped, sequence, w.size());
                    const int fit = model.fitted.empty() || raw - .75f * penalties[w.target] >= 140 ? 0
                        : work.alignment.local(model.fitted_striped, sequence, w.size());
                    accept(w, raw, fit);
                }
            } else {
                std::sort(windows, windows + n_windows, [](const Window& a, const Window& b) {
                    return a.size() < b.size();
                });
                Packet packet;
                for (size_t start = 0; start < n_windows; start += packet_width) {
                    const int count = std::min(n_windows - start, size_t(packet_width));
                    const auto* block = windows + start;
                    packet.count = count;
                    packet.rows.clear();
                    packet.rows.resize(block[count - 1].size());
                    for (int lane = 0; lane < count; ++lane) {
                        const auto& w = block[lane];
                        const auto* sequence = targets[w.target].seq.data() + w.first;
                        for (size_t j = 0; j < w.size(); ++j) packet.rows[j].aa[lane] = sequence[j];
                    }
                    uint8_t direct[packet_width], fitted[packet_width]{};
                    work.packets.bounded(model.direct, packet, direct);
                    if (!model.fitted.empty()) work.packets.bounded(model.fitted, packet, fitted);
                    for (int lane = 0; lane < count; ++lane) {
                        const auto& w = block[lane];
                        const auto* sequence = targets[w.target].seq.data() + w.first;
                        const int raw = direct[lane] != 255 ? direct[lane] : work.packets.exact.local_rows(
                            model.direct.begin(), model.direct.end(), sequence, w.size());
                        int fit = 0;
                        if (raw - .75f * penalties[w.target] < 140) {
                            fit = fitted[lane] != 255 ? fitted[lane] : work.packets.exact.local_rows(
                                model.fitted.begin(), model.fitted.end(), sequence, w.size());
                        }
                        accept(w, raw, fit);
                    }
                }
            }
            if (hits.size() > 2 * hit_limit) limit_hits(hits);
        });
    }

    void finish(Results& results) const {
        parallel(results.size(), threads_, [&](int, size_t q) { limit_hits(results[q]); });
        transfer_hits(graph_, 28, threads_, results);
        transfer_hits(graph_, 32, threads_, results);
    }

#ifdef TR_COUNTS
    ~StreamSearch() {
        uint64_t seeds=0, ungapped=0, aligned=0;
        for (auto& worker : workers_) {
            seeds += worker.n_seeds;
            ungapped += worker.n_ungapped;
            aligned += worker.n_aligned;
        }
        std::fprintf(stderr, "seeds=%lu ungapped=%lu aligned=%lu\n",
                     (unsigned long)seeds, (unsigned long)ungapped, (unsigned long)aligned);
    }
#endif
};

bool read_batch(Fasta& reader, std::vector<Protein>& targets, uint64_t& letters) {
    targets.clear();
    constexpr size_t max_records = 32768;
    constexpr size_t max_letters = 24 * 1024 * 1024;
    targets.reserve(max_records);
    size_t batch_letters = 0;
    Protein protein;
    while (targets.size() < max_records && batch_letters < max_letters) {
        if (!reader.read(protein)) {
            letters += batch_letters;
            return false;
        }
        batch_letters += protein.seq.size();
        targets.push_back(std::move(protein));
    }
    letters += batch_letters;
    return true;
}

void write_output(const char* path, const std::vector<Protein>& queries, const Results& results, uint64_t letters) {
    FILE* output = std::fopen(path, "wb");
    if (!output) throw std::runtime_error(std::string("cannot open output ") + path);
    std::vector<char> buffer(1 << 20);
    std::setvbuf(output, buffer.data(), _IOFBF, buffer.size());
    for (size_t q = 0; q < queries.size(); ++q) {
        const double space = double(std::max<uint64_t>(letters, 1)) * std::max(queries[q].seq.size(), size_t(1));
        for (const auto& hit : results[q]) {
            std::fprintf(output, "%s\t%s\t%.6g\t%.5f\n", queries[q].id.c_str(), hit.target.c_str(),
                         space * std::exp2(-hit.bits), hit.bits);
        }
    }
    const bool error = std::ferror(output);
    if (std::fclose(output) != 0 || error) throw std::runtime_error("error writing hits");
}

int run(const char* qpath, const char* tpath, const char* output, int threads) {
    Fasta query_reader(qpath);
    std::vector<Protein> queries;
    std::unordered_set<std::string> ids;
    for (Protein query; query_reader.read(query);) {
        if (ids.insert(query.id).second) queries.push_back(std::move(query));
    }
    if (queries.empty()) throw std::runtime_error("query FASTA has no records");
    Fasta target_reader(tpath);
    std::vector<Protein> targets;
    uint64_t letters = 0;
    const bool more = read_batch(target_reader, targets, letters);
    if (targets.empty()) throw std::runtime_error("target FASTA has no records");

    Results results;
#ifdef TR_FORCE_STREAM
    const bool exhaustive_path = false;
#else
    const bool exhaustive_path = !more;
#endif
    (void)more;
    if (exhaustive_path) {
        results = exhaustive(queries, targets, threads);
    } else {
        results.resize(queries.size());
        const Protein fallback = targets.front();
#ifdef TR_COUNTS
        const auto started = std::chrono::steady_clock::now();
#endif
        StreamSearch search(queries, threads);
#ifdef TR_COUNTS
        const auto indexed = std::chrono::steady_clock::now();
#endif
        search.batch(targets, results);
        while (read_batch(target_reader, targets, letters)) search.batch(targets, results);
        if (!targets.empty()) search.batch(targets, results);
        search.finish(results);
        if (std::all_of(results.begin(), results.end(), [](const auto& hits) { return hits.empty(); })) {
            ScalarSW alignment;
            size_t best = 0;
            int best_score = -1;
            for (size_t q = 0; q < queries.size(); ++q) {
                const int score = alignment.local(queries[q].seq, fallback.seq);
                if (score > best_score) {
                    best = q;
                    best_score = score;
                }
            }
            results[best].push_back({fallback.id, bit_score(best_score)});
        }
#ifdef TR_COUNTS
        const auto ended = std::chrono::steady_clock::now();
        std::fprintf(stderr, "preparation=%.3f scan=%.3f\n", std::chrono::duration<double>(indexed-started).count(),
                     std::chrono::duration<double>(ended-indexed).count());
#endif
    }
    write_output(output, queries, results, letters);
    return 0;
}

} // namespace tr

int main(int argc, char** argv) {
    if (argc != 5) {
        std::fprintf(stderr, "Usage: %s queries.faa db.faa out.tsv threads\n", argv[0]);
        return 2;
    }
    try {
        size_t end = 0;
        const int threads = std::stoi(argv[4], &end);
        if (argv[4][end] != '\0' || threads < 1) throw std::runtime_error("threads must be a positive integer");
        return tr::run(argv[1], argv[2], argv[3], threads);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "TrellisRay: %s\n", e.what());
        return 1;
    }
}
