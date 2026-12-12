#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace tr {

using Residues = std::vector<uint8_t>;
constexpr uint8_t unknown = 20;
// BLOSUM62, in ARNDCQEGHILKMFPSTWYV order. Slot 20 holds an unknown.
inline constexpr int8_t blosum[21][21] = {
    { 4,-1,-2,-2, 0,-1,-1, 0,-2,-1,-1,-1,-1,-2,-1, 1, 0,-3,-2, 0,-3},
    {-1, 5, 0,-2,-3, 1, 0,-2, 0,-3,-2, 2,-1,-3,-2,-1,-1,-3,-2,-3,-3},
    {-2, 0, 6, 1,-3, 0, 0, 0, 1,-3,-3, 0,-2,-3,-2, 1, 0,-4,-2,-3,-3},
    {-2,-2, 1, 6,-3, 0, 2,-1,-1,-3,-4,-1,-3,-3,-1, 0,-1,-4,-3,-3,-3},
    { 0,-3,-3,-3, 9,-3,-4,-3,-3,-1,-1,-3,-1,-2,-3,-1,-1,-2,-2,-1,-3},
    {-1, 1, 0, 0,-3, 5, 2,-2, 0,-3,-2, 1, 0,-3,-1, 0,-1,-2,-1,-2,-3},
    {-1, 0, 0, 2,-4, 2, 5,-2, 0,-3,-3, 1,-2,-3,-1, 0,-1,-3,-2,-2,-3},
    { 0,-2, 0,-1,-3,-2,-2, 6,-2,-4,-4,-2,-3,-3,-2, 0,-2,-2,-3,-3,-3},
    {-2, 0, 1,-1,-3, 0, 0,-2, 8,-3,-3,-1,-2,-1,-2,-1,-2,-2, 2,-3,-3},
    {-1,-3,-3,-3,-1,-3,-3,-4,-3, 4, 2,-3, 1, 0,-3,-2,-1,-3,-1, 3,-3},
    {-1,-2,-3,-4,-1,-2,-3,-4,-3, 2, 4,-2, 2, 0,-3,-2,-1,-2,-1, 1,-3},
    {-1, 2, 0,-1,-3, 1, 1,-2,-1,-3,-2, 5,-1,-3,-1, 0,-1,-3,-2,-2,-3},
    {-1,-1,-2,-3,-1, 0,-2,-3,-2, 1, 2,-1, 5, 0,-2,-1,-1,-1,-1, 1,-3},
    {-2,-3,-3,-3,-2,-3,-3,-3,-1, 0, 0,-3, 0, 6,-4,-2,-2, 1, 3,-1,-3},
    {-1,-2,-2,-1,-3,-1,-1,-2,-2,-3,-3,-1,-2,-4, 7,-1,-1,-4,-3,-2,-3},
    { 1,-1, 1, 0,-1, 0, 0, 0,-1,-2,-2, 0,-1,-2,-1, 4, 1,-3,-2,-2,-3},
    { 0,-1, 0,-1,-1,-1,-1,-2,-2,-1,-1,-1,-1,-2,-1, 1, 5,-2,-2, 0,-3},
    {-3,-3,-4,-4,-2,-2,-3,-2,-2,-3,-2,-3,-1, 1,-4,-3,-2,11, 2,-3,-3},
    {-2,-2,-2,-3,-2,-1,-2,-3, 2,-1,-1,-2,-1, 3,-3,-2,-2, 2, 7,-1,-3},
    { 0,-3,-3,-3,-1,-2,-2,-3,-3, 3, 1,-2, 1,-1,-2,-2, 0,-3,-1, 4,-3},
    {-3,-3,-3,-3,-3,-3,-3,-3,-3,-3,-3,-3,-3,-3,-3,-3,-3,-3,-3,-3,-3},
};

struct Protein {
    std::string id;
    Residues seq;
};

inline const auto encoding = [] {
    std::array<uint8_t, 256> table;
    table.fill(unknown);
    std::string letters = "ARNDCQEGHILKMFPSTWYV";
    for (size_t i = 0; i < letters.size(); ++i) {
        table[uint8_t(letters[i])] = i;
        table[uint8_t(letters[i] + ('a' - 'A'))] = i;
    }
    return table;
}();

inline bool whitespace(unsigned char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
}

class Fasta {
    FILE* file_;
    char* buffer_ = nullptr;
    size_t capacity_ = 0;
    std::vector<char> io_buffer_ = std::vector<char>(1 << 20);
    std::string pending_;

    std::string identifier(const char* begin, const char* end) {
        while (begin != end && whitespace(*begin)) ++begin;
        const char* stop = begin;
        while (stop != end && !whitespace(*stop)) ++stop;
        if (stop == begin) throw std::runtime_error("FASTA header has no identifier");
        return std::string(begin, stop);
    }

public:
    explicit Fasta(const char* path) : file_(std::fopen(path, "rb")) {
        if (!file_) throw std::runtime_error(std::string("cannot open ") + path);
        std::setvbuf(file_, io_buffer_.data(), _IOFBF, io_buffer_.size());
    }
    Fasta(const Fasta&) = delete;
    Fasta& operator=(const Fasta&) = delete;
    ~Fasta() {
        std::fclose(file_);
        std::free(buffer_);
    }

    bool read(Protein& protein) {
        protein.id = std::move(pending_);
        pending_.clear();
        protein.seq.clear();
        ssize_t size;
        while ((size = ::getline(&buffer_, &capacity_, file_)) >= 0) {
            if (size && buffer_[0] == '>') {
                pending_ = identifier(buffer_ + 1, buffer_ + size);
                if (!protein.id.empty()) return true;
                protein.id = std::move(pending_);
                pending_.clear();
            } else if (!protein.id.empty()) {
                const char* end = buffer_ + size;
                while (end != buffer_ && whitespace(end[-1])) --end;
                size_t write = protein.seq.size();
                protein.seq.resize(write + (end - buffer_));
                for (const char* c = buffer_; c != end; ++c) {
                    if (!whitespace(*c)) protein.seq[write++] = encoding[uint8_t(*c)];
                }
                protein.seq.resize(write);
            }
        }
        if (std::ferror(file_)) throw std::runtime_error("error reading FASTA");
        return !protein.id.empty();
    }
};

} // namespace tr
