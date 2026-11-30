#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

constexpr int element_slots = 26 * 27;
constexpr int hydrogen = ('H' - 'A') * 27;
constexpr uint8_t skip = 1;
constexpr uint8_t bare_atom = 2;
constexpr uint8_t bracket = 3;

int code(char capital, char suffix = '\0') {
    return (capital - 'A') * 27 + (suffix ? suffix - 'a' + 1 : 0);
}

uint64_t weight(uint64_t code) {
    uint64_t value = code + 0x9e3779b97f4a7c15ULL;
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31);
}

enum class Status { complete, foreign_element, wildcard, unsupported, empty };

struct TokenTable {
    std::array<uint8_t, 128> kind{};
    std::array<int, 128> bare{};
    std::array<bool, element_slots> known{};
    std::array<uint64_t, element_slots> weights{};

    TokenTable() {
        std::istringstream symbols(
            "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn "
            "Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce "
            "Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn "
            "Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og");
        for (std::string symbol; symbols >> symbol;) {
            const int atom = code(symbol.front(), symbol.size() == 2 ? symbol.back() : '\0');
            known[atom] = true;
            weights[atom] = weight(atom);
        }
        for (const char c : std::string_view("BCNOPSFIbcnops")) {
            kind[c] = bare_atom;
            bare[c] = code(c >= 'a' ? static_cast<char>(c - 'a' + 'A') : c);
        }
        // Chirality, optional atom hydrogens, charge, atom class and isotopic
        // annotations live inside brackets. Bare lower-case atoms have their
        // own tokens so, for example, Cn is carbon plus aromatic nitrogen.
        kind['['] = bracket;
        for (const char c : std::string_view("0123456789()-=#$:/\\.%")) {
            kind[c] = skip;
        }
    }
};

int bracket_atom(const char *&p, const char *end) {
    while (p < end && *p >= '0' && *p <= '9') {
        ++p;
    }
    if (p == end) {
        return -1;
    }
    int atom = -1;
    const char first = *p++;
    if (first >= 'A' && first <= 'Z') {
        const char suffix = p < end && *p >= 'a' && *p <= 'z' ? *p++ : '\0';
        atom = code(first, suffix);
    } else if ((first == 'a' || first == 's') && p < end && *p == (first == 'a' ? 's' : 'e')) {
        atom = code(static_cast<char>(first - 'a' + 'A'), *p++);
    } else if (std::string_view("bcnops").find(first) != std::string_view::npos) {
        atom = code(static_cast<char>(first - 'a' + 'A'));
    } else if (first == '*') {
        atom = -2;
    }
    const auto close = static_cast<const char *>(std::memchr(p, ']', static_cast<size_t>(end - p)));
    if (!close) {
        return -1;
    }
    p = close + 1;
    return atom;
}

using Counts = std::array<uint16_t, element_slots>;
using Mask = std::array<bool, element_slots>;

Status read_counts(std::string_view line, const TokenTable &tokens, const Mask &allowed,
                   uint64_t &fingerprint, Counts *counts = nullptr) {
    const char *p = line.data();
    const char *end = p + line.size();
    bool has_heavy_atom = false;
    fingerprint = 0;
    while (p < end) {
        const auto ch = static_cast<unsigned char>(*p++);
        const auto type = ch < tokens.kind.size() ? tokens.kind[ch] : 0;
        if (type == skip) {
            continue;
        }
        int atom;
        if (type == bare_atom) {
            atom = tokens.bare[ch];
            if (p < end && ((ch == 'C' && *p == 'l') || (ch == 'B' && *p == 'r') || (ch == 's' && *p == 'e'))) {
                atom = code(ch == 's' ? 'S' : static_cast<char>(ch), *p++);
            }
        } else if (type == bracket) {
            atom = bracket_atom(p, end);
            if (atom == -2) {
                return Status::wildcard;
            }
            if (atom < 0 || !tokens.known[atom]) {
                return Status::unsupported;
            }
        } else if (ch == 'a' && p < end && *p == 's') {
            atom = code('A', *p++);
        } else {
            return ch == '*' ? Status::wildcard : Status::unsupported;
        }
        if (atom == hydrogen) {
            continue;
        }
        if (!allowed[atom]) {
            return Status::foreign_element;
        }
        has_heavy_atom = true;
        fingerprint += tokens.weights[atom];
        if (counts) {
            if ((*counts)[atom] == std::numeric_limits<uint16_t>::max()) {
                return Status::unsupported;
            }
            ++(*counts)[atom];
        }
    }
    return has_heavy_atom ? Status::complete : Status::empty;
}

struct Target {
    std::string signature;
    Counts counts{};
    uint64_t hits = 0;
};

Target load_target(std::string signature, const TokenTable &tokens, Mask &allowed, uint64_t &fingerprint) {
    Target result{std::move(signature)};
    std::string_view text = result.signature;
    for (size_t i = 0; i < text.size();) {
        if (text[i] < 'A' || text[i] > 'Z') {
            throw std::invalid_argument("invalid target element");
        }
        const char first = text[i++];
        const char suffix = i < text.size() && text[i] >= 'a' && text[i] <= 'z' ? text[i++] : '\0';
        const int atom = code(first, suffix);
        if (!tokens.known[atom] || atom == hydrogen || result.counts[atom]) {
            throw std::invalid_argument("target contains hydrogen, unknown or duplicate element");
        }
        uint32_t count = 0;
        if (i < text.size() && text[i] == '0') {
            throw std::invalid_argument("invalid target atom count");
        }
        while (i < text.size() && text[i] >= '0' && text[i] <= '9') {
            count = 10 * count + (text[i++] - '0');
            if (count > std::numeric_limits<uint16_t>::max()) {
                throw std::invalid_argument("target atom count overflow");
            }
        }
        count = count ? count : 1;
        result.counts[atom] = static_cast<uint16_t>(count);
        allowed[atom] = true;
        fingerprint += count * tokens.weights[atom];
    }
    return result;
}

bool sample_line(std::string_view line) {
    return !line.empty() && line.size() <= 512 && std::all_of(line.begin(), line.end(), [](unsigned char c) {
        return c >= 33 && c <= 126;
    });
}

int scan(const char *target_file, const char *sample_file) {
    std::ios::sync_with_stdio(false);
    const TokenTable tokens;
    Mask allowed{};
    std::unordered_map<uint64_t, std::vector<size_t>> lookup;
    std::vector<Target> targets;
    std::ifstream keys(target_file);
    std::string prior;
    for (std::string line; std::getline(keys, line);) {
        if (line.empty() || (!prior.empty() && line <= prior)) {
            throw std::invalid_argument("targets must be nonempty, sorted and distinct");
        }
        prior = line;
        uint64_t fingerprint = 0;
        auto target = load_target(std::move(line), tokens, allowed, fingerprint);
        for (const auto index : lookup[fingerprint]) {
            if (target.counts == targets[index].counts) {
                throw std::invalid_argument("targets repeat a heavy composition under alternate text");
            }
        }
        lookup[fingerprint].push_back(targets.size());
        targets.push_back(std::move(target));
    }
    if (!keys.eof() || targets.empty()) {
        throw std::invalid_argument("missing heavy compositions");
    }
    std::ofstream samples(sample_file);
    if (!samples) {
        throw std::runtime_error("cannot write bounded diagnostic samples");
    }
    std::array<uint64_t, 5> disposition{};
    std::array<unsigned, 5> excluded_samples{};
    unsigned hit_samples = 0;
    uint64_t matches = 0, collision_no_matches = 0, processed_bytes = 0;
    constexpr size_t block_size = 8 * 1024 * 1024;
    constexpr size_t maximum_line = 1024 * 1024;
    std::vector<char> buffer(block_size + maximum_line);
    size_t carry = 0;
    for (;;) {
        std::cin.read(buffer.data() + carry, block_size);
        const size_t received = static_cast<size_t>(std::cin.gcount());
        const char *p = buffer.data();
        const char *end = p + carry + received;
        processed_bytes += received;
        while (p < end) {
            const auto newline = static_cast<const char *>(std::memchr(p, '\n', static_cast<size_t>(end - p)));
            if (!newline) {
                break;
            }
            std::string_view line(p, static_cast<size_t>(newline - p));
            p = newline + 1;
            uint64_t fingerprint;
            const Status status = read_counts(line, tokens, allowed, fingerprint);
            const auto bin = static_cast<size_t>(status);
            ++disposition[bin];
            if (status != Status::complete) {
                if (excluded_samples[bin] < 3 && sample_line(line)) {
                    samples << "exclusion\t" << bin << '\t' << line << '\n';
                    ++excluded_samples[bin];
                }
                continue;
            }
            const auto it = lookup.find(fingerprint);
            if (it == lookup.end()) {
                continue;
            }
            // Hash lookup only routes a record. Exact vectors decide
            // membership, so a hash collision cannot admit a wrong formula.
            Counts counts{};
            if (read_counts(line, tokens, allowed, fingerprint, &counts) != Status::complete) {
                ++collision_no_matches;
                continue;
            }
            bool matched = false;
            for (const auto index : it->second) {
                auto &target = targets[index];
                if (counts == target.counts) {
                    ++matches;
                    ++target.hits;
                    if (hit_samples < 64 && target.hits == 1 && sample_line(line)) {
                        samples << "heavy_match\t" << target.signature << '\t' << line << '\n';
                        ++hit_samples;
                    }
                    matched = true;
                    break;
                }
            }
            collision_no_matches += !matched;
        }
        carry = static_cast<size_t>(end - p);
        if (carry > maximum_line) {
            throw std::runtime_error("prefix reached an unsupported record beyond 1 MiB");
        }
        std::memmove(buffer.data(), p, carry);
        if (!received) {
            break;
        }
    }
    if (!std::cin.eof() || std::cin.bad()) {
        throw std::runtime_error("cannot read decompressed input");
    }
    samples.close();
    if (!samples) {
        throw std::runtime_error("cannot finish diagnostic samples");
    }
    for (const auto &target : targets) {
        std::cout << "target\t" << target.signature << '\t' << target.hits << '\n';
    }
    std::cout << "stream\t" << processed_bytes << '\t' << carry << '\t' << matches << '\t' << collision_no_matches;
    for (const auto count : disposition) {
        std::cout << '\t' << count;
    }
    std::cout << '\n';
    return std::cout ? 0 : 1;
}

}  // namespace

int main(int argc, char **argv) {
    if (argc != 3) {
        std::cerr << "usage: los_blind_formula_scan heavy_compositions.txt diagnostic_samples.tsv\n";
        return 2;
    }
    try {
        return scan(argv[1], argv[2]);
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
