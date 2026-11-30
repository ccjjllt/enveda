// Reuse the sealed heavy-atom lexer without changing its scan or CLI.
#define main los_blind_heavy_formula_main
#include "los_blind_formula_scan.cpp"
#undef main

#include <queue>

namespace {

enum class Exact { ready, atom, bracket, charge, isotope, fragments, aromatic, graph, valence, capacity, size };
constexpr std::array<std::string_view, static_cast<size_t>(Exact::size)> exact_names{
    "ready", "atom", "bracket", "charge", "isotope", "fragments", "aromatic", "graph", "valence", "capacity"
};

// Only hydrogen accounting is needed here. Keep valence and aromatic degree,
// and remember the endpoints of open ring edges and branch heads.
struct Atom {
    char type;
    int explicit_h;
    int bond_order = 0;
    int aromatic_degree = 0;
};

struct Ring {
    uint64_t epoch = 0;
    int atom = 0;
    int bond = 0;
};

class HydrogenCounter {
    static constexpr int aromatic_bond = 4;
    std::array<Atom, 512> atoms{};
    std::array<std::pair<int, int>, 512> branches{};
    std::array<Ring, 100> rings{};
    uint64_t epoch = 0;

    static bool aromatic(char c) { return c >= 'a' && c <= 'z'; }
    static bool digit(char c) { return c >= '0' && c <= '9'; }
    static bool supported(char c) { return std::string_view("HBCNOPSFIcnos").find(c) != std::string_view::npos; }

    static Exact read_atom(char &type, int &explicit_h, const char *&p, const char *end) {
        bool enclosed = type == '[';
        if (enclosed) {
            if (p == end) return Exact::bracket;
            if (digit(*p)) return Exact::isotope;
            type = *p++;
        }
        if (!supported(type) || (!enclosed && type == 'H')) {
            return aromatic(type) ? Exact::aromatic : Exact::atom;
        }
        if (p < end && ((type == 'C' && *p == 'l') || (type == 'B' && *p == 'r'))) {
            type = 'F';  // Cl and Br share monovalent hydrogen accounting.
            ++p;
        }
        if (!enclosed) return Exact::ready;
        if (p < end && *p == '@') {
            ++p;
            if (p < end && *p == '@') ++p;
#ifdef LOS_EXPLICIT_TETRAHEDRAL
            else if (end - p >= 3 && p[0] == 'T' && p[1] == 'H' && (p[2] == '1' || p[2] == '2')) {
                p += 3;
            }
#endif
        }
        explicit_h = 0;
        if (p < end && *p == 'H') {
            ++p;
            explicit_h = 1;
            if (p < end && digit(*p)) explicit_h = *p++ - '0';
        }
        if (p < end && (*p == '+' || *p == '-')) return Exact::charge;
        if (p == end || *p++ != ']') return Exact::bracket;
        if (aromatic(type) && (type != 'n' || explicit_h != 1)) return Exact::aromatic;
        return Exact::ready;
    }

    bool link(int i, int j, int bond) {
        if (i == j) return false;
        Atom &a = atoms[i], &b = atoms[j];
        const bool both_aromatic = aromatic(a.type) && aromatic(b.type);
        if (!bond) bond = both_aromatic ? aromatic_bond : 1;
        if (bond == aromatic_bond) {
            if (!both_aromatic) return false;
            ++a.aromatic_degree;
            ++b.aromatic_degree;
        } else {
            a.bond_order += bond;
            b.bond_order += bond;
        }
        return true;
    }

    static Exact atom_h(const Atom &a, int &total) {
        if (aromatic(a.type)) {
            if (a.type == 'c' && a.explicit_h < 0 &&
                ((a.aromatic_degree == 2 && a.bond_order <= 1) ||
                 (a.aromatic_degree == 3 && !a.bond_order))) {
                total += 3 - a.aromatic_degree - a.bond_order;
                return Exact::ready;
            }
            if (a.aromatic_degree == 2 &&
                ((!a.bond_order && (a.type == 'n' || a.type == 's' || a.type == 'o')) ||
                 (a.type == 'n' && a.explicit_h < 0 && a.bond_order == 1))) {
                if (a.explicit_h > 0) total += a.explicit_h;
                return Exact::ready;
            }
            return Exact::aromatic;
        }
        int valence;
        switch (a.type) {
            case 'H': case 'F': case 'I': valence = 1; break;
            case 'B': case 'N': valence = 3; break;
            case 'C': valence = 4; break;
            case 'O': valence = 2; break;
            case 'P': valence = a.bond_order <= 3 ? 3 : 5; break;
            case 'S': valence = a.bond_order <= 2 ? 2 : (a.bond_order <= 4 ? 4 : 6); break;
            default: return Exact::atom;
        }
        if (a.bond_order > valence || (a.explicit_h >= 0 && a.bond_order + a.explicit_h > valence)) {
            return Exact::valence;
        }
        if (a.type == 'H') {
            if (a.explicit_h != 0) return Exact::bracket;
            ++total;
        } else {
            total += a.explicit_h >= 0 ? a.explicit_h : valence - a.bond_order;
        }
        return Exact::ready;
    }

public:
    Exact count(std::string_view line, int &total) {
        ++epoch;
        int atom_count = 0, depth = 0, open_rings = 0, current = -1, next_bond = 0;
        const char *p = line.data(), *end = p + line.size();
        while (p != end) {
            char c = *p++;
            if (c == '.') return Exact::fragments;
            if (c == '(') {
                if (current < 0 || next_bond) return Exact::graph;
                if (depth == static_cast<int>(branches.size())) return Exact::capacity;
                branches[depth++] = {current, atom_count};
                continue;
            }
            if (c == ')') {
                if (!depth || next_bond || branches[depth - 1].second == atom_count) return Exact::graph;
                current = branches[--depth].first;
                continue;
            }
            if (digit(c) || c == '%') {
                if (current < 0) return Exact::graph;
                int id = c - '0';
                if (c == '%') {
                    if (end - p < 2 || !digit(p[0]) || !digit(p[1])) return Exact::graph;
                    id = 10 * (p[0] - '0') + p[1] - '0';
                    p += 2;
                }
                Ring &ring = rings[id];
                if (ring.epoch == epoch) {
                    if ((ring.bond && next_bond && ring.bond != next_bond) ||
                        !link(ring.atom, current, next_bond ? next_bond : ring.bond)) return Exact::graph;
                    ring.epoch = 0;
                    --open_rings;
                } else {
                    ring = {epoch, current, next_bond};
                    ++open_rings;
                }
                next_bond = 0;
                continue;
            }
            const int bond = c == '=' ? 2 : (c == '#' ? 3 : (c == ':' ? aromatic_bond :
                             (c == '-' || c == '/' || c == '\\' ? 1 : 0)));
            if (bond) {
                if (current < 0 || next_bond) return Exact::graph;
                next_bond = bond;
                continue;
            }
            if (atom_count == static_cast<int>(atoms.size())) return Exact::capacity;
            int explicit_h = -1;
            const Exact status = read_atom(c, explicit_h, p, end);
            if (status != Exact::ready) return status;
            atoms[atom_count] = Atom{c, explicit_h};
            if (current >= 0 && !link(current, atom_count, next_bond)) return Exact::graph;
            current = atom_count++;
            next_bond = 0;
        }
        if (!atom_count || depth || open_rings || next_bond) return Exact::graph;
        total = 0;
        for (int i = 0; i < atom_count; ++i) {
            const Exact status = atom_h(atoms[i], total);
            if (status != Exact::ready) return status;
        }
        return Exact::ready;
    }
};

struct Formula {
    std::string text;
    uint64_t rows = 0;
};

struct Group {
    Target heavy;
    std::unordered_map<int, Formula> formulas;
    uint64_t unresolved = 0;
};

struct Sample {
    uint64_t hash, ordinal;
    int hydrogen;
    std::string_view heavy;
    std::string_view formula;
    std::string literal;

    bool operator<(const Sample &other) const { return hash < other.hash; }
};

using Samples = std::priority_queue<Sample>;

void retain(Samples &retained, uint64_t row, int h, std::string_view heavy_text,
            std::string_view formula, std::string_view line) {
    constexpr unsigned budget = 192;
    const uint64_t hash = weight(row);
    if (retained.size() == budget && hash >= retained.top().hash) return;
    if (!sample_line(line)) return;
    if (retained.size() == budget) retained.pop();
    retained.push(Sample{hash, row, h, heavy_text, formula, std::string(line)});
}

int scan_exact(const char *target_file, const char *sample_file, const char *slow_file) {
    std::ios::sync_with_stdio(false);
    const TokenTable tokens;
    Mask allowed{};
    std::unordered_map<uint64_t, std::vector<size_t>> lookup;
    std::vector<Group> groups;
    std::ifstream input(target_file);
    std::string last_heavy;
    for (std::string line; std::getline(input, line);) {
        const size_t a = line.find('\t'), b = line.find('\t', a + 1);
        if (a == std::string::npos || b == std::string::npos || b + 1 == line.size()) {
            throw std::invalid_argument("Expected a TSV of heavy composition, H count, Hill formula");
        }
        const std::string heavy_text = line.substr(0, a), h_text = line.substr(a + 1, b - a - 1);
        size_t parsed = 0;
        const int h = std::stoi(h_text, &parsed);
        if (h < 0 || parsed != h_text.size() || heavy_text < last_heavy) {
            throw std::invalid_argument("Invalid or unsorted formula target");
        }
        if (heavy_text != last_heavy) {
            uint64_t hash = 0;
            auto target = load_target(heavy_text, tokens, allowed, hash);
            lookup[hash].push_back(groups.size());
            groups.push_back(Group{std::move(target), {}, 0});
            last_heavy = heavy_text;
        }
        if (groups.empty() || !groups.back().formulas.emplace(h, Formula{line.substr(b + 1)}).second) {
            throw std::invalid_argument("Duplicate target formula");
        }
    }
    if (!input.eof() || groups.empty()) throw std::invalid_argument("Missing exact formula targets");
    std::ofstream diagnostics(sample_file);
    std::ofstream slow;
    if (slow_file) slow.open(slow_file);
    if (!diagnostics || (slow_file && !slow)) throw std::runtime_error("Cannot open diagnostics");

    HydrogenCounter parser;
    std::array<uint64_t, 5> heavy_status{};
    std::array<uint64_t, exact_names.size()> exact_status{};
    constexpr size_t fast_nonmatch_bin = exact_names.size() + 5;
    constexpr size_t tetrahedral_match_bin = fast_nonmatch_bin + 1;
    constexpr size_t tetrahedral_nonmatch_bin = fast_nonmatch_bin + 2;
    std::array<Samples, tetrahedral_nonmatch_bin + 1> samples;
    uint64_t rows = 0, decoded = 0, collisions = 0, full_hits = 0;
    constexpr size_t block_size = 8 * 1024 * 1024, maximum_line = 1024 * 1024;
    std::vector<char> buffer(block_size + maximum_line);
    size_t carry = 0;
    for (;;) {
        std::cin.read(buffer.data() + carry, block_size);
        const auto received = static_cast<size_t>(std::cin.gcount());
        decoded += received;
        const char *p = buffer.data(), *end = p + carry + received;
        while (p < end) {
            const auto newline = static_cast<const char *>(std::memchr(p, '\n', static_cast<size_t>(end - p)));
            if (!newline) break;
            const std::string_view line(p, static_cast<size_t>(newline - p));
            p = newline + 1;
            ++rows;
            uint64_t fingerprint = 0;
            const auto status = read_counts(line, tokens, allowed, fingerprint);
            const auto index = static_cast<size_t>(status);
            ++heavy_status[index];
            if (status != Status::complete) {
                retain(samples[exact_names.size() + index], rows, -1, {}, {}, line);
                if (slow_file && status != Status::foreign_element) slow << rows << '\t' << line << '\n';
                continue;
            }
            const auto it = lookup.find(fingerprint);
            Group *group = nullptr;
            if (it != lookup.end()) {
                Counts counts{};
                if (read_counts(line, tokens, allowed, fingerprint, &counts) == Status::complete) {
                    for (const auto candidate : it->second) {
                        if (counts == groups[candidate].heavy.counts) {
                            group = &groups[candidate];
                            break;
                        }
                    }
                }
                collisions += group == nullptr;
            }
            if (!group) {
                retain(samples[exact_names.size()], rows, -1, {}, {}, line);
                continue;
            }
            ++group->heavy.hits;
            int h = 0;
            const Exact result = parser.count(line, h);
            const auto bin = static_cast<size_t>(result);
            ++exact_status[bin];
            if (result != Exact::ready) {
                ++group->unresolved;
                retain(samples[bin], rows, -1, group->heavy.signature, {}, line);
                if (slow_file) slow << rows << '\t' << line << '\n';
                continue;
            }
            const auto fit = group->formulas.find(h);
            bool tetrahedral_class = false;
#ifdef LOS_EXPLICIT_TETRAHEDRAL
            tetrahedral_class = line.find("@TH") != std::string_view::npos;
#endif
            if (fit != group->formulas.end()) {
                ++full_hits;
                ++fit->second.rows;
                retain(samples[tetrahedral_class ? tetrahedral_match_bin : 0], rows, h,
                       group->heavy.signature, fit->second.text, line);
            } else {
                retain(samples[tetrahedral_class ? tetrahedral_nonmatch_bin : fast_nonmatch_bin], rows, h,
                       group->heavy.signature, {}, line);
            }
        }
        carry = static_cast<size_t>(end - p);
        if (carry > maximum_line) throw std::runtime_error("Prefix record exceeds 1 MiB");
        std::memmove(buffer.data(), p, carry);
        if (!received) break;
    }
    if (!std::cin.eof() || std::cin.bad()) throw std::runtime_error("Cannot read decompressed input");
    constexpr std::array<std::string_view, 5> lexical_names{
        "heavy_miss", "foreign_element", "wildcard", "unsupported_lexical", "empty_heavy"
    };
    constexpr std::array<std::string_view, 3> ready_names{
        "fast_nonmatch", "fast_tetrahedral_match", "fast_tetrahedral_nonmatch"
    };
    for (size_t i = 0; i < samples.size(); ++i) {
        const auto name = i == 0 ? "fast_match" : (i >= fast_nonmatch_bin ? ready_names[i - fast_nonmatch_bin] :
                          (i < exact_names.size() ? exact_names[i] : lexical_names[i - exact_names.size()]));
        auto &bin = samples[i];
        while (!bin.empty()) {
            const auto &s = bin.top();
            diagnostics << name << '\t' << s.ordinal << '\t' << s.hydrogen << '\t' << s.heavy << '\t'
                        << s.formula << '\t' << s.literal << '\n';
            bin.pop();
        }
    }
    diagnostics.close();
    if (slow_file) slow.close();
    if (!diagnostics || (slow_file && !slow)) throw std::runtime_error("Cannot finish diagnostics");
    for (const auto &group : groups) {
        std::cout << "heavy\t" << group.heavy.signature << '\t' << group.heavy.hits << '\t' << group.unresolved << '\n';
        for (const auto &entry : group.formulas) {
            std::cout << "formula\t" << entry.second.text << '\t' << entry.second.rows << '\n';
        }
    }
    for (size_t i = 0; i < exact_status.size(); ++i) {
        std::cout << "exact\t" << exact_names[i] << '\t' << exact_status[i] << '\n';
    }
    std::cout << "stream\t" << rows << '\t' << decoded << '\t' << carry << '\t' << collisions << '\t' << full_hits;
    for (const auto count : heavy_status) std::cout << '\t' << count;
    std::cout << '\n';
    return std::cout ? 0 : 1;
}

}  // namespace

int main(int argc, char **argv) {
    if (argc != 3 && argc != 4) {
        std::cerr << "usage: los_exact_formula_scan formulas.tsv diagnostics.tsv [unresolved.tsv]\n";
        return 2;
    }
    try {
        return scan_exact(argv[1], argv[2], argc == 4 ? argv[3] : nullptr);
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
