#include <map>
#include <tuple>

namespace {

struct PrefixCandidate {
    uint64_t hash, ordinal;
    std::string literal;

    bool operator<(const PrefixCandidate &other) const {
        return std::tie(hash, ordinal) < std::tie(other.hash, other.ordinal);
    }
};

class PrefixCandidateSink {
    const char *path;
    size_t limit;
    std::map<std::string_view, std::priority_queue<PrefixCandidate>> formulas;

public:
    PrefixCandidateSink(const char *output, size_t cap) : path(output), limit(cap) {
        if (!limit) throw std::invalid_argument("A candidate sample needs a positive per-formula cap");
    }

    void consider(uint64_t ordinal, std::string_view formula, std::string_view literal) {
        const uint64_t hash = weight(ordinal);
        auto &heap = formulas[formula];
        if (heap.size() == limit && std::tie(hash, ordinal) >= std::tie(heap.top().hash, heap.top().ordinal)) return;
        if (literal.empty() || std::any_of(literal.begin(), literal.end(), [](unsigned char c) {
            return c < 0x21 || c > 0x7e;
        })) throw std::runtime_error("Native candidate is not a printable ASCII SMILES field");
        if (heap.size() == limit) heap.pop();
        heap.push(PrefixCandidate{hash, ordinal, std::string(literal)});
    }

    void write() {
        std::vector<std::tuple<uint64_t, std::string_view, std::string>> rows;
        for (auto &[formula, heap] : formulas) {
            while (!heap.empty()) {
                const auto &entry = heap.top();
                rows.emplace_back(entry.ordinal, formula, entry.literal);
                heap.pop();
            }
        }
        std::sort(rows.begin(), rows.end());
        std::ofstream out(path);
        if (!out) throw std::runtime_error("Cannot open the native candidate sample");
        uint64_t previous = 0;
        for (const auto &[ordinal, formula, literal] : rows) {
            if (ordinal <= previous) throw std::runtime_error("Repeated native candidate source ordinal");
            out << ordinal << '\t' << formula << '\t' << literal << '\n';
            previous = ordinal;
        }
        out.close();
        if (!out) throw std::runtime_error("Cannot finish the native candidate sample");
    }
};

}  // namespace
