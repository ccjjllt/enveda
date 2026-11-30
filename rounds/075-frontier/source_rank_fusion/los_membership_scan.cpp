#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

// Match a small set of complete lines in a byte-sorted stream. Only blocks
// that bracket a target need a substring search. The caller verifies the
// published whole-stream hash before it accepts any matches.
int main(int argc, char **argv) {
    if (argc != 2) {
        std::cerr << "usage: los_membership_scan targets.txt\n";
        return 2;
    }
    std::ios::sync_with_stdio(false);
    std::ifstream file(argv[1]);
    std::vector<std::string> targets;
    for (std::string line; std::getline(file, line);) {
        if (line.empty()) {
            std::cerr << "empty target\n";
            return 2;
        }
        targets.push_back(std::move(line));
    }
    if (!file.eof() || targets.empty() || !std::is_sorted(targets.begin(), targets.end()) ||
        std::adjacent_find(targets.begin(), targets.end()) != targets.end()) {
        std::cerr << "targets must be nonempty, sorted and distinct\n";
        return 2;
    }

    constexpr size_t block_size = 8 * 1024 * 1024;
    std::string data(block_size, '\0');
    std::string tail;
    std::string previous_last;
    size_t target = 0;
    uint64_t bytes = 0;
    uint64_t lines = 0;
    for (;;) {
        data.resize(tail.size() + block_size);
        std::copy(tail.begin(), tail.end(), data.begin());
        std::cin.read(data.data() + tail.size(), block_size);
        size_t received = static_cast<size_t>(std::cin.gcount());
        if (!received) {
            break;
        }
        bytes += received;
        data.resize(tail.size() + received);
        auto last_newline = data.rfind('\n');
        if (last_newline == std::string::npos) {
            tail = data;
            continue;
        }
        const std::string_view block(data.data(), last_newline + 1);
        const auto first_newline = block.find('\n');
        const auto prior_newline = block.size() > 1 ? block.rfind('\n', block.size() - 2) : std::string_view::npos;
        const auto last_start = prior_newline == std::string_view::npos ? 0 : prior_newline + 1;
        const auto first_line = block.substr(0, first_newline);
        const auto last_line = block.substr(last_start, last_newline - last_start);
        if (first_line.empty() || last_line < first_line || (!previous_last.empty() && first_line <= previous_last)) {
            std::cerr << "invalid byte-sorted archive block boundary\n";
            return 1;
        }
        previous_last = last_line;
        lines += static_cast<uint64_t>(std::count(block.begin(), block.end(), '\n'));

        while (target < targets.size() && targets[target] <= last_line) {
            const auto &candidate = targets[target];
            if (candidate >= first_line &&
                (candidate == first_line || block.find("\n" + candidate + "\n") != std::string_view::npos)) {
                std::cout << "hit\t" << target << '\n';
            }
            ++target;
        }
        tail = data.substr(last_newline + 1);
    }
    if (!std::cin.eof() || !tail.empty()) {
        std::cerr << "incomplete decompressed stream\n";
        return 1;
    }
    std::cout << "stream\t" << lines << '\t' << bytes << '\n';
}
