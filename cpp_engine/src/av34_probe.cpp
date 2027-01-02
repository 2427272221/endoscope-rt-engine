#include "multi_lesion_tracker.hpp"
#include <iomanip>
#include <iostream>
#include <vector>

// 按帧回放检测框，同一输入依次送给两种模式，不修改引擎的生产入口。
int main() {
    rt::SafetyFirstMultiTracker arms[2];
    int frame = 0;
    int count = 0;
    rt::Detection fov;
    std::cout << std::setprecision(9);
    while (std::cin >> count) {
        if (count < 0 || count > 64 || !(std::cin >> fov.x1 >> fov.y1 >> fov.x2 >> fov.y2)) return 2;
        std::vector<rt::Detection> boxes(count);
        for (auto& b : boxes)
            if (!(std::cin >> b.x1 >> b.y1 >> b.x2 >> b.y2 >> b.score)) return 2;
        for (int enabled = 0; enabled < 2; ++enabled) {
            const auto s = arms[enabled].update(boxes, fov, frame, enabled != 0);
            std::cout << frame << ' ' << enabled << ' ' << s.active_lesion_count << ' '
                      << s.small_lesion_rescued_count << ' ' << s.matches << ' ' << s.mean_iou;
            for (int i = 0; i < s.active_lesion_count; ++i) {
                const auto& t = s.lesions[i];
                std::cout << ' ' << t.id << ' ' << t.box.x1 << ' ' << t.box.y1 << ' '
                          << t.box.x2 << ' ' << t.box.y2 << ' ' << t.rescued;
            }
            std::cout << '\n';
        }
        ++frame;
    }
    return std::cin.eof() && frame ? 0 : 2;
}
