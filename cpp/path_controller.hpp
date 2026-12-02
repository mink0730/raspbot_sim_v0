#pragma once
#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

namespace raspbot {
struct Point { double x, y; };
struct ControllerSettings {
    double base_pwm = 70.0;
    double lookahead = .30;
    double gain = 5.0;
    bool heading = false;
};
inline std::pair<int,int> mix_pwm(double forward,double turn) {
    turn = std::clamp(turn,-forward,forward);
    double left = forward-turn, right = forward+turn;
    double scale = std::max({255.0,left,right})/255.0;
    return {static_cast<int>(std::lround(left/scale)),static_cast<int>(std::lround(right/scale))};
}
// Geometry and empirical gains match the Python baseline. PWM is in 0..255 units.
inline std::pair<int,int> track_path(const std::vector<Point>& points,const ControllerSettings& settings) {
    if (points.empty()) return {0,0};
    for (auto point:points)
        if (!std::isfinite(point.x) || !std::isfinite(point.y)) return {0,0};
    if (!std::isfinite(settings.base_pwm) || settings.base_pwm < 0 || settings.base_pwm > 255
        || !std::isfinite(settings.lookahead) || settings.lookahead <= 0) return {0,0};
    if (settings.heading) {
        if (points.size()<2) return {0,0};
        auto near=points.front(), far=points[std::min<std::size_t>(5,points.size()-1)];
        double heading=std::atan2(far.y-near.y,far.x-near.x);
        double error=near.y-near.x*std::tan(std::clamp(heading,-1.0,1.0));
        return mix_pwm(settings.base_pwm,255*(1.3*error+.30*heading));
    }
    auto target=points.back();
    for (auto point:points) {
        if (std::hypot(point.x,point.y)>=settings.lookahead) { target=point; break; }
    }
    double distance2=target.x*target.x+target.y*target.y;
    if (distance2<1e-6) return {0,0};
    double curvature=2*target.y/distance2;
    return mix_pwm(settings.base_pwm,settings.base_pwm*settings.gain*.15*.5*curvature);
}
} // namespace raspbot
