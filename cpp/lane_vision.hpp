#pragma once
#include "protocol.hpp"
#include <opencv2/opencv.hpp>
#include <vector>

namespace raspbot {
struct VisionResult { Json::Value observation; cv::Mat overlay; };
class LaneVision {
public:
    VisionResult detect(const cv::Mat& bgr);
private:
    cv::Point2d project(double x,double y,cv::Size size) const;
    std::vector<double> runs(const cv::Mat& mask,int row) const;
    cv::Mat map_u_,map_v_;
    cv::Size image_size_;
};
} // namespace raspbot
