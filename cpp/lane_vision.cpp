#include "lane_vision.hpp"
#include <algorithm>
#include <optional>

namespace raspbot {
namespace {
constexpr double pi=3.14159265358979323846;
constexpr double camera_height=.128286364, camera_forward=.105;
constexpr double camera_pitch=10*pi/180, camera_fov=65*pi/180;
constexpr int rows=45, columns=281;
double nearest(const std::vector<double>& values,double anchor) {
    return *std::min_element(values.begin(),values.end(),[anchor](double a,double b){return std::abs(a-anchor)<std::abs(b-anchor);});
}
void append(Json::Value& line,double x,double y) {
    Json::Value point(Json::arrayValue); point.append(x); point.append(y); line.append(point);
}
}
cv::Point2d LaneVision::project(double x,double y,cv::Size size) const {
    double focal=size.height/(2*std::tan(camera_fov/2));
    double forward=x-camera_forward;
    double depth=std::cos(camera_pitch)*forward+std::sin(camera_pitch)*camera_height;
    return {size.width/2.0-focal*y/depth,
            size.height/2.0-focal*(std::sin(camera_pitch)*forward-std::cos(camera_pitch)*camera_height)/depth};
}
std::vector<double> LaneVision::runs(const cv::Mat& mask,int row) const {
    std::vector<double> result;
    int column=0;
    while (column<mask.cols) {
        if (!mask.at<unsigned char>(row,column)) { ++column; continue; }
        int first=column;
        while (column<mask.cols && mask.at<unsigned char>(row,column)) ++column;
        int count=column-first;
        if (count<=8) result.push_back(.70-.005*(first+column-1)/2.0);
    }
    return result;
}
VisionResult LaneVision::detect(const cv::Mat& bgr) {
    if (bgr.empty() || bgr.type()!=CV_8UC3) throw std::runtime_error("Expected a BGR uint8 image");
    if (image_size_!=bgr.size()) {
        image_size_=bgr.size(); map_u_.create(rows,columns,CV_32F); map_v_.create(rows,columns,CV_32F);
        for (int row=0;row<rows;++row) for (int column=0;column<columns;++column) {
            auto pixel=project(.24+.015*row,.70-.005*column,image_size_);
            map_u_.at<float>(row,column)=static_cast<float>(pixel.x);
            map_v_.at<float>(row,column)=static_cast<float>(pixel.y);
        }
    }
    cv::Mat bird,hsv,yellow,white;
    cv::remap(bgr,bird,map_u_,map_v_,cv::INTER_LINEAR);
    cv::cvtColor(bird,hsv,cv::COLOR_BGR2HSV);
    cv::inRange(hsv,cv::Scalar(18,90,70),cv::Scalar(42,255,255),yellow);
    cv::inRange(hsv,cv::Scalar(0,0,110),cv::Scalar(179,75,255),white);
    Json::Value left(Json::arrayValue),right(Json::arrayValue),points(Json::arrayValue);
    std::optional<double> previous_yellow,previous_white;
    for (int row=0;row<rows;++row) {
        double x=.24+.015*row;
        auto ys=runs(yellow,row);
        if (ys.empty()) continue;
        double yl=nearest(ys,previous_yellow.value_or(.135));
        if (previous_yellow && std::abs(yl-*previous_yellow)>.08) break;
        auto candidates=runs(white,row);
        candidates.erase(std::remove_if(candidates.begin(),candidates.end(),[yl](double y){return !(yl-y>.14 && yl-y<.48);}),candidates.end());
        if (candidates.empty()) continue;
        double yr=nearest(candidates,previous_white.value_or(yl-.27));
        if (previous_white && std::abs(yr-*previous_white)>.08) break;
        append(left,x,yl); append(right,x,yr); append(points,x,(yl+yr)/2);
        previous_yellow=yl; previous_white=yr;
    }
    bool valid=points.size()>=4 && points[0][0].asDouble()<=.40;
    Json::Value observation;
    observation["points"]=valid ? points : Json::Value(Json::arrayValue);
    observation["left"]=left; observation["right"]=right;
    observation["valid"]=valid;
    observation["confidence"]=valid ? std::min(1.0,points.size()/15.0) : 0.0;
    observation["point_count"]=valid ? points.size() : 0;
    observation["frame"]="vehicle_ground_m";
    cv::Mat overlay=bgr.clone();
    auto draw=[&](const Json::Value& line,cv::Scalar color) {
        for (const auto& point:line) {
            auto pixel=project(point[0].asDouble(),point[1].asDouble(),bgr.size());
            cv::circle(overlay,{cvRound(pixel.x),cvRound(pixel.y)},3,color,-1);
        }
    };
    draw(left,{0,255,255}); draw(right,{255,180,0}); draw(points,{0,255,0});
    cv::putText(overlay,std::string("vision ")+(valid ? "VALID" : "STOP / NO PAIR")+" points="+std::to_string(observation["point_count"].asInt()),
                {12,28},cv::FONT_HERSHEY_SIMPLEX,.6,valid ? cv::Scalar(0,255,0) : cv::Scalar(0,0,255),2);
    return {observation,overlay};
}
} // namespace raspbot
