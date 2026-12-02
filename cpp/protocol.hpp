#pragma once
#include <json/json.h>
#include <cmath>
#include <stdexcept>
#include <string>

namespace raspbot {
constexpr int pwm_max = 255;
constexpr double timeout = .25;
inline bool fresh(double timestamp, double now) {
    return std::isfinite(timestamp) && now >= timestamp && now-timestamp <= timeout;
}
inline std::string encode(const Json::Value& value) {
    Json::StreamWriterBuilder writer;
    writer["indentation"] = "";
    return Json::writeString(writer, value);
}
inline Json::Value decode(const std::string& text) {
    Json::CharReaderBuilder builder;
    builder["collectComments"] = false;
    std::unique_ptr<Json::CharReader> reader(builder.newCharReader());
    Json::Value result;
    std::string error;
    if (!reader->parse(text.data(), text.data()+text.size(), &result, &error) || !result.isObject())
        throw std::runtime_error("Invalid JSON object");
    return result;
}
inline int port_number(const std::string& value) {
    std::size_t consumed;
    int port = std::stoi(value, &consumed);
    if (consumed != value.size() || port < 1 || port > 65535)
        throw std::runtime_error("Port must be 1..65535");
    return port;
}
inline bool pwm_value(const Json::Value& value) {
    return value.isInt() && value.asInt() >= 0 && value.asInt() <= pwm_max;
}
} // namespace raspbot
