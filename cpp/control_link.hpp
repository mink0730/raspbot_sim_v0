#pragma once
#include "protocol.hpp"
#include <netinet/in.h>
#include <map>
#include <optional>
#include <utility>

namespace raspbot {
double monotonic_time();
sockaddr_in localhost(int port);
bool same_peer(const sockaddr_in& a, const sockaddr_in& b);
struct Datagram { std::string text; sockaddr_in peer; };
class UdpSocket {
public:
    explicit UdpSocket(int bind_port=0);
    ~UdpSocket();
    UdpSocket(const UdpSocket&) = delete;
    UdpSocket& operator=(const UdpSocket&) = delete;
    void send(const Json::Value& message, const sockaddr_in& peer) const;
    std::optional<Datagram> receive(int wait_ms=0) const;
private:
    int fd_;
};

// Team-side endpoint. All PWM values here are integers in 0..255.
class ControlLink {
public:
    explicit ControlLink(int port): socket_(port) {}
    std::pair<int,int> update(Json::Value observation);
private:
    UdpSocket socket_;
    std::optional<sockaddr_in> peer_;
    Json::UInt64 sequence_ = 0, accepted_ = 0;
    std::map<Json::UInt64,double> pending_;
    std::pair<int,int> command_ = {0,0};
    double last_command_ = -1e30;
};
} // namespace raspbot
