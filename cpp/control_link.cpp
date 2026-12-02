#include "control_link.hpp"
#include <sys/socket.h>
#include <poll.h>
#include <unistd.h>
#include <time.h>
#include <cerrno>
#include <cstring>

namespace raspbot {
double monotonic_time() {
    timespec time{};
    clock_gettime(CLOCK_MONOTONIC, &time);
    return time.tv_sec+time.tv_nsec*1e-9;
}
sockaddr_in localhost(int port) {
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    address.sin_port = htons(port);
    return address;
}
bool same_peer(const sockaddr_in& a, const sockaddr_in& b) {
    return a.sin_addr.s_addr == b.sin_addr.s_addr && a.sin_port == b.sin_port;
}
UdpSocket::UdpSocket(int bind_port) {
    fd_ = socket(AF_INET, SOCK_DGRAM, 0);
    if (fd_ < 0) throw std::runtime_error(std::strerror(errno));
    auto address = localhost(bind_port);
    if (bind(fd_, reinterpret_cast<sockaddr*>(&address), sizeof(address)) < 0) {
        std::string error = std::strerror(errno);
        close(fd_);
        throw std::runtime_error("UDP bind: "+error);
    }
}
UdpSocket::~UdpSocket() { close(fd_); }
void UdpSocket::send(const Json::Value& message, const sockaddr_in& peer) const {
    auto text = encode(message);
    if (text.size() > 65000) throw std::runtime_error("UDP message too large");
    if (sendto(fd_,text.data(),text.size(),0,reinterpret_cast<const sockaddr*>(&peer),sizeof(peer)) < 0)
        throw std::runtime_error(std::strerror(errno));
}
std::optional<Datagram> UdpSocket::receive(int wait_ms) const {
    pollfd descriptor{fd_,POLLIN,0};
    int status = poll(&descriptor,1,wait_ms);
    if (status < 0 && errno != EINTR) throw std::runtime_error(std::strerror(errno));
    if (status <= 0 || !(descriptor.revents & POLLIN)) return {};
    char buffer[65536];
    sockaddr_in peer{};
    socklen_t length = sizeof(peer);
    auto count = recvfrom(fd_,buffer,sizeof(buffer),MSG_DONTWAIT,reinterpret_cast<sockaddr*>(&peer),&length);
    if (count < 0) return {};
    return Datagram{std::string(buffer,static_cast<std::size_t>(count)),peer};
}
std::pair<int,int> ControlLink::update(Json::Value observation) {
    const double now = monotonic_time();
    for (int i=0;i<100;++i) {
        auto datagram = socket_.receive();
        if (!datagram) break;
        try {
            auto message = decode(datagram->text);
            auto type = message.get("type", "").asString();
            if (type == "hello") {
                if (!peer_ || now-last_command_ > timeout) peer_ = datagram->peer;
            } else if (peer_ && same_peer(*peer_,datagram->peer)) {
                if (type == "stop") {
                    command_ = {0,0}; last_command_ = -1e30; peer_.reset();
                } else if (type == "pwm" && message["pwm_max"].isInt()
                           && message["pwm_max"].asInt() == pwm_max
                           && message["sequence"].isUInt64()
                           && pwm_value(message["left"]) && pwm_value(message["right"])) {
                    auto sequence = message["sequence"].asUInt64();
                    auto sent = pending_.find(sequence);
                    if (sequence > accepted_ && sent != pending_.end() && fresh(sent->second,now)) {
                        command_ = {message["left"].asInt(),message["right"].asInt()};
                        last_command_ = now; accepted_ = sequence;
                    }
                }
            }
        } catch (const std::exception&) { /* Malformed datagrams cannot refresh a command. */ }
    }
    for (auto it=pending_.begin();it!=pending_.end();) {
        if (!fresh(it->second,now)) it=pending_.erase(it); else ++it;
    }
    if (peer_) {
        ++sequence_;
        pending_[sequence_] = observation["timestamp"].asDouble();
        observation["type"] = "observation";
        observation["sequence"] = sequence_;
        observation["pwm_max"] = pwm_max;
        socket_.send(observation,*peer_);
    }
    if (!observation["valid"].asBool() || !fresh(last_command_,now)) return {0,0};
    return command_;
}
} // namespace raspbot
