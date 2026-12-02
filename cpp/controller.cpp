#include "control_link.hpp"
#include "path_controller.hpp"
#include <csignal>
#include <iostream>
#include <limits>

namespace { volatile std::sig_atomic_t running=1; void stop(int) { running=0; } }
using namespace raspbot;

Json::Value control(const Json::Value& packet,int base_override) {
    auto command=Json::Value(Json::objectValue);
    command["type"]="pwm";
    command["sequence"]=packet["sequence"];
    command["pwm_max"]=255;
    command["left"]=0; command["right"]=0;
    if (!packet["timestamp"].isNumeric() || !fresh(packet["timestamp"].asDouble(),monotonic_time())
        || packet.get("frame","").asString()!="vehicle_ground_m"
        || !packet.get("valid",false).asBool() || !packet["points"].isArray()) return command;
    std::vector<Point> points;
    for (const auto& p:packet["points"]) {
        if (!p.isArray() || p.size()!=2 || !p[0].isNumeric() || !p[1].isNumeric()) return command;
        points.push_back({p[0].asDouble(),p[1].asDouble()});
    }
    ControllerSettings settings;
    settings.base_pwm=base_override;
    settings.lookahead=packet["settings"]["lookahead"].asDouble();
    settings.heading=packet["settings"].get("controller","pp").asString()=="heading";
    auto [left,right]=track_path(points,settings);
    command["left"]=left; command["right"]=right;
    return command;
}
int main(int argc,char** argv) {
    try {
        int port=8765,base=70;
        bool once=false;
        for (int i=1;i<argc;++i) {
            std::string arg=argv[i];
            if (arg=="--help") { std::cout<<"controller [--port 8765] [--base-pwm 0..255 (default 70)] [--once < observation.json]\n"; return 0; }
            if (arg=="--once") { once=true; continue; }
            if (i+1>=argc) throw std::runtime_error("Missing option value");
            std::string value=argv[++i];
            if (arg=="--port") port=port_number(value);
            else if (arg=="--base-pwm") {
                std::size_t used; base=std::stoi(value,&used);
                if (used!=value.size() || base<0 || base>255) throw std::runtime_error("PWM must be 0..255");
            } else throw std::runtime_error("Unknown option: "+arg);
        }
        if (once) {
            std::string input((std::istreambuf_iterator<char>(std::cin)),{});
            std::cout<<encode(control(decode(input),base))<<'\n'; return 0;
        }
        std::signal(SIGINT,stop); std::signal(SIGTERM,stop);
        UdpSocket socket;
        auto peer=localhost(port);
        Json::Value hello; hello["type"]="hello";
        std::cout<<"C++ controller waiting for vision. PWM 0..255. Ctrl+C to stop.\n"<<std::flush;
        while (running) {
            socket.send(hello,peer);
            auto datagram=socket.receive(100);
            if (!datagram || !same_peer(datagram->peer,peer)) continue;
            try {
                auto packet=decode(datagram->text);
                if (packet.get("type","").asString()=="observation" && packet["sequence"].isUInt64())
                    socket.send(control(packet,base),peer);
            } catch (const std::exception&) { /* Invalid observations expire at the bridge. */ }
        }
        Json::Value end; end["type"]="stop"; socket.send(end,peer);
        return 0;
    } catch (const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
}
