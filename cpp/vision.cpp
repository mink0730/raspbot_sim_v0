#include "control_link.hpp"
#include "lane_vision.hpp"
#include <csignal>
#include <filesystem>
#include <iostream>

namespace { volatile std::sig_atomic_t running=1; void stop(int) { running=0; } }
using namespace raspbot;

std::vector<unsigned char> base64_decode(const std::string& text) {
    const std::string alphabet="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::vector<unsigned char> bytes;
    unsigned int accumulator=0;
    int bits=0;
    for (char ch:text) {
        if (ch=='=') break;
        auto value=alphabet.find(ch);
        if (value==std::string::npos) throw std::runtime_error("Invalid base64 image");
        accumulator=(accumulator<<6)|static_cast<unsigned int>(value);
        bits+=6;
        if (bits>=8) { bits-=8; bytes.push_back(static_cast<unsigned char>((accumulator>>bits)&255)); }
    }
    return bytes;
}
int main(int argc,char** argv) {
    try {
        int sim_port=8766,port=8765;
        bool headless=false;
        std::string image_path,output="results/vision_cpp_overlay.png";
        for (int i=1;i<argc;++i) {
            std::string arg=argv[i];
            if (arg=="--help") {
                std::cout<<"vision [--sim-port 8766] [--port 8765] [--headless] [--image file --output file]\n";return 0;
            }
            if (arg=="--headless") { headless=true;continue; }
            if (i+1>=argc) throw std::runtime_error("Missing option value");
            std::string value=argv[++i];
            if (arg=="--sim-port") sim_port=port_number(value);
            else if (arg=="--port") port=port_number(value);
            else if (arg=="--image") image_path=value;
            else if (arg=="--output") output=value;
            else throw std::runtime_error("Unknown option: "+arg);
        }
        LaneVision detector;
        if (!image_path.empty()) {
            auto result=detector.detect(cv::imread(image_path));
            auto parent=std::filesystem::path(output).parent_path();
            if (!parent.empty()) std::filesystem::create_directories(parent);
            if (!cv::imwrite(output,result.overlay)) throw std::runtime_error("Could not save overlay");
            std::cout<<encode(result.observation)<<'\n';return 0;
        }
        std::signal(SIGINT,stop); std::signal(SIGTERM,stop);
        ControlLink link(port);
        UdpSocket camera;
        auto simulator=localhost(sim_port);
        Json::Value hello;hello["type"]="hello";
        Json::UInt64 last_sequence=0;
        double last_report=0;
        std::cout<<"C++ vision waiting for simulator. Controller PWM range 0..255.\n"<<std::flush;
        try {
            while (running) {
                camera.send(hello,simulator);
                auto datagram=camera.receive(100);
                if (!datagram || !same_peer(datagram->peer,simulator)) continue;
                Json::Value packet;
                try { packet=decode(datagram->text); } catch (const std::exception&) { continue; }
                if (packet.get("type","").asString()!="camera" || !packet["sequence"].isUInt64()
                    || !packet["timestamp"].isNumeric() || !packet["image_jpeg"].isString()) continue;
                auto sequence=packet["sequence"].asUInt64();
                if (sequence<=last_sequence || !fresh(packet["timestamp"].asDouble(),monotonic_time())) continue;
                last_sequence=sequence;
                cv::Mat image;
                try { image=cv::imdecode(base64_decode(packet["image_jpeg"].asString()),cv::IMREAD_COLOR); }
                catch (const std::exception&) { continue; }
                if (image.empty()) continue;
                auto result=detector.detect(image);
                auto& observation=result.observation;
                observation["timestamp"]=packet["timestamp"];
                observation["source_sequence"]=packet["sequence"];
                observation["settings"]=packet["settings"];
                // Simulator-only normalized setting -> team PWM units.
                observation["settings"]["base_pwm"]=packet["settings"]["base"].asDouble()*255;
                auto [left,right]=link.update(observation);
                // The frozen simulator wire protocol uses normalized values.
                Json::Value command;
                command["type"]="pwm";command["sequence"]=packet["sequence"];
                command["left"]=left/255.0;command["right"]=right/255.0;
                camera.send(command,simulator);
                double now=monotonic_time();
                if (now-last_report>2) {
                    std::cout<<"Vision valid="<<observation["valid"].asBool()<<" points="<<observation["point_count"].asInt()
                             <<" PWM_L="<<left<<" PWM_R="<<right<<'\n'<<std::flush;
                    last_report=now;
                }
                if (!headless) {
                    cv::imshow("C++ lane vision - green targets",result.overlay);
                    int key=cv::waitKey(1)&255;
                    if (key==27 || key=='q') break;
                }
            }
        } catch (...) {
            Json::Value end;end["type"]="stop";camera.send(end,simulator);
            throw;
        }
        Json::Value end;end["type"]="stop";camera.send(end,simulator);
        if (!headless) cv::destroyAllWindows();
        return 0;
    } catch (const std::exception& e) { std::cerr<<e.what()<<'\n';return 1; }
}
