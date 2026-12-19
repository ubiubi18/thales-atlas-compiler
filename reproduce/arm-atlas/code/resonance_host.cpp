// Warm CPU encode and decode costs, excluding I/O, allocation and the neural model.
#include "resonance_codec.hpp"
#include <chrono>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <vector>

using namespace returns;
using Clock = std::chrono::steady_clock;
constexpr int repeats=8;
struct Packet {
    Bytes data{};
    int size=0;
};
using Stream=std::vector<Packet>;

static void read_exact(void* dst,size_t length) {
    if (!std::cin.read(static_cast<char*>(dst),length)) throw std::runtime_error("short fixture");
}

static std::vector<uint16_t> gains(frame);
static std::vector<int64_t> expected(segment), restored(segment);
static std::vector<Value> source(segment), recovered(segment);

__attribute__((noinline)) static void send(const Policy& p,Stream& packets) {
    int pos=0, index=0;
    Counts counts{};
    for (int t=0;t<steps;t++) for (int n:matrices) {
        Packet& packet=packets[index++];
        packet.size=encode(p,source.data()+pos,t%32,n,packet.data,counts);
        pos+=n;
    }
}

__attribute__((noinline)) static void receive(const Policy& p,const Stream& packets) {
    int pos=0,index=0;
    for (int t=0;t<steps;t++) {
        const int base=pos;
        for (int n:matrices) {
            const Packet& packet=packets[index++];
            decode(p,packet.data.data(),packet.size,t%32,n,recovered.data()+pos);
            pos+=n;
        }
        for (int j=0;j<frame;j++) restored[base+j]=int64_t(recovered[base+j])*gains[j];
    }
}

int main() {
    static_assert(__BYTE_ORDER__==__ORDER_LITTLE_ENDIAN__);
    read_exact(gains.data(),gains.size()*sizeof(uint16_t));
    read_exact(expected.data(),expected.size()*sizeof(int64_t));
    std::vector<uint8_t> fixed_reference(segment*30/8);
    read_exact(fixed_reference.data(),fixed_reference.size());
    for (int i=0;i<segment;i++) {
        const auto scale=gains[i%frame];
        if (!scale || expected[i]%scale) throw std::runtime_error("gain mismatch");
        source[i]=Value(expected[i]/scale);
    }
    const Method methods[]={fixed,pack,previous,linear,echo,thales,even,low};
    Stream packets(steps*8);
    for (int r=0;r<8;r++) for (int position=0;position<8;position++) {
        const auto method=methods[(position+r)%8];
        // Same damping on all oscillator codecs for this timing comparison.
        const Policy policy(method,30,method>=thales ? 128 : 0);
        send(policy,packets);
        receive(policy,packets);
        if (recovered!=source || restored!=expected) throw std::runtime_error("warmup mismatch");
        int payload=0;
        for (const auto& packet:packets) {
            if (method==fixed && std::memcmp(packet.data.data(),fixed_reference.data()+payload,packet.size))
                throw std::runtime_error("wire layout mismatch");
            payload+=packet.size;
        }
        auto start=Clock::now();
        for (int j=0;j<repeats;j++) send(policy,packets);
        auto middle=Clock::now();
        for (int j=0;j<repeats;j++) receive(policy,packets);
        auto stop=Clock::now();
        if (recovered!=source || restored!=expected) throw std::runtime_error("timed mismatch");
        auto cost=[](Clock::duration elapsed) {
            return std::chrono::duration<double,std::nano>(elapsed).count()/(steps*repeats);
        };
        std::cout << std::setprecision(12) << r << ',' << position << ',' << names[method]
                  << ',' << policy.damping << ',' << payload << ',' << segment << ',' << steps*repeats
                  << ',' << cost(middle-start) << ',' << cost(stop-middle) << '\n';
    }
}
