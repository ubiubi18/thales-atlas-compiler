// Compare complete encoded return packets. Run the decoder on its own history.
#include "resonance_codec.hpp"
#include <fstream>
#include <iostream>
#include <numeric>
#include <vector>

using namespace returns;
using Trace = std::vector<Value>;
struct Score {
    Counts choices{};
    int64_t payload=0, fallback=0;
};

Trace load(const std::string& prefix, const std::string& split, int windows, int bits) {
    std::ifstream in(prefix+split+".i32",std::ios::binary);
    Trace data(size_t(windows)*segment);
    if (!in.read(reinterpret_cast<char*>(data.data()),data.size()*sizeof(Value)) ||
        in.peek()!=std::char_traits<char>::eof()) throw std::runtime_error("invalid trace length");
    const int limit=1<<(bits-1);
    for (auto v:data) if (v < -limit || v>=limit) throw std::runtime_error("lane outside range");
    return data;
}

Score roundtrip(const Trace& trace, const Policy& p) {
    Bytes packed;
    Trace result(segment);
    Score score;
    for (size_t block=0;block<trace.size();block+=segment) {
        int offset=0;
        for (int t=0;t<steps;t++) {
            for (int n:matrices) {
                const int size=encode(p,trace.data()+block+offset,t,n,packed,score.choices);
                decode(p,packed.data(),size,t,n,result.data()+offset);
                score.payload+=size;
                score.fallback+=size==n*p.bits/8;
                offset+=n;
            }
        }
        if (!std::equal(result.begin(),result.end(),trace.begin()+block))
            throw std::runtime_error("integer round trip mismatch");
    }
    const int64_t groups=std::accumulate(score.choices.begin(),score.choices.end(),int64_t(0));
    if (groups*16!=int64_t(trace.size())) throw std::runtime_error("incorrect group count");
    return score;
}

int64_t evaluate(const std::string& prefix, const std::string& split,
                 const Trace& data, const Policy& p) {
    const Score result=roundtrip(data,p);
    const int64_t positions=data.size()/frame;
    // Requests, reply framing and cycle counters use the prior receiver format.
    const int64_t wire=result.payload+positions*(704+80);
    const int setup=(p.bits==30 ? 41024 : 65600) + (p.damping!=0);
    std::cout << prefix << ',' << split << ',' << names[p.method] << ',' << p.damping << ','
              << positions << ',' << data.size() << ',' << result.payload << ',' << wire << ','
              << setup << ',' << result.fallback;
    for (auto x:result.choices) std::cout << ',' << x;
    std::cout << '\n';
    return wire+setup;
}

void study(const std::string& mode,int seed,bool followup) {
    const int bits=mode=="dense8" ? 23 : 30;
    const std::string prefix="private/resonance/"+mode+'-'+std::to_string(seed)+'-';
    const std::string label=mode+','+std::to_string(seed);
    auto valid=load(prefix,"validation",64,bits);
    std::vector<Policy> policies;
    for (auto method:{fixed,pack,previous,linear,echo,thales,even,low}) {
        if (method==low && !followup) continue;
        int64_t best=INT64_MAX;
        int selected=0;
        for (int damping:{128,192,256}) {
            if (method<thales) damping=0;
            auto size=evaluate(label,"validation",valid,Policy(method,bits,damping));
            if (size<best) {
                best=size;
                selected=damping;
            }
            if (!damping) break;
        }
        policies.emplace_back(method,bits,selected);
    }
    for (auto split:{followup ? "replication" : "test",followup ? "permuted" : "shuffled"}) {
        auto heldout=load(prefix,split,128,bits);
        for (const Policy& policy:policies) evaluate(label,split,heldout,policy);
    }
    std::cout.flush();
}

int main(int argc, char **argv) {
    if (argc>2 || (argc==2 && std::string(argv[1])!="--followup"))
        throw std::invalid_argument("expected optional --followup");
    const bool followup=argc==2;
    static_assert(__BYTE_ORDER__==__ORDER_LITTLE_ENDIAN__);
    std::cout << "mode,seed,split,method,damping_q8,positions,checked_integers,payload_bytes,"
                 "wire_bytes,setup_bytes,full_frames,tag0,tag1,tag2,tag3,tag4,tag5,tag6,tag7\n";
    // A positive control with an in-band undamped oscillation and staggered phases.
    Trace pattern(segment);
    for (int t=0;t<steps;t++) for (int j=0;j<frame;j++)
        pattern[t*frame+j]=Value(std::llround(1048576*std::cos(t*std::acos(5./13.)+j*.3)));
    for (auto method:{fixed,pack,previous,linear,echo,thales,even,low})
        if (method!=low || followup) evaluate("tone,0","control",pattern,Policy(method,30,method>=thales ? 256 : 0));
    for (auto mode:{"thales17","even17","dense8"})
        for (int seed:{101,211,307,419,523}) study(mode,seed,followup);
}
