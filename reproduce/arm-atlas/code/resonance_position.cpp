// Feed known, independently reconstructed position templates to the same
// 1-bit selector used for previous-value prediction. No future samples are read.
#include "resonance_codec.hpp"
#include <iostream>
#include <numeric>
#include <vector>

using namespace returns;
using Trace=std::vector<Value>;

void get(Trace& x, int bits) {
    if (!std::cin.read(reinterpret_cast<char*>(x.data()), x.size()*sizeof(Value)))
        throw std::runtime_error("short template input");
    const int limit=1<<(bits-1);
    for (auto v:x) if (v < -limit || v>=limit) throw std::runtime_error("invalid lane");
}

void evaluate(const Trace& data, const Trace* table, Method method, int bits) {
    const Policy policy(method,bits);
    Counts counts{};
    Bytes buffer;
    int64_t total=0;
    Trace output(segment), pair(frame*2);
    for (size_t block=0;block<data.size();block+=segment) {
        for (int t=0;t<steps;t++) {
            const Value* x=data.data()+block+t*frame;
            Value* y=output.data()+t*frame;
            int history=t;
            if (table) {
                // In template mode the one-frame history slot at both ends
                // contains the known estimate for t. It is never a measured output.
                history=1;
                std::copy_n(table->data()+t*frame,frame,pair.data());
                std::copy_n(x,frame,pair.data()+frame);
                x=pair.data()+frame;
                y=output.data()+frame;
                std::copy_n(table->data()+t*frame,frame,output.data());
            }
            int offset=0;
            for (int n:matrices) {
                int size=encode(policy,x+offset,history,n,buffer,counts);
                decode(policy,buffer.data(),size,history,n,y+offset);
                total+=size;
                offset+=n;
            }
            if (!std::equal(y,y+frame,data.data()+block+t*frame))
                throw std::runtime_error("lossy reconstruction");
        }
    }
    std::cout << total << ' ' << counts[1] << '\n';
}

int main(int argc,char** argv) {
    static_assert(__BYTE_ORDER__==__ORDER_LITTLE_ENDIAN__);
    if (argc!=2) return 1;
    const int bits=std::stoi(argv[1]);
    if (bits!=30 && bits!=23) return 1;
    Trace data(segment*128), table(segment);
    get(data,bits);
    for (auto method:{fixed,pack,previous,echo}) evaluate(data,nullptr,method,bits);
    while (std::cin.peek()!=std::char_traits<char>::eof()) {
        get(table,bits);
        evaluate(data,&table,previous,bits);
    }
}
