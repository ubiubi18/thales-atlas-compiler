// Pin-only CXXRTL test adapter. The subprocess header is local to this test.
// The design sees only a clock and 8N1 serial data. Its only output is TX.
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <vector>
#include ATLAS_NETLIST

#if __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "The local test pipe uses little-endian lengths."
#endif

class Pins {
    cxxrtl_design::p_atlas dut;
    int wait = 0, bit = -1;
    uint8_t value = 0;

public:
    uint64_t cycles = 0;
    std::vector<uint8_t> answer;

    void clock(bool rx) {
        dut.p_rx.set<bool>(rx);
        dut.p_clk.set<bool>(false);
        dut.step();
        dut.p_clk.set<bool>(true);
        dut.step();
        ++cycles;
        bool tx = dut.p_tx.get<bool>();
        if (bit < 0) {
            if (!tx) {
                bit = 0;
                wait = 37;  // sample near 1.5 bit periods
                value = 0;
            }
        } else if (--wait == 0) {
            if (bit == 8) {
                if (!tx) throw std::runtime_error("invalid stop bit from board");
                answer.push_back(value);
                bit = -1;
            } else {
                value |= int(tx) << bit++;
                wait = 25;
            }
        }
    }

    void exchange(const std::vector<uint8_t>& frame, unsigned test) {
        answer.clear();
        cycles = 0;
        unsigned index = 0;
        for (size_t j=0; j<frame.size(); ++j) {
            for (int k=0; k<10; ++k) {
                bool rx = k == 9 || (k > 0 && ((frame[j] >> (k-1)) & 1));
                if (test==3 && j+1==frame.size() && k==9) rx = false;
                // Exercise +/-1% request timing while listening at the nominal rate.
                int duration = 25;
                if ((index++ % 4) == 0) duration += (test==1) - (test==2);
                for (int t=0; t<duration; ++t) clock(rx);
            }
        }
        if (test == 3 || test == 4) {
            const unsigned idle = test==4 ? (1u<<23)+80 : 100;
            for (unsigned i=0; i<idle; ++i) clock(true);
            if (!answer.empty()) throw std::runtime_error("answered a partial frame");
            return;
        }
        for (int i=0; i<330000; ++i) {
            clock(true);
            if (answer.size()>=6 && answer.size()==size_t(8+answer[4]+256*answer[5])) {
                for (int j=0; j<13; ++j) clock(true);
                return;
            }
        }
        throw std::runtime_error("timeout waiting for reply on TX");
    }
};

int main() try {
    Pins pins;
    for (int i=0; i<100; ++i) pins.clock(true);
    uint32_t n;
    while (std::fread(&n,4,1,stdin)==1) {
        const int test=std::fgetc(stdin);
        if (!n || n>65543 || test<0 || test>4) throw std::runtime_error("bad local header");
        std::vector<uint8_t> data(n);
        if (std::fread(data.data(),1,n,stdin)!=n) throw std::runtime_error("short request");
        pins.exchange(data,test);
        n=uint32_t(pins.answer.size());
        std::fwrite(&n,4,1,stdout);
        std::fwrite(&pins.cycles,8,1,stdout);
        if (n) std::fwrite(pins.answer.data(),1,n,stdout);
        if (std::fflush(stdout)!=0) throw std::runtime_error("closed test pipe");
    }
} catch (const std::exception& e) {
    std::fprintf(stderr,"%s\n",e.what());
    return 1;
}
