// SPDX-License-Identifier: MIT
// Snapshot outside the timed segment. Peak RSS includes weights and the test harness.
#pragma once
#include <sys/resource.h>
#include <fstream>
#include <string>

struct Usage {
    long faults, peak;
    long long reads=-1, swap_out=-1, available_kib=-1;
    Usage() {
        rusage r{};
        if(getrusage(RUSAGE_SELF,&r))throw std::runtime_error("getrusage");
        faults=r.ru_majflt;
        peak=r.ru_maxrss;
#ifdef __APPLE__
        peak/=1024;
#elif defined(__linux__)
        reads=value("/proc/self/io","read_bytes:");
        swap_out=value("/proc/vmstat","pswpout");
        available_kib=value("/proc/meminfo","MemAvailable:");
#endif
    }
    static long long value(const char* path,const char* key) {
        std::ifstream in(path);
        std::string name,line;
        long long val;
        while(in>>name>>val) {
            if(name==key)return val;
            std::getline(in,line);
        }
        throw std::runtime_error("missing kernel counter");
    }
    void report(std::ostream& out,const Usage& start) const {
        out<<','<<(faults-start.faults)<<','<<peak<<','<<(reads<0?-1:reads-start.reads)
           <<','<<(swap_out<0?-1:swap_out-start.swap_out)<<','<<available_kib;
    }
};
constexpr const char* usage_fields=",major_faults,peak_rss_kib,read_bytes,host_swapout_pages,available_kib";
