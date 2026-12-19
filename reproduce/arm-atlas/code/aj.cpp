#include "common.hpp"
#ifdef __linux__
#include <linux/perf_event.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif
// Work is measured from a simultaneous release until the last worker completes.
template<class F> double timed(int nt,F f){
    vector<thread> threads; atomic<int> ready{0},done{0};atomic<bool> go{false};
    vector<Clock::time_point> finish(nt);
    for(int t=0;t<nt;t++)threads.emplace_back([&,t]{
        ++ready;
        while(!go.load(memory_order_acquire))this_thread::yield();
        f(t);finish[t]=Clock::now();++done;
    });
    while(ready!=nt)this_thread::yield();
    auto begin=Clock::now();go.store(true,memory_order_release);
    for(auto& t:threads)t.join();
    check(done==nt,"workers");
    return chrono::duration<double,milli>(*max_element(finish.begin(),finish.end())-begin).count();
}
__attribute__((noinline)) uint64_t read_lines(const uint8_t* p,size_t bytes,int repeats){
    uint8x16_t a[8]={};
    for(int k=0;k<repeats;k++){
        barrier_memory();
        for(size_t i=0;i<bytes;i+=128){
            for(int j=0;j<8;j++)a[j]=veorq_u8(a[j],vld1q_u8(p+i+16*j));
        }
    }
    for(int j=1;j<8;j++)a[0]=veorq_u8(a[0],a[j]);
    return vaddlvq_u8(a[0]);
}
// Independent accumulators. Explicit SIMD instructions prevent dead-code folding.
__attribute__((noinline)) void arithmetic(int iters,bool fp){
    float32x4_t x=vdupq_n_f32(1.00000012f),y=vdupq_n_f32(0.001f);
    int8x16_t i=vdupq_n_s8(1),j=vdupq_n_s8(2);
    float32x4_t a[8]={}; int32x4_t b[8]={};
    for(int r=0;r<iters;r++){
        if(fp){
            for(int k=0;k<8;k++)asm volatile("fmla %0.4s, %1.4s, %2.4s":"+w"(a[k]):"w"(x),"w"(y));
        }else{
            for(int k=0;k<8;k++){
#ifdef __ARM_FEATURE_DOTPROD
                asm volatile("sdot %0.4s, %1.16b, %2.16b":"+w"(b[k]):"w"(i),"w"(j));
#else
                // Unsaturated hardware accumulation modulo 2^16, throughput probe only.
                asm volatile("smlal %0.8h, %1.8b, %2.8b":"+w"(b[k]):"w"(i),"w"(j));
#endif
            }
        }
    }
}
int main()try{
    cout<<setprecision(10);
    const int mib=1<<20;
    const int span=192*mib;
    vector<uint8_t> buf(span);
    uint32_t z=77;
    for(auto& c:buf){z=1664525*z+1013904223;c=z>>24;}
    cout<<"measure,threads,round,work,ms,rate_giga_per_s\n";
    auto emit=[](string name,int nt,int rep,int64_t work,double dt){
        if(rep>=0)cout<<name<<','<<nt<<','<<rep<<','<<work<<','<<dt<<','<<(work/1e6/dt)<<endl;
    };
#ifdef __linux__
    perf_event_attr e{};e.size=sizeof(e);e.type=PERF_TYPE_HARDWARE;e.config=PERF_COUNT_HW_CACHE_MISSES;
    e.exclude_kernel=e.exclude_hv=1;
    int fd=syscall(SYS_perf_event_open,&e,0,-1,-1,0);
    if(fd<0)cerr<<"cache_misses unavailable "<<strerror(errno)<<endl;
    else {
        volatile auto keep=read_lines(buf.data(),span,1);(void)keep;
        uint64_t misses=0;
        if(read(fd,&misses,sizeof(misses))==sizeof(misses))cerr<<"cache_misses_stream "<<misses<<endl;
        close(fd);
    }
#else
    cerr<<"cache_misses unavailable (time-based sweep only)"<<endl;
#endif
#ifdef __ARM_FEATURE_DOTPROD
    constexpr int lanes=16;
#else
    constexpr int lanes=8;
#endif
    vector<int> ts={1,2,4};
#ifdef __APPLE__
    ts.push_back(8);
#endif
    for(int nt:ts){
        for(int rep=-1;rep<7;rep++){
            for(int bytes:{16384,262144,2*mib,16*mib,span}){
                if(nt!=1&&bytes!=span)continue;
                int repeats=max(1,(span/bytes))|1;
                vector<uint64_t> sink(nt);
                auto dt=timed(nt,[&](int t){sink[t]=read_lines(buf.data()+t*(bytes/nt),bytes/nt,repeats);});
                check(accumulate(sink.begin(),sink.end(),uint64_t(0))>0,"invalid reduction");
                emit("bytes_"+to_string(bytes),nt,rep,int64_t(bytes)*repeats,dt);
            }
            int it=2000000;
            for(int fp=0;fp<=1;fp++){
                auto dt=timed(nt,[&](int){arithmetic(it,fp);});
                emit(fp?"fma_ops":"int8_ops",nt,rep,int64_t(nt)*it*8*2*(fp?4:lanes),dt);
            }
        }
    }
    buf.clear();buf.shrink_to_fit();
    Sample s; Model q("compact.gguf",collect,&s);
    int matrices=0;int64_t nparams=0,nbytes=0;set<const void*> seen;
    for(auto& p:llama_internal_get_tensor_map(q.m)){
        auto t=p.second;
        if(t->ne[1]<=1||!seen.insert(t->data).second)continue;
        matrices++;nparams+=ggml_nelements(t);nbytes+=ggml_nbytes(t);
    }
    cerr<<"matrix_count "<<matrices<<" matrix_parameters "<<nparams<<" matrix_bytes "<<nbytes<<endl;
    check(matrices==197,"unexpected model");
    auto sample=get_sample(q,s,"We watched the moon rise above the lake.");
    for(string part:{"gate","down"}){
        Matrix m(q,part);auto v=quant(part=="gate"?sample.gate:sample.down);
        vector<float> target(m.rows),out(m.rows);
        m.apply(stock(),v.data(),target.data());
        for(int nt:ts)for(int rep=-1;rep<7;rep++)for(int ordinal=0;ordinal<2;ordinal++){
            bool local=(rep+ordinal+1)%2;
            auto fn=local?iq_dot:stock();
            int repeats=20*nt;
            auto dt=timed(nt,[&](int t){
                for(int r=0;r<repeats;r++)m.apply(fn,v.data(),out.data(),t*m.rows/nt,m.rows/nt);
            });
            identical(out,target);
            emit(part+(local?"_ag":"_stock"),nt,rep,int64_t(repeats)*2*m.width*m.rows,dt);
        }
    }
    cerr<<"matched all matrix outputs"<<endl;
}catch(const exception& e){cerr<<e.what()<<endl;return 1;}
