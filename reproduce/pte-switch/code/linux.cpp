// Qwen3-8B Linux AArch64 benchmark. Only replace mappings owned by this process.
// All weight mappings are read-only and shared. One foreground reader.
#include "paired.hpp"
#include <arm_neon.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <atomic>
#include <iomanip>
#include <random>
#include <sstream>
extern "C" {
    int pte_open_ro(const char*,size_t*);
    void* pte_mmap_base(int,size_t);
    int pte_reset_base(void*,int,size_t);
    int pte_apply_file(void*,int,size_t,const char*);
    int pte_munmap(void*,size_t);
    int pte_close(int);
}
using namespace pte;
using Weights=const uint16_t*;
using Output=vector<float>;
constexpr int Half=2048;
constexpr size_t Layer=2ull*Rows*Half;
using Input=array<float,2*Half>;
double elapsed(Clock::time_point t){return chrono::duration<double,milli>(Clock::now()-t).count();}
struct WeightFile {
    int fd;
    explicit WeightFile(const char* path){
        size_t bytes=0;
        fd=pte_open_ro(path,&bytes);
        check(fd>=0 && bytes==BackingBytes(),"wrong backing file");
        struct stat st{};
        check(fstat(fd,&st)==0 && S_ISREG(st.st_mode) && !(st.st_mode&0222),"expected a read-only regular file");
    }
    static size_t BackingBytes(){return pte::Backing;}
    ~WeightFile(){pte_close(fd);}
};
struct View {
    int fd;
    void* base;
    explicit View(int file):fd(file),base(pte_mmap_base(file,pte::Backing)){
        check(base!=nullptr,"mmap failed");
    }
    View(const View&)=delete;
    ~View(){pte_munmap(base,pte::Backing);}
    Weights ptr() const{return static_cast<Weights>(base);}
    void restore(){check(pte_reset_base(base,fd,pte::Backing)==0,"reset failed");}
    void original(const string& path,int expected){
        check(pte_apply_file(base,fd,pte::Backing,path.c_str())==2*expected,"native apply failed");
    }
    void apply(const Swaps& swaps){
        // The entire swap set has already been validated by decode().
        restore();
        auto bind=[&](unsigned dst,unsigned src){
            check(dst<Pages && src<Pages,"address out of range");
            auto target=static_cast<uint8_t*>(base)+size_t(dst)*PageSize;
            void* p=mmap(target,PageSize,PROT_READ,MAP_SHARED|MAP_FIXED,fd,off_t(src)*PageSize);
            check(p==target,"page remap failed");
        };
        for(auto [a,b]:swaps){bind(a,b);bind(b,a);}
    }
};
inline float dot(const uint16_t* w,const float* x){
    float32x4_t v[4]={};
    for(int j=0;j<Half;j+=16){
        for(int k=0;k<4;k++){
            auto a=vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(w+j+4*k),16));
            v[k]=vfmaq_f32(v[k],a,vld1q_f32(x+j+4*k));
        }
    }
    return vaddvq_f32(vaddq_f32(vaddq_f32(v[0],v[1]),vaddq_f32(v[2],v[3])));
}
__attribute__((noinline))
void project(Weights w,const Input& input,float* out){
    for(unsigned i=0;i<Rows;i++,w+=2*Half)
        out[i]=dot(w,input.data())+dot(w+Half,input.data()+Half);
}
void gemv(Weights w,const Input& input,Output& out){
    for(int i=0;i<8;i++)project(w+i*Layer,input,out.data()+i*Rows);
}
void verify_pages(Weights original,Weights mapped,const Swaps& swaps){
    vector<unsigned> index(Pages);
    iota(index.begin(),index.end(),0);
    for(auto [a,b]:swaps)swap(index[a],index[b]);
    for(unsigned i=0;i<Pages;i++)
        if(memcmp(original+size_t(index[i])*Half,mapped+size_t(i)*Half,PageSize))
            throw runtime_error("wrong page "+to_string(i));
}
Output explicit_copy(Weights w,const Swaps& swaps,const Input& input){
    // One temporary 96 MiB layer at a time. Never use a copy in the timed path.
    Output out(8*Rows);
    vector<uint16_t> temp(Layer);
    for(unsigned l=0;l<8;l++){
        memcpy(temp.data(),w+l*Layer,Layer*sizeof(uint16_t));
        for(auto [a,b]:swaps)if(a/(2*Rows)==l){
            auto u=temp.data()+size_t(a%(2*Rows))*Half;
            auto v=temp.data()+size_t(b%(2*Rows))*Half;
            swap_ranges(u,u+Half,v);
        }
        project(temp.data(),input,out.data()+l*Rows);
    }
    return out;
}
void verify_output(const Output& out,const Output& reference){
    check(!memcmp(out.data(),reference.data(),out.size()*sizeof(float)),"GEMV mismatch");
}
void memory(ostream& log,const string& stage,const string& path){
    ifstream maps("/proc/self/smaps");
    string line;long maps_n=0,rss=0,pss=0,dirty=0;bool active=false;
    while(getline(maps,line)){
        if(line.find('-')<line.find(' ')){
            active=line.find(path)!=string::npos;
            if(active)maps_n++;
        }else if(active){
            long k=0;
            if(sscanf(line.c_str(),"Rss: %ld",&k)==1)rss+=k;
            if(sscanf(line.c_str(),"Pss: %ld",&k)==1)pss+=k;
            if(sscanf(line.c_str(),"Private_Dirty: %ld",&k)==1)dirty+=k;
        }
    }
    ifstream status("/proc/self/status");long pt=-1;
    while(getline(status,line))if(sscanf(line.c_str(),"VmPTE: %ld",&pt)==1)break;
    log<<stage<<','<<maps_n<<','<<rss<<','<<pss<<','<<dirty<<','<<pt<<endl;
}
int main(int argc,char** argv)try{
    check(argc==6,"linux_bench ABSOLUTE_BACKING RANKS JOINT A.pte B.pte");
    check(sysconf(_SC_PAGESIZE)==4096 && argv[1][0]=='/',"requires 4 KiB pages and an absolute backing path");
    cout<<fixed<<setprecision(6);
    auto rawA=load_pte(argv[4]),rawB=load_pte(argv[5]);
    Ranks ranks(argv[2]);auto blob=readfile(argv[3]);
    ofstream decodeLog("results/decode.csv");decodeLog<<"round,decode_ms\n";
    for(int i=0;i<=15;i++){
        auto t=Clock::now();auto test=decode(blob,ranks);double ms=elapsed(t);
        check(canonical(test.first)==canonical(rawA) && canonical(test.second)==canonical(rawB),"decoder drift");
        if(i)decodeLog<<i<<','<<ms<<'\n';
    }
    auto both=decode(blob,ranks);
    const Swaps empty;
    const Swaps* original[3]={&rawA,&rawB,&empty};
    const Swaps* decoded[3]={&both.first,&both.second,&empty};
    ofstream mem("results/memory.csv");mem<<"stage,backing_vmas,backing_rss_kib,backing_pss_kib,backing_private_dirty_kib,process_pte_kib\n";
    ofstream timing("results/timing.csv");
    timing<<"round,method,transition,switch_ms,gemv_ms,total_ms\n"<<fixed<<setprecision(6);
    WeightFile file(argv[1]);
    View base(file.fd),live(file.fd);
    Input input;mt19937 rng(177);
    for(auto& x:input)x=(int(rng()%2049)-1024)/1024.f;
    Output refs[3],out(8*Rows);
    for(int j=0;j<3;j++){
        refs[j]=explicit_copy(base.ptr(),*original[j],input);
        if(j<2)live.original(argv[4+j],int(original[j]->size()));else live.restore();
        verify_pages(base.ptr(),live.ptr(),*original[j]);
        gemv(live.ptr(),input,out);verify_output(out,refs[j]);
    }
    memory(mem,"base_and_live",argv[1]);
    auto start=Clock::now();
    View a(file.fd),b(file.fd);
    a.apply(both.first);b.apply(both.second);
    double setup=elapsed(start);
    Weights ready[3]={a.ptr(),b.ptr(),base.ptr()};
    auto warm=Clock::now();
    for(int j=0;j<2;j++){gemv(ready[j],input,out);verify_output(out,refs[j]);}
    double warm_ms=elapsed(warm);
    for(int j=0;j<2;j++)verify_pages(base.ptr(),ready[j],*original[j]);
    memory(mem,"two_more_cached_views",argv[1]);
    for(int j=0;j<3;j++){
        if(j<2)live.apply(*decoded[j]);else live.restore();
        verify_pages(base.ptr(),live.ptr(),*original[j]);
        gemv(live.ptr(),input,out);verify_output(out,refs[j]);
    }
    cout<<"cached_setup_ms="<<setup<<" first_two_gemv_ms="<<warm_ms<<'\n';
    atomic<Weights> selected{base.ptr()};
    const char* methods[]={"upstream","joint_remap","joint_cached"};
    const char* changes[]={"base_to_sql","sql_to_math","math_to_base"};
    array<int,3> order{0,1,2};
    for(int r=0;r<=7;r++){
        shuffle(order.begin(),order.end(),rng);
        for(int m:order){
            for(int j=0;j<3;j++){
                auto t=Clock::now();
                Weights use;
                if(m==2){
                    selected.store(ready[j],memory_order_release);
                    use=selected.load(memory_order_acquire);
                }else{
                    if(j==2)live.restore();
                    else if(m==0)live.original(argv[4+j],int(original[j]->size()));
                    else live.apply(*decoded[j]);
                    use=live.ptr();
                }
                auto mapped=Clock::now();
                gemv(use,input,out);
                auto done=Clock::now();
                verify_output(out,refs[j]);
                if(r)timing<<r<<','<<methods[m]<<','<<changes[j]<<','
                    <<chrono::duration<double,milli>(mapped-t).count()<<','
                    <<chrono::duration<double,milli>(done-mapped).count()<<','
                    <<chrono::duration<double,milli>(done-t).count()<<'\n';
            }
        }
        timing.flush();
    }
    verify_pages(base.ptr(),live.ptr(),empty);
    cout<<"pages_per_view="<<Pages<<" gemv_outputs_per_pass="<<out.size()
        <<" verified_timed_passes=63 verified_warmups=9 page_mismatches=0 output_mismatches=0\n";
    return 0;
}catch(const exception& e){cerr<<e.what()<<'\n';return 1;}
