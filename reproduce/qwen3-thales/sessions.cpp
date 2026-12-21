// SPDX-License-Identifier: MIT
#include "runner.hpp"
using namespace run;
using Clock=std::chrono::steady_clock;
double elapsed(Clock::time_point t) {
    return std::chrono::duration<double,std::milli>(Clock::now()-t).count();
}
long rss(){rusage u{};require(!getrusage(RUSAGE_SELF,&u),"memory");return u.ru_maxrss;}
struct Trials {
    int ids[3][4][24];
    explicit Trials(const std::string& tag){
        std::ifstream f("local/"+tag+".u32",std::ios::binary);
        f.read(reinterpret_cast<char*>(ids),sizeof(ids));
        require(f && f.peek()==EOF,"bad requests");
    }
};
struct Output{
    double prompt=0,decode=0,total=0;
    int skipped=0;
    int ids[3][4][8]{};
};
struct Replay {
    std::fstream f;
    bool check;
    size_t entries=0;
    Replay(const std::string& dest,bool test):check(test){
        f.open(dest,std::ios::binary|(test ? std::ios::in : (std::ios::out|std::ios::trunc)));
        require(f.is_open(),"score trace");
    }
    void consume(const Scores& scores,int t,int slot,int step){
        size_t offset=((t*4+slot)*8+step)*sizeof(Scores);
        if(check){
            Scores canonical;
            f.seekg(offset);f.read(reinterpret_cast<char*>(canonical.data()),sizeof(Scores));
            require(f.good() && std::memcmp(&canonical,&scores,sizeof(Scores))==0,"unequal score trace");
        }else{
            f.seekp(offset);f.write(reinterpret_cast<const char*>(scores.data()),sizeof(Scores));
            require(f.good(),"save scores");
        }
        entries+=V;
    }
};
template<int B>Output serve(const Machine& m,KV& cache,const Trials& data,bool keep,Scores* scores,Replay* trace=nullptr){
    Output ans;
    auto now=Clock::now();
    for(int base=0;base<4;base+=B){
        for(int t=0;t<3;t++){
            auto start=Clock::now();
            int skip=0;
            if(keep && t>0){
                for(;skip<23;skip++){
                    bool same=true;
                    for(int j=0;j<B;j++)same&=data.ids[t][base+j][skip]==data.ids[t-1][base+j][skip];
                    if(!same)break;
                }
                ans.skipped+=skip*B;
            }
            Vec a[4];int ids[B];
            if constexpr(B==1){
                // Serial control is already tiled by four positions during prefill.
                int i=skip;
                for(;i+4<=24;i+=4){
                    m.body<4,false>(cache,data.ids[t][base]+i,i,i==20?a:nullptr);
                }
                if(i==24)a[0]=a[3];
                for(;i<24;i++)m.body<1,false>(cache,data.ids[t][base]+i,i,i==23?a:nullptr);
            }else{
                for(int i=skip;i<24;i++){
                    for(int j=0;j<B;j++)ids[j]=data.ids[t][base+j][i];
                    m.body<B,true>(cache,ids,i,i==23?a:nullptr);
                }
            }
            for(int step=0;step<8;step++){
                if(step)m.body<B,true>(cache,ids,23+step,a);
                m.bank.apply<B>(a,scores);
                for(int j=0;j<B;j++){
                    ids[j]=best(scores[j]);
                    ans.ids[t][base+j][step]=ids[j];
                    if(trace)trace->consume(scores[j],t,base+j,step);
                }
                if(!step){ans.prompt+=elapsed(start);start=Clock::now();}
            }
            ans.decode+=elapsed(start);
        }
    }
    ans.total=elapsed(now);
    return ans;
}
void compare(const std::string& name){
    auto m=std::make_unique<Machine>("cache/"+name);
    auto scores=std::make_unique<Scores[]>(4);
    KV kv(4,32);
    int q[8][4];
    std::ifstream f("local/verify.u32",std::ios::binary);
    f.read(reinterpret_cast<char*>(q),sizeof(q));
    require(f && f.peek()==EOF,"missing check inputs");
    Vec z[4];
    auto trace=std::make_unique<Scores[]>(32);
    std::ofstream out("local/arm-"+name+".f32",std::ios::binary);
    for(int t=0;t<8;t++){
        m->body<4,true>(kv,q[t],t,z);
        m->bank.apply<4>(z,scores.get());
        for(int i=0;i<4;i++){
            trace[i*8+t]=scores[i];
            require(std::all_of(scores[i].begin(),scores[i].end(),[](float v){return std::isfinite(v);}),"nonfinite");
        }
    }
    out.write(reinterpret_cast<char*>(trace.get()),32*sizeof(Scores));
    require(out.good(),"score output");
    if(m->bank.k==V){
        auto orig=std::make_unique<Network>("cache/"+name);
        for(int i=0;i<4;i++)for(int t=0;t<8;t++){
            orig->step(q[t][i],t);
            require(std::memcmp(orig->logits,&trace[i*8+t],sizeof(Scores))==0,"AX mismatch");
        }
    } else {
        for(int i=0;i<4;i++)for(int t=0;t<8;t++){
            m->body<1,false>(kv,q[t]+i,t,z);
            m->bank.apply<1>(z,scores.get());
            require(std::memcmp(scores.get(),&trace[i*8+t],sizeof(Scores))==0,"B1 mismatch");
        }
    }
    std::cout<<name<<" "<<(m->bank.k==V?"AX":"serial")<<" identical logits "<<32*V<<std::endl;
}
void replay(const std::string& name,const std::string& which){
    auto model=std::make_unique<Machine>("cache/"+name);
    auto scores=std::make_unique<Scores[]>(4);
    Trials data(which);
    std::string file="local/trace-"+name+"-"+which+".f32";
    for(bool test:{false,true}){
        Replay clip(file,test);
        KV kv(test?4:1,test?32:256);
        auto ans=test?serve<4>(*model,kv,data,true,scores.get(),&clip):
                      serve<1>(*model,kv,data,false,scores.get(),&clip);
        require(ans.skipped==((test && which=="follow")?128:0) && clip.entries==96*V,"cache check");
        std::cout<<name<<" "<<which<<" "<<(test?"identical":"reference")<<" "<<clip.entries
                 <<" skipped "<<ans.skipped<<std::endl;
    }
}
int main(int argc,char** argv){
    try{
        require(argc>=3,"arguments");
        std::string what=argv[1],name=argv[2];
        if(what=="verify"){compare(name);return 0;}
        if(what=="replay" && argc==4){replay(name,argv[3]);return 0;}
        require(what=="run" && argc==8,"run MODEL task batch capacity touch reuse");
        std::string task=argv[3];
        int b=std::stoi(argv[4]),cap=std::stoi(argv[5]);
        bool touch=std::stoi(argv[6]),keep=std::stoi(argv[7]);
        require((b==1||b==4) && (cap==32||cap==256||cap==4096),"invalid shape");
        auto init=Clock::now();
        auto m=std::make_unique<Machine>("cache/"+name);
        auto scores=std::make_unique<Scores[]>(b);
        KV kv(b,cap,touch);
        Trials data(task);
        // Page in weights and exercise kernels, then restart all positions at zero.
        Vec state[4];
        int ids[4]; for(int i=0;i<4;i++)ids[i]=data.ids[0][i][0];
        if(b==4){m->body<4,true>(kv,ids,0,state);m->bank.apply<4>(state,scores.get());}
        else {m->body<4,false>(kv,data.ids[0][0],0,state);m->bank.apply<1>(state,scores.get());}
        double setup=elapsed(init);
        auto ans=b==1?serve<1>(*m,kv,data,keep,scores.get()):serve<4>(*m,kv,data,keep,scores.get());
        require(ans.skipped==((keep && task=="follow")?128:0),"skipped tokens");
        auto peak=rss();
        std::cout<<std::fixed<<std::setprecision(5)<<"{\"model\":\""<<name<<"\",\"batch\":"<<b<<",\"capacity\":"<<cap
                 <<",\"touch\":"<<touch<<",\"reuse\":"<<keep<<",\"skipped\":"<<ans.skipped
                 <<",\"setup_ms\":"<<setup<<",\"first_ms\":"<<ans.prompt<<",\"decode_ms\":"<<ans.decode
                 <<",\"total_ms\":"<<ans.total<<",\"rss\":"<<peak<<",\"kv\":"<<kv.items*sizeof(float)<<",\"ids\":[";
        bool first=true;
        for(auto& turns:ans.ids)for(auto& seq:turns)for(int token:seq){
            if(!first)std::cout<<",";
            first=false;
            std::cout<<token;
        }
        std::cout<<"]}"<<std::endl;
    } catch (const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}
}
