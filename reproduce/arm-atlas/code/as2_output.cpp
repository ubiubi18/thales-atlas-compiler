// Q3 and Atlas4 both use 68,608 parameter bytes. Plain4 uses 640 fewer.
// Split a 12-bit coefficient into a signed high byte and an unsigned nibble.
#include "as2_storage.hpp"
#include <random>

namespace as2 {
struct Head : Compact {
    explicit Head(const string& base,int mode):Compact(base,mode,2) {
        if(!tag) return;
        for(int i=0;i<256;i++) {
            auto* p=tok12.data()+96*i;
            uint8_t tmp[96]={};
            for(int j=0;j<64;j++) {
                int off=24*(j/16);
                int high=(p[off+16+j%8]>>(4*(j/8%2)))&15;
                int u=p[off+j%16]+256*high;
                tmp[j]=uint8_t((u>>4)-128);
                tmp[64+j%32]|=(u&15)<<(4*(j/32));
            }
            memcpy(p,tmp,96);
        }
    }

    // Exact signed value, including the +1 from using bias 2047, not 2048.
    int level(int id,int j) const {
        auto p=tok12.data()+96*id;
        return 16*int(int8_t(p[j]))+((p[64+j%32]>>(4*(j/32)))&15)+1;
    }

    void embed(int id,float* x) const {
        if(!tag) return token<false>(id,x);
        float gain=f16(gain12[id]);
        for(int j=0;j<64;j++) x[j]=gain*level(id,j);
    }

    static inline int32x4_t partial(const uint8_t* p,const Input8& a) {
        int8x16_t low[4];
        for(int i=0;i<2;++i) {
            auto nib=vld1q_u8(p+64+16*i);
            low[i]=vreinterpretq_s8_u8(vandq_u8(nib,vdupq_n_u8(15)));
            low[2+i]=vreinterpretq_s8_u8(vshrq_n_u8(nib,4));
        }
        int32x4_t hi={},lo={};
#ifdef __ARM_FEATURE_DOTPROD
        for(int i=0;i<4;i++) {
            hi=vdotq_s32(hi,vreinterpretq_s8_u8(vld1q_u8(p+16*i)),a.v[i]);
            lo=vdotq_s32(lo,low[i],a.v[i]);
        }
#else
        int16x8_t t={};
        for(int i=0;i<4;i++) {
            // 2 * 128 * 127 and 8 * 15 * 127 both fit int16.
            auto b=vreinterpretq_s8_u8(vld1q_u8(p+16*i));
            auto v=a.v[i];
            auto h=vmull_s8(vget_low_s8(b),vget_low_s8(v));
            hi=vpadalq_s16(hi,vmlal_high_s8(h,b,v));
            t=vmlal_s8(t,vget_low_s8(low[i]),vget_low_s8(v));
            t=vmlal_high_s8(t,low[i],v);
        }
        lo=vpaddlq_s16(t);
#endif
        return vaddq_s32(vshlq_n_s32(hi,4),lo);
    }

    void output(const float* z,float* logits) const {
        Input8 a(z);
        if(!tag) {
            // Q3 has FP16 rows. The activations are rounded at the same point.
            float rounded[64];
            for(int j=0;j<64;j++) rounded[j]=float(a.v[j/16][j%16])*a.scale;
            return head<false>(rounded,logits);
        }
        int sum=0;
        for(int i=0;i<4;i++) sum+=vaddlvq_s8(a.v[i]);
        for(int id=0;id<256;id+=4) {
            int32x4_t d[4];
            for(int j=0;j<4;j++) d[j]=partial(tok12.data()+(id+j)*96,a);
            auto acc=vpaddq_s32(vpaddq_s32(d[0],d[1]),vpaddq_s32(d[2],d[3]));
            acc=vaddq_s32(acc,vdupq_n_s32(sum));
            auto scale=vmulq_n_f32(as_cpu::scales(gain12.data()+id),a.scale);
            vst1q_f32(logits+id,vmulq_f32(vcvtq_f32_s32(acc),scale));
        }
    }

    void step(int id,int t,float* logits) {
        float x[64],z[64];
        embed(id,x);
        hidden(t,x,z,dynamic8);
        output(z,logits);
    }

    void verify_head(const string& base) const {
        Net ref(base+".atn");
        float x[64],y[256];
        for(int i=0;i<256;i++) {
            embed(i,x);
            check(equal(x,x+64,ref.embed.data()+i*64),"tied table mismatch");
        }
        mt19937 gen(731);
        for(int trial=0;trial<20;trial++) {
            for(int i=0;i<64;i++)
                x[i]=trial==0 ? 0 : trial==1 ? 1 : trial==2 ? (i%2 ? 1 : -1) :
                     float(int(gen()%8193)-4096)/256;
            output(x,y);
            float peak=0;
            for(float q:x) peak=max(peak,abs(q));
            float scale=peak/127,ratio=peak>0 ? 127/peak : 0;
            float rounded[64];
            for(int i=0;i<64;i++) rounded[i]=nearbyintf(x[i]*ratio);
            if(!tag) for(float& q:rounded) q*=scale;
            for(int i=0;i<256;i++) {
                if(!tag) check(y[i]==dot(rounded,ref.embed.data()+64*i,64),"rounded Q3 head");
                else {
                    int s=0;
                    for(int j=0;j<64;j++) s+=level(i,j)*int(rounded[j]);
                    check(y[i]==s*(f16(gain12[i])*scale),"split dot error");
                }
            }
        }
    }
};

constexpr int tags[]={0,3,2};
struct Trial {
    string root;
    array<unique_ptr<Compact>,3> direct;
    array<unique_ptr<Head>,3> split;
    vector<float> out=vector<float>(2048*256);

    Trial(const string& dir,int seed,bool verify):root(dir+"/"+to_string(seed)+"-") {
        for(int i=0;i<3;i++) {
            int tag=tags[i];
            string base=root+names[tag];
            split[i]=make_unique<Head>(base,tag);
            if(verify) {
                direct[i]=make_unique<Compact>(base,tag,2);
                split[i]->verify_head(base);
            }
        }
    }

    double run(int k,const uint8_t* data,int n,bool generate) {
        int id=0;
        auto start=Clock::now();
        for(int i=0;i<n;i++) {
            int t=i%64;
            if(!generate || t<8) id=data[i];
            float* p=out.data()+256*i;
            if(k%2) split[k/2]->step(id,t,p);
            else direct[k/2]->forward(id,t,p,dynamic8);
            if(generate && t>=7 && t<63) id=int(max_element(p,p+256)-p);
        }
        return chrono::duration<double,milli>(Clock::now()-start).count();
    }

    void bench(int seed,const vector<uint8_t>& data,bool generate) {
        array<vector<float>,6> ref;
        constexpr int sequence[]={0,1,5,2,4,3};
        for(int r=-1;r<12;r++) for(int j=0;j<6;j++) {
            int k=r<0 ? j : (sequence[j]+r)%6;
            double ms=run(k,data.data(),2048,generate);
            if(r<0) ref[k]=out;
            check(!memcmp(ref[k].data(),out.data(),out.size()*sizeof(float)),"nonrepeatable output");
            cout<<seed<<','<<(generate ? "generate" : "replay")<<','<<r<<','<<j<<','
                <<names[tags[k/2]]<<','<<(k%2 ? "a8" : "float")<<','<<file_size<<','
                <<split[k/2]->bytes<<",2048,"<<ms<<'\n';
        }
        cout.flush();
    }

    void score(int seed,const vector<uint8_t>& data) {
        double loss[3]={},ms[3]={};
        int hits[3]={},count=int(data.size())-1;
        for(int p=0;p<count;p+=2048) for(int j=0;j<3;j++) {
            int n=min(2048,count-p),k=(p/2048+j)%3;
            ms[k]+=run(2*k+1,data.data()+p,n,false);
            for(int i=0;i<n;i++) {
                auto z=out.data()+i*256;
                int target=data[p+i+1];
                auto top=max_element(z,z+256);
                hits[k]+=top-z==target;
                double total=0;
                for(int l=0;l<256;l++) total+=exp(double(z[l])-*top);
                loss[k]+=log(total)+double(*top)-z[target];
            }
        }
        for(int k=0;k<3;k++) {
            check(isfinite(loss[k]),"invalid output loss");
            cout<<seed<<','<<names[tags[k]]<<','<<file_size<<','<<split[k]->bytes<<','
                <<count<<','<<hits[k]<<','<<loss[k]/(count*log(2.))<<','<<ms[k]<<'\n';
        }
        cout.flush();
    }
};
} // namespace as2

int main(int argc,char** argv) try {
    using namespace as2;
    check(argc==3,"as2_output bench|score PRIVATE_FOLDER");
    bool bench=string(argv[1])=="bench";
    check(bench || string(argv[1])=="score","unknown output trial");
    string dir=argv[2];
    ifstream f(dir+(bench ? "/validation.bin" : "/test.bin"),ios::binary);
    auto input=read<uint8_t>(f,bench ? 2048 : 1291969);
    check(f.peek()==EOF,"fixture length");
    cout<<setprecision(12);
    if(bench) cout<<"seed,scenario,round,order,mode,output,file_bytes,parameter_bytes,positions,elapsed_ms\n";
    else cout<<"seed,mode,file_bytes,parameter_bytes,positions,hits,bpb,elapsed_ms\n";
    for(int seed:{101,211,307,419,523}) {
        Trial trial(dir,seed,bench);
        if(bench) {
            trial.bench(seed,input,false);
            trial.bench(seed,input,true);
        } else trial.score(seed,input);
    }
} catch(const std::exception& e) {std::cerr<<e.what()<<std::endl;return 1; }
