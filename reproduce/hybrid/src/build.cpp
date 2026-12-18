#include "fitted.hpp"
#include <filesystem>
Atlas make_atlas(Format mode){
    Atlas d;
    const int xs[8]={1,12,1,5,0,-5,-1,-12},ys[8]={0,5,1,12,1,12,1,5};
    for(int i=0;i<8;i++){
        float norm=hypotf(xs[i],ys[i]);
        d.x[i]=mode==Uniform?cos(i*M_PI/8):xs[i]/norm;
        d.y[i]=mode==Uniform?sin(i*M_PI/8):ys[i]/norm;
        d.x[i+8]=-d.x[i];d.y[i+8]=-d.y[i];
    }
    return d;
}
// A four-bit direction selects a common projection. The high nibble scales it.
// Fit each 32-weight block on weights alone with equal search budgets.
void fit(const float* x,uint8_t* out,Format mode,const Atlas& d){
    float axis[16],maxAbs=0;int index[16];
    for(int i=0;i<16;i++){
        float a=x[2*i],b=x[2*i+1],best=-INFINITY;
        if(polar(mode)){
            for(int j=0;j<16;j++){
                float dot=d.x[j]*a+d.y[j]*b;
                if(dot>best){best=dot;index[i]=j;}
            }
            axis[i]=best;maxAbs=max(maxAbs,hypotf(a,b));
        }else maxAbs=max(maxAbs,max(abs(a),abs(b)));
    }
    float bestErr=INFINITY;
    for(int k=0;k<=20;k++){
        uint8_t tmp[18]={};
        const float frac=.65f+k*.025f;
        sethalf(tmp,frac*maxAbs/(polar(mode)?15:7));
        float s=halfvalue(tmp);
        float inv=s>0?1/s:0,err=0;
        if(polar(mode)){
            for(int i=0;i<16;i++){
                int m=clamp(int(nearbyintf(axis[i]*inv)),0,15);
                tmp[2+i]=m*16+index[i];
                float a=x[2*i]-s*m*d.x[index[i]],b=x[2*i+1]-s*m*d.y[index[i]];
                err+=a*a+b*b;
            }
        }else{
            for(int i=0;i<32;i++){
                int v=clamp(int(nearbyintf(x[i]*inv)),-7,7);
                tmp[2+i%16]|=(v+8)<<(4*(i/16));
                float a=x[i]-s*v;err+=a*a;
            }
        }
        if(err<bestErr){memcpy(out,tmp,18);bestErr=err;}
    }
}
float decode(const uint8_t* row,int j,Format mode,const Atlas& atlas){
    float s=halfvalue(row);
    if(mode==Q8)return s*int8_t(row[2+j]);
    if(polar(mode)){
        auto v=row[2+j/2];return s*(v>>4)*(j%2?atlas.y:atlas.x)[v&15];
    }
    return s*(int((row[2+j%16]>>(4*(j/16)))&15)-8);
}
struct Audit {double sq=0,base=0,maxDelta=0;int matrices=0;};
void matrix(istream& src,istream& ref,ostream& dest,int m,int n,Format mode,Atlas atlas,Audit& audit){
    int groups=n/32,stride=step(mode);
    vector<float> w(m*n);read_exact(ref,w.data(),w.size());
    if(mode==Raw){dump(dest,w.data(),w.size());return;}
    bool learned=mode==Learned;
    float cx=0,cy=0;
    if(learned){
        fit_rays(w,atlas,cx,cy);
        dump(dest,&atlas,1);dump(dest,&cx,1);dump(dest,&cy,1);
        mode=Thales;
    }
    Bytes packed(m*groups*stride);
    if(mode==Q8||mode==Q4)read_exact(src,packed.data(),packed.size());
    else for(int i=0;i<m*groups;i++)fit(&w[32*i],&packed[stride*i],mode,atlas);
    Projection p;p.m=m;p.n=n;p.kind=learned?Learned:mode;p.cx=cx;p.cy=cy;p.fitted=atlas;p.data.resize(packed.size());
    for(int i=0;i<m;i++)for(int g=0;g<groups;g++){
        const auto* row=&packed[(i*groups+g)*stride];
        auto* tile=&p.data[(i/16*groups+g)*16*stride];
        memcpy(tile+2*(i%16),row,2);
        for(int j=0;j<stride-2;j++){
            int dst=polar(mode)?16*j+i%16:((i%16)/4)*(stride-2)*4+(j/4)*16+(i%4)*4+j%4;
            tile[32+dst]=row[2+j];
        }
    }
    // Compare every output to a scalar row-major decoding, including activation rounding.
    vector<float> a(n),y(m);
    for(int j=0;j<n;j++)a[j]=sinf(j*1.251f+.25f*audit.matrices);
    p.apply(a.data(),y.data(),atlas);
    for(int i=0;i<m;i++){
        double sum=0;
        if(learned)for(int j=0;j<n;j+=2)sum+=double(a[j])*cx+double(a[j+1])*cy;
        for(int g=0;g<groups;g++){
            auto* row=&packed[(i*groups+g)*stride];auto* x=&a[g*32];
            float peak=0;
            for(int j=0;j<32;j+=2)peak=max(peak,polar(mode)?sqrtf(x[j]*x[j]+x[j+1]*x[j+1]):max(abs(x[j]),abs(x[j+1])));
            float scale=max(peak/127,1e-12f);
            int dot=0;
            for(int j=0;j<32;j++){
                double orig=w[i*n+g*32+j],e=orig-decode(row,j,mode,atlas);
                orig+=j%2?cy:cx;
                audit.sq+=e*e;audit.base+=orig*orig;
                if(!polar(mode)){
                    int code=mode==Q8?int(int8_t(row[2+j])):int((row[2+j%16]>>(4*(j/16)))&15)-8;
                    dot+=code*int(nearbyintf(x[j]*(1/scale)));
                }else if(j%2==0){
                    int v=row[2+j/2],k=v&15;
                    float proj=fmaf(atlas.y[k],x[j+1],atlas.x[k]*x[j]);
                    dot+=(v>>4)*int(nearbyintf(proj*(1/scale)));
                }
            }
            sum+=dot*(scale*halfvalue(row));
        }
        audit.maxDelta=max(audit.maxDelta,abs(sum-y[i]));
    }
    audit.matrices++;dump(dest,p.data.data(),p.data.size());
}
int main(int argc,char** argv)try{
    if(argc!=7)throw runtime_error("build mode shared.sq8 tokenizer.bin body raw_body out");
    Format mode=Format(stoi(argv[1]));require(mode>=Raw && mode<=Learned,"bad type");
    ifstream base(argv[2],ios::binary),tokenizer(argv[3],ios::binary),src(argv[4],ios::binary),ref(argv[5],ios::binary);
    require(base&&tokenizer&&src&&ref,"missing inputs");
    Header h{MAGIC,uint32_t(mode),D,R,TokenizerSize};
    ofstream dest(argv[6],ios::binary);dump(dest,h.data(),h.size());
    base.seekg(-VocabSize,ios::end);Bytes v(VocabSize);read_exact(base,v.data(),v.size());dump(dest,v.data(),v.size());
    auto atlas=make_atlas(mode);
    if(polar(mode))dump(dest,&atlas,1);
    Audit audit;
    auto norm=[&](){
        Row a;read_exact(ref,a.data(),D);
        if(mode==Q8||mode==Q4){Row b;read_exact(src,b.data(),D);require(a==b,"RMS weights differ");}
        dump(dest,a.data(),D);
    };
    for(int l=0;l<L;l++){
        norm();
        for(int j=0;j<4;j++)matrix(src,ref,dest,D,D,mode,atlas,audit);
        norm();
        for(int j=0;j<2;j++)matrix(src,ref,dest,F,D,mode,atlas,audit);
        matrix(src,ref,dest,D,F,mode,atlas,audit);
    }
    norm();
    require(ref.peek()==EOF && ((mode!=Q8&&mode!=Q4)||src.peek()==EOF),"extra data");
    Bytes tok(TokenizerSize);read_exact(tokenizer,tok.data(),tok.size());dump(dest,tok.data(),tok.size());
    dest.close();
    auto bytes=filesystem::file_size(argv[6]);
    require(bytes==bodybytes(mode)+VocabSize+TokenizerSize+sizeof(Header)+(polar(mode)?sizeof(Atlas):0)+(mode==Learned?42*(sizeof(Atlas)+8):0),"file size mismatch");
    cout<<argv[6]<<','<<bytes<<','<<audit.matrices<<','<<setprecision(9)<<(mode?sqrt(audit.sq/audit.base):0)<<','<<audit.maxDelta<<endl;
    require(audit.maxDelta<.0002,"scalar and NEON disagree");
    return 0;
}catch(const exception& e){cerr<<e.what()<<endl;return 1;}
