#include "candidates.hpp"
#include <tuple>
// A byte selects two IQ4_XS signed codes. Factor the exact direction once.
struct Atlas{
    vector<pair<int,int>> directions;
    int16_t scale[256];uint8_t index[256];
    explicit Atlas(bool reduce){
        map<pair<int,int>,int> seen;
        for(int i=0;i<256;i++){
            int a=iq_values[i&15],b=iq_values[i>>4];
            int k=reduce?(a<0?-1:1)*gcd(abs(a),abs(b)):1;
            pair<int,int> d{a/k,b/k};
            if(!seen.count(d)){seen[d]=int(directions.size());directions.push_back(d);}
            index[i]=seen.at(d);scale[i]=k;
            check(a==d.first*k&&b==d.second*k,"direction reconstruction");
        }
        check(directions.size()==size_t(reduce?241:256),"unexpected codebook");
    }
};
static const Atlas raw(false),thales(true);
#include "tile.hpp"
// Reference is a separate application of one complete matrix for every request.
template<int B> void serial(const Matrix& m,const vector<uint8_t>& x,float* y,ggml_vec_dot_t fn){
    for(int b=0;b<B;b++)m.apply(fn,x.data()+b*(m.width/256*292),y+b*m.rows);
}
// Vector reuse. Share a decoded weight group across up to four independent inputs.
template<int B,int N> void reuse(const Matrix& m,const vector<uint8_t>& x,float* y){
    constexpr int n=B<N?B:N;
    for(int i=0;i<m.rows;i++)for(int t=0;t<B;t+=n)
        tile<n>(m.width,m.rows,m.w,x.data(),y,i,i+1,t);
}
template<int B,bool reduce> void lookup(const Matrix& m,const vector<uint8_t>& x,float* y,
                                         int16_t* lut,int32_t* sums){
    auto& a=reduce?thales:raw;
    int d=a.directions.size(),stride=m.width/256*292;
    fill(y,y+m.rows*B,0.0f);
    for(int q=0;q<m.width/256;q++){
        fill(sums,sums+m.rows*B,0);
        for(int j=0;j<8;j++){
            // Tables depend on activations, so all builds are inside the timer.
            for(int k=0;k<16;k++)for(int h=0;h<d;h++){
                auto [u,v]=a.directions[h];
                for(int b=0;b<B;b++){
                    auto xp=(const int8_t*)(x.data()+b*stride+q*292+4+j*32+k);
                    lut[(k*d+h)*B+b]=u*xp[0]+v*xp[16];
                }
            }
            for(int i=0;i<m.rows;i++){
                auto w=m.w+i*m.stride+q*136;
                int32_t partial[B]={};
                for(int k=0;k<16;k++){
                    int code=w[8+j*16+k],h=reduce?a.index[code]:code;
                    int coeff=reduce?a.scale[code]:1;
                    auto p=lut+(k*d+h)*B;
                    for(int b=0;b<B;b++)partial[b]+=p[b]*coeff;
                }
                int sc=multiplier(w,j);
                for(int b=0;b<B;b++)sums[i*B+b]+=sc*partial[b];
            }
        }
        for(int i=0;i<m.rows;i++){
            float s=fp16(m.w+i*m.stride+q*136);
            for(int b=0;b<B;b++)y[b*m.rows+i]+=s*factor(x.data()+b*stride+q*292)*float(sums[i*B+b]);
        }
    }
}
template<int B> void evaluate(const Matrix& m,const vector<vector<uint8_t>>& inputs,const string& name){
    vector<uint8_t> x;
    set<vector<uint8_t>> unique;
    for(int i=0;i<B;i++){x.insert(x.end(),inputs[i].begin(),inputs[i].end());unique.insert(inputs[i]);}
    check(unique.size()==B,"repeated activation");
    vector<float> ref(B*m.rows),out(B*m.rows);
    serial<B>(m,x,ref.data(),stock());
    vector<int16_t> lut(16*256*B);vector<int32_t>sums(m.rows*B);
#ifdef __ARM_FEATURE_DOTPROD
    auto best=alternatives::dot<2,0,false>;
#else
    auto best=iq_dot;
#endif
    vector<pair<string,function<void()>>> methods={
        {"stock",[&]{serial<B>(m,x,out.data(),stock());}},
        {"direct",[&]{serial<B>(m,x,out.data(),best);}},
        {"solo",[&]{reuse<B,1>(m,x,out.data());}},
        {"shared_decode",[&]{reuse<B,4>(m,x,out.data());}},
        {"cartesian",[&]{lookup<B,false>(m,x,out.data(),lut.data(),sums.data());}},
        {"thales",[&]{lookup<B,true>(m,x,out.data(),lut.data(),sums.data());}}};
    for(auto& c:methods){c.second();identical(out,ref);}
    mt19937 gen(111+B+m.width);
    for(int r=0;r<6;r++){
        if(r%2==0)shuffle(methods.begin(),methods.end(),gen);
        else reverse(methods.begin(),methods.end());
        int order=0;
        for(auto& c:methods){
            int reps=B<=2?3:1;
            auto st=Clock::now();
            for(int j=0;j<reps;j++){barrier_memory();c.second();}
            double dt=ms(st)/reps;
            identical(out,ref);
            cout<<name<<','<<B<<','<<r<<','<<order++<<','<<c.first<<','<<dt<<','<<m.rows*B<<",1\n";
        }
    }
    cout.flush();
}
int main()try{
    Sample s; Model q("compact.gguf",collect,&s);
    vector<vector<uint8_t>> gates,downs;
    for(int i=0;i<32;i++){
        auto a=get_sample(q,s,"The temperature in room "+to_string(i+1)+" is");
        gates.push_back(quant(a.gate));downs.push_back(quant(a.down));
    }
    cout<<"matrix,batch,round,order,method,ms,outputs,exact\n"<<setprecision(10);
    for(string part:{"gate","down"}){
        Matrix m(q,part);auto& x=part=="gate"?gates:downs;
        evaluate<1>(m,x,part);evaluate<2>(m,x,part);evaluate<4>(m,x,part);
        evaluate<8>(m,x,part);evaluate<16>(m,x,part);evaluate<32>(m,x,part);
    }
    cerr<<"directions "<<thales.directions.size()<<" of "<<raw.directions.size()<<endl;
}catch(const exception& e){cerr<<e.what()<<endl;return 1;}
