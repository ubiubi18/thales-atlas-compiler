#include "candidates.hpp"
using namespace alternatives;
void check_edges(const vector<Choice>& options){
    mt19937 rng(816);
    array<uint8_t,136> w;array<uint8_t,292> v{};
    float one=1;memcpy(v.data(),&one,4);
    for(int test=0;test<1024;test++){
        w[0]=0;w[1]=0x3c;
        for(int i=2;i<136;i++)w[i]=test<8?(i<8?((test&1)?255:0):((test&2)?255:0)):rng();
        for(int i=4;i<260;i++)v[i]=test<8?((test&4)?128:127):rng();
        int sum=0;
        for(int i=0;i<256;i++){
            int g=i/32;
            int sc=((w[4+g/2]>>((g%2)*4))&15)+16*((w[2+g/4]>>(2*(g%4)))&3)-32;
            int code=(w[8+g*16+i%16]>>(i%32>=16?4:0))&15;
            sum+=int(int8_t(v[i+4]))*iq_values[code]*sc;
        }
        for(const auto& opt:options){
            float got=0;opt.fn(256,&got,0,w.data(),0,v.data(),0,1);
            check(got==float(sum),"adversarial mismatch: "+opt.tag);
        }
    }
}
int main(int argc,char** argv)try{
    Sample s; Model q("compact.gguf",collect,&s);
    auto opts=options();check_edges(opts);
    bool confirm=argc==2;
    if(confirm){
        string pick=argv[1];
        opts.erase(remove_if(opts.begin(),opts.end(),[&](const auto& a){
            return a.tag!="stock"&&a.tag!="ag"&&a.tag!=pick;}),opts.end());
        check(opts.size()==3,"confirmation choice");
    }
    vector<string> prompts=confirm?
        vector<string>{"Sailing north across the water,","Why is the sky blue?","def power(x, n):","The value of 51 minus 3 is"}:
        vector<string>{"Once upon a time","7+2=","The capital of","max(1,7)="};
    mt19937 rng(confirm?782:273);
    cout<<"sample,matrix,round,position,variant,ms,rows,exact\n"<<setprecision(10);
    for(int i=0;i<4;i++){
        auto input=get_sample(q,s,prompts[i]);
        for(string name:{"gate","down"}){
            Matrix m(q,name);auto v=quant(name=="gate"?input.gate:input.down);
            vector<float> expected(m.rows),out(m.rows);
            m.apply(stock(),v.data(),expected.data());
            for(auto& c:opts){m.apply(c.fn,v.data(),out.data());identical(out,expected);}
            int n=confirm?10:4;
            int reps=confirm?8:4;
            for(int r=0;r<n;r++){
                if(r%2==0)shuffle(opts.begin(),opts.end(),rng);
                else reverse(opts.begin(),opts.end());
                int pos=0;
                for(auto& c:opts){
                    auto start=Clock::now();
                    for(int j=0;j<reps;j++){barrier_memory();m.apply(c.fn,v.data(),out.data());}
                    auto dt=ms(start)/reps;
                    identical(out,expected);
                    cout<<i<<','<<name<<','<<r<<','<<pos++<<','<<c.tag<<','<<dt<<','<<m.rows<<",1\n";
                }
            }
        }
        cout.flush();
    }
    cerr<<"1024 independent edge checks per candidate and all timed outputs passed"<<endl;
}catch(const exception& e){cerr<<e.what()<<endl;return 1;}
