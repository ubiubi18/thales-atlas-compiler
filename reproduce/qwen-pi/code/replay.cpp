#include "model.hpp"
#include "q6.hpp"
// ARMv8.0, single-thread replay of full matrices. No exported replacement
// symbols in this executable. The reference is the library's original kernel.
int main(int argc,char** argv)try{
    check(argc==2,"replay LOCAL_FILE");
    check(ggml_backend_load("./lib/libggml-cpu-armv8.0_1.so"),"CPU backend");
    llama_backend_init();ggml_cpu_init();
    ifstream f(argv[1],ios::binary);
    for(bool gate:{true,false}){
        int32_t shape[3]={};f.read((char*)shape,sizeof(shape));
        auto [n,rows,block]=shape;
        check(f&&block==(gate?144:210)&&n>=256&&n<=12288&&n%256==0&&rows>0&&rows<=12288,"shape");
        int stride=n/256*block;
        vector<float> input(n*4),ref(rows),test(rows);
        vector<uint8_t> weights(rows*stride),x(n/256*292);
        f.read((char*)input.data(),4*n*sizeof(float));
        f.read((char*)weights.data(),weights.size());check(bool(f),"truncated input");
        auto tr=ggml_get_type_traits_cpu(gate?GGML_TYPE_Q4_K:GGML_TYPE_Q6_K);
        check(tr->nrows==1&&tr->vec_dot_type==GGML_TYPE_Q8_K,"backend");
        auto fast=gate?fast_dot:fast_six;
        auto pass=[&](ggml_vec_dot_t fn,vector<float>& out){
            auto t=Clock::now();
            for(int i=0;i<rows;i++)fn(n,&out[i],0,weights.data()+i*stride,0,x.data(),0,1);
            return ms(t);
        };
        for(int i=0;i<4;i++){
            ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float(input.data()+n*i,x.data(),n);
            pass(tr->vec_dot,ref);pass(fast,test);
            check(all_of(ref.begin(),ref.end(),[](float v){return isfinite(v);})&&
                  !memcmp(ref.data(),test.data(),4*rows),"mismatch");
            for(int r=0;r<4;r++)for(int j=0;j<2;j++){
                bool local=(i+r+j)%2;
                auto msec=pass(local?fast:tr->vec_dot,test);
                check(!memcmp(ref.data(),test.data(),4*rows),"timing drift");
                cout<<(gate?"gate":"down")<<'\t'<<n<<'\t'<<rows<<'\t'<<i<<'\t'<<r
                    <<'\t'<<local<<'\t'<<msec<<endl;
            }
        }
    }
    check(f.peek()==EOF,"trailing data");llama_backend_free();
    cout<<"end"<<endl;
}catch(const exception& e){cerr<<e.what()<<endl;return 1;}
