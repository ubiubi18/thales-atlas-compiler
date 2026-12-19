// Qwen3-8B BF16. Compute deterministic ranks of the half-row L2 norms.
// Within each layer and half, store rank -> row as little-endian uint16.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>
using namespace std;
int main(int argc,char** argv) try {
    if(argc!=3)throw runtime_error("usage: ranks GATES_FILE OUTPUT");
    constexpr int n=12288;
    vector<uint16_t> matrix(n*4096);
    vector<double> norms(n);
    vector<uint16_t> order(n);
    ofstream output(argv[2],ios::binary);
    auto start=chrono::steady_clock::now();
    ifstream f(argv[1],ios::binary);
    for(int l=12;l<=33;l+=3){
        if(!f.read((char*)matrix.data(),matrix.size()*2))
            throw runtime_error("missing or malformed weight file");
        for(int p=0;p<2;p++){
            for(int i=0;i<n;i++){
                double sum=0;
                for(int j=0;j<2048;j++){
                    uint32_t bits=uint32_t(matrix[4096*i+p*2048+j])<<16;
                    float a; memcpy(&a,&bits,4);
                    sum+=double(a)*a;
                }
                if(!isfinite(sum))throw runtime_error("nonfinite weight");
                norms[i]=sum;
            }
            iota(order.begin(),order.end(),0);
            stable_sort(order.begin(),order.end(),[&](int a,int b){return norms[a]<norms[b];});
            output.write((char*)order.data(),n*2);
        }
    }
    if(f.peek()!=EOF)throw runtime_error("trailing bytes in backing");
    output.close();
    if(!output)throw runtime_error("cannot write rank table");
    cerr<<"Rank generation including file reads, ms "<<chrono::duration<double,milli>(chrono::steady_clock::now()-start).count()<<'\n';
    return 0;
} catch(const exception& e){cerr<<e.what()<<'\n';return 1;}
