#include "model.hpp"
#include <unordered_map>
// Retain every distinct pair of FP32 scale and Q8 row, regardless of FP32 distance.
int main(int argc,char** argv)try {
    require(argc==3,"exact_table stories15M.bin table.dat");
    ifstream f(argv[1],ios::binary);f.seekg(28);
    vector<float> scales;vector<int8_t> codes;vector<uint16_t> ids;
    unordered_map<string,uint16_t> index;
    for(int i=0;i<V;i++){
        Row x;read_exact(f,x.data(),D);
        float peak=0;for(auto a:x)peak=max(peak,abs(a));
        float s=max(peak/127,1e-12f);
        array<int8_t,D> q;for(int j=0;j<D;j++)q[j]=int8_t(roundf(x[j]/s));
        string key((const char*)&s,sizeof(s));key.append((const char*)q.data(),D);
        auto [it,inserted]=index.emplace(key,scales.size());
        ids.push_back(it->second);
        if(inserted){scales.push_back(s);codes.insert(codes.end(),q.begin(),q.end());}
    }
    require(index.size()==R,"wrong number of exact rows");
    ofstream out(argv[2],ios::binary);
    dump(out,scales.data(),scales.size());dump(out,codes.data(),codes.size());dump(out,ids.data(),ids.size());
    return 0;
}catch(const exception& e){cerr<<e.what()<<endl;return 1;}
