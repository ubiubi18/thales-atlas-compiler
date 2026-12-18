// Build the same compact direct-address table used by the earlier SharedQ8 run.
#include "model.hpp"
int main(int argc,char** argv)try{
    require(argc==3,"table stories15M.bin table.dat");
    ifstream f(argv[1],ios::binary);f.seekg(28);
    vector<float> scales;vector<int8_t> codes;vector<uint16_t> ids;
    Row first;
    for(int i=0;i<V;i++){
        Row x;read_exact(f,x.data(),D);
        if(!i)first=x;
        double squared=0;
        float peak=0;
        for(int j=0;j<D;j++){
            double d=double(x[j])-first[j];squared+=d*d;
            peak=max(peak,abs(x[j]));
        }
        if(i && squared<1e-8){ids.push_back(0);continue;}
        ids.push_back(scales.size());
        float s=max(peak/127,1e-12f);scales.push_back(s);
        for(float a:x)codes.push_back(int8_t(roundf(a/s)));
    }
    require(scales.size()==R,"wrong source model");
    ofstream out(argv[2],ios::binary);
    dump(out,scales.data(),scales.size());dump(out,codes.data(),codes.size());dump(out,ids.data(),ids.size());
    return 0;
}catch(const exception& e){cerr<<e.what()<<endl;return 1;}
