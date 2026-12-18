#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <string>
#include <unordered_set>
#include <vector>
using namespace std;
struct Table {
    size_t rows,width;
    vector<float> x;
    const float* at(size_t i)const{return x.data()+width*i;}
    explicit Table(size_t n,size_t d):rows(n),width(d),x(n*d){}
    void load(string file,size_t offset,string type){
        ifstream f(file,ios::binary);f.seekg(offset);
        if(type=="F32")f.read((char*)x.data(),x.size()*4);
        else{
            array<uint16_t,4096> tmp;
            if(width>tmp.size() || (type!="F16" && type!="BF16"))throw runtime_error("shape or dtype");
            for(size_t i=0;i<rows;i++){
                f.read((char*)tmp.data(),width*2);
                for(size_t j=0;j<width;j++){
                    if(type=="BF16"){uint32_t t=uint32_t(tmp[j])<<16;memcpy(&x[i*width+j],&t,4);}
                    else {__fp16 h;memcpy(&h,&tmp[j],2);x[i*width+j]=h;}
                }
            }
        }
        if(!f)throw runtime_error("read failed");
        for(float a:x)if(!isfinite(a))throw runtime_error("nonfinite weight");
    }
    bool within(size_t i,size_t j,double epsilon)const{
        const float* a=at(i);const float* b=at(j);
        double total=0;
        for(size_t k=0;k<width;k++){
            double t=double(a[k])-b[k];total+=t*t;
            if(total>=epsilon*epsilon)return false;
        }
        return true;
    }
    // A unit-norm projection bounds the search interval. Every candidate retained
    // by this filter is checked on all coordinates until its L2 bound fails.
    size_t greedy(double epsilon)const{
        multimap<double,int> kept;
        for(size_t i=0;i<rows;i++){
            auto a=at(i);
            double key=(double(a[0])+a[1]-a[2]+a[3])*.5;
            bool matched=false;
            for(auto it=kept.lower_bound(key-epsilon-1e-10);it!=kept.end() && it->first<=key+epsilon+1e-10;it++){
                if(within(i,it->second,epsilon)){matched=true;break;}
            }
            if(!matched)kept.emplace(key,i);
        }
        return rows-kept.size();
    }
    void report(){
        vector<double> norms;
        size_t near=0,zeros=0;
        unordered_set<string_view> exact;
        unordered_set<string> q8;
        double nearest=INFINITY;
        for(size_t i=0;i<rows;i++){
            auto a=at(i);double norm=0,d=0;float peak=0;
            for(size_t j=0;j<width;j++){
                double v=a[j],diff=v-at(0)[j];
                d+=diff*diff;norm+=v*v;peak=max(peak,abs(a[j]));
            }
            if(i)nearest=min(nearest,sqrt(d));
            near+=d<1.e-8;zeros+=norm==0;norms.push_back(sqrt(norm));
            exact.emplace((const char*)a,width*4);
            float scale=max(peak/127,1e-12f);string key((const char*)&scale,4);key.resize(width+4);
            for(size_t j=0;j<width;j++)key[j+4]=char(int8_t(roundf(a[j]/scale)));
            q8.insert(std::move(key));
        }
        sort(norms.begin(),norms.end());
        double norm=norms[rows/2];size_t saved=greedy(.0001);
        cout<<setprecision(10)<<rows<<','<<width<<','<<near<<','<<rows-exact.size()<<','<<saved<<','<<rows-q8.size()<<','<<zeros<<','<<norm<<','<<nearest<<','<<100.*saved/rows<<'\n';
    }
};
int main(int argc,char** argv)try{
    if(argc!=6)throw runtime_error("rows file offset rows width dtype");
    Table t(stoul(argv[3]),stoul(argv[4]));t.load(argv[1],stoul(argv[2]),argv[5]);t.report();
    return 0;
}catch(const exception& e){cerr<<e.what()<<endl;return 1;}
