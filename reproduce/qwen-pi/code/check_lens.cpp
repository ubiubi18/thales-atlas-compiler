#include "candidates.hpp"
int main()try{
    Model q("mix.gguf");int total=0;
    for(int l=0;l<3;l++){
        Gate g(q,l);
        auto a=candidates(g,l,"lens"),b=candidates(g,l,"cart-lens");
        int identical=0,common=0;
        for(int i=0;i<24;i++){
            identical+=(a[i].a==b[i].a&&a[i].b==b[i].b);
            for(auto p:b)common+=(p.a==a[i].a&&p.b==a[i].b);
        }
        total+=common;
        cout<<"comparison\t"<<layers[l]<<'\t'<<identical<<'\t'<<common<<endl;
    }
    cout<<"common\t"<<total<<endl;
    return 0;
}catch(const exception& e){cerr<<e.what()<<endl;return 1;}
