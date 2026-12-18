#include "control.hpp"
// Compare reloaded model rows and output scores to the full per-row Q8 table.
int main(int argc,char** argv)try{
    require(argc==2,"exact_check original.bin");
    FullVocab base(argv[1]);
    for(string tag:{"A","B"}){
        Model m("models/"+tag+"-Exact.tac");
        for(int i=0;i<V;i++){
            int id=m.vocab.ids[i];
            require(memcmp(&base.scales[i],&m.vocab.scales[id],4)==0,"scale mismatch");
            require(memcmp(&base.codes[i*D],&m.vocab.codes[id*D],D)==0,"Q8 mismatch");
        }
        Row x;Scores a,b;
        for(int i=0;i<32;i++){
            for(int j=0;j<D;j++)x[j]=cosf((i*D+j)*.043123f);
            base.output(x,a);m.vocab.output(x,b);
            require(memcmp(a.data(),b.data(),V*4)==0,"logit mismatch");
        }
        cout<<tag<<" 32000/32000 rows and scales identical. 32 full output probes bitwise identical.\n";
    }
    return 0;
}catch(const exception& e){cerr<<e.what()<<endl;return 1;}
