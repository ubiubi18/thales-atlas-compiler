// Compare warm, compressed positions and fully packed tables.
#include "as2_storage.hpp"
namespace as2 {
void study(const string& dir,int seed,const vector<uint8_t>& input,bool generate) {
    array<unique_ptr<Compact>,6> models;
    for(int tag:{0,3}) {
        string base=dir+"/"+to_string(seed)+"-"+names[tag];
        for(int i=0;i<3;i++) models[tag+i]=make_unique<Compact>(base,tag,i);
        check_rows(*models[tag+2],models[tag]->model.net);
    }
    vector<float> out(input.size()*256);
    array<vector<float>,4> ref;
    constexpr int order[]={0,1,11,2,10,3,9,4,8,5,7,6};
    for(int r=-1;r<12;r++) for(int j=0;j<12;j++) {
        int k=r<0 ? j : (order[j]+r)%12;
        auto& q=*models[k/2];
        Path path=k%2 ? dynamic8 : lookup32;
        auto start=Clock::now();
        // For generation each 64-position stream has an eight-byte prompt.
        // Consume its first seven logits only as context, then feed back top-1.
        int token=0;
        for(size_t i=0;i<input.size();i++) {
            int t=i%64;
            if(!generate || t<8) token=input[i];
            auto p=out.data()+256*i;
            q.forward(token,t,p,path);
            if(generate && t>=7 && t<63) token=int(max_element(p,p+256)-p);
        }
        double ms=chrono::duration<double,milli>(Clock::now()-start).count();
        auto& control=ref[2*(q.tag==3)+k%2];
        if(r==-1 && !q.level) control=out;
        check(control.size()==out.size() && !memcmp(control.data(),out.data(),out.size()*sizeof(float)),
              "different packed logits");
        cout<<seed<<','<<r<<','<<j<<','<<names[q.tag]<<','<<paths[path]<<','<<storage[q.level]<<','
            <<file_size<<','<<q.bytes<<','<<input.size()<<','<<out.size()<<','<<ms<<'\n';
    }
    cout.flush();
}
} // namespace as2

int main(int argc,char** argv) try {
    using namespace as2;
    check(argc==2 || (argc==3 && string(argv[2])=="generate"),"as2_compact PRIVATE_FOLDER [generate]");
    string dir=argv[1];
    ifstream f(dir+"/validation.bin",ios::binary);
    auto input=read<uint8_t>(f,2048);
    check(f.peek()==EOF,"fixture length");
    cout<<setprecision(12)<<"seed,round,order,mode,path,storage,file_bytes,parameter_bytes,"
        "positions,checked_logits,elapsed_ms\n";
    for(int seed:{101,211,307,419,523}) study(dir,seed,input,argc==3);
} catch(const std::exception& e) {std::cerr<<e.what()<<std::endl;return 1; }
