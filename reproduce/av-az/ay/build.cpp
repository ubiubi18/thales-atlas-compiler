// SPDX-License-Identifier: MIT
// Build all heads once on Apple Silicon using the published stories15M converter.
#include "../../stories15m/reserved.hpp"

template<class A> void emit(ostream& f,const A& a) {
    if(!f.write(reinterpret_cast<const char*>(a.data()),a.size()*sizeof(a[0])))
        throw runtime_error("write error");
}
void save(const string& name,int kind,const Direct& matrix,const vector<uint16_t>& map,
          const Priority* fields=nullptr,const vector<uint8_t>* mask=nullptr) {
    ofstream f(name+".head",ios::binary);
    uint32_t rows=uint32_t(matrix.scale.size());
    f.write("AYHEAD01",8);
    emit(f,array<uint32_t,4>{unsigned(kind),rows,D,unsigned(map.size())});
    emit(f,matrix.q);emit(f,matrix.scale);emit(f,map);
    if(fields) {
        emit(f,fields->ids);emit(f,fields->middle);emit(f,fields->tail);
    }
    if(mask) {
        emit(f,*mask);
        array<float,80> mean{};
        for(int i=0;i<80;i++) {
            double total=0.;
            for(unsigned r=0;r<rows;r++)total+=double(matrix.scale[r])*matrix.q[r*D+i];
            mean[i]=float(total/rows);
        }
        emit(f,mean);
    }
    cout<<name<<','<<rows<<','<<f.tellp()<<'\n';
}

int main() try {
    ifstream in("original.bin",ios::binary);
    array<int,7> shape;
    in.read(reinterpret_cast<char*>(shape.data()),sizeof(shape));
    if(!in || shape!=array<int,7>{D,768,6,6,6,V,256})throw runtime_error("model");
    Floats weights(V*D);
    if(!in.read(reinterpret_cast<char*>(weights.data()),sizeof(float)*weights.size()))
        throw runtime_error("truncated source");
    const auto* w=weights.data();
    cout<<"method,rows,head_bytes\n";
    Direct full(w,true,false),shared(w,true,true);
    if(shared.scale.size()!=15063)throw runtime_error("unexpected row count");
    save("full",0,full,{});
    save("shared",1,shared,shared.lookup);
    ifstream a("counts.txt"),b("counts.txt");
    Priority anchors(w,a,false),six(w,b,true);
    save("anchor",3,anchors.head,anchors.direct);
    save("six",4,six.head,{},&six);
    vector<uint8_t> protect(shared.scale.size());
    for(int n:{512,4096}) {
        Direct short_head;
        vector<uint16_t> ids;
        for(int i=0;i<V;i++) {
            unsigned rank=fold(anchors.direct[i],12);
            if((rank==0 && i!=0) || rank>=unsigned(n))continue;
            ids.push_back(uint16_t(i));
            short_head.append(w+i*D,true);
            if(n==512)protect[shared.lookup[i]]=1;
        }
        if(int(ids.size())!=n)throw runtime_error("shortlist count");
        save("short"+to_string(n),2,short_head,ids);
    }
    if(accumulate(protect.begin(),protect.end(),0)!=512)throw runtime_error("shared priorities");
    save("gated",5,shared,shared.lookup,nullptr,&protect);
} catch(const exception& e){cerr<<e.what()<<'\n';return 1;}
