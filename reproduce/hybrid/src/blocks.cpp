// Position-specific dictionaries: a dot product is only reusable at the same input coordinates.
#include "table.hpp"
struct Count { long long distinct=0,bytes=0,repeated=0,slots=0; };
template<int N> struct Key {
    array<uint8_t,N> x;
    bool operator==(const Key& k)const{return x==k.x;}
};
template<int N> struct Hash {
    size_t operator()(const Key<N>& k)const {
        return hash<string_view>{}(string_view((const char*)k.x.data(),N));
    }
};
template<int N> void test(const Table& a, const string& name){
    using K=Key<N>;
    unordered_map<K,int,Hash<N>> ids;
    ids.reserve(a.rows);
    for(int plane:{8,4}){
        Count c;
        long long remainder=0;
        for(int pos=0;pos<a.width;pos+=N){
            int len=min(N,a.width-pos);ids.clear();
            for(int i=0;i<a.rows;i++){
                K k{};memcpy(k.x.data(),a.row(i)+pos,len);
                if(plane==4)for(auto& u:k.x)u>>=4;
                auto it=ids.try_emplace(k,int(ids.size())).first;
                // The dictionary row is compared under full key equality, including hash collisions.
                assert(it->first==k);
            }
            int u=ids.size(),bits=u<=1?0:32-__builtin_clz(unsigned(u-1));
            c.slots++;c.distinct+=u;c.repeated+=a.rows-u;
            c.bytes+=4+(1LL*u*len*plane+7)/8+(1LL*a.rows*bits+7)/8;
            remainder+=1LL*a.rows*len*(8-plane)/8;
        }
        auto dense=1LL*a.rows*(a.width+4);
        auto total=c.bytes+remainder+4LL*a.rows+24;
        cout<<name<<','<<N<<','<<plane<<','<<c.slots<<','<<c.distinct<<','<<c.repeated<<','
            <<100.*c.repeated/(c.distinct+c.repeated)<<','<<dense<<','<<total<<','<<100.*(1.-double(total)/dense)<<endl;
    }
}
int main(int argc,char** argv){
    if(argc!=7)return 1;
    Table a(argv[2],stol(argv[3]),stoi(argv[4]),stoi(argv[5]),argv[6]);
    cout<<setprecision(9);
    string name=argv[1];
    test<4>(a,name);test<8>(a,name);test<12>(a,name);test<16>(a,name);test<32>(a,name);
}
