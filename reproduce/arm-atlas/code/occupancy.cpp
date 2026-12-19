#include "common.hpp"
#include <bitset>
// Count only symbols that share the same two activation positions.
int main()try{
    Model q("compact.gguf");
    map<pair<int,int>,int> angles;
    array<int,256> index{};
    for(int i=0;i<256;i++){
        int a=iq_values[i&15],b=iq_values[i>>4];
        int k=gcd(abs(a),abs(b))*(a<0?-1:1);
        auto d=make_pair(a/k,b/k);
        if(!angles.count(d))angles[d]=angles.size();
        index[i]=angles[d];
    }
    check(angles.size()==241,"wrong codebook");
    cout<<"tensor,width,rows,pairs,diagonal,used_codes,used_directions,positions\n";
    int count=0;
    for(auto& rec:llama_internal_get_tensor_map(q.m)){
        auto* t=rec.second;
        if(t->type!=GGML_TYPE_IQ4_XS)continue;
        int n=t->ne[0],rows=t->ne[1];
        check(n%256==0&&t->nb[1]==size_t(n/256*136)&&ggml_is_contiguous(t)&&ggml_nrows(t)==rows,"layout");
        vector<bitset<256>> codes(n/2),directions(n/2);
        int64_t diagonal=0;
        for(int i=0;i<rows;i++){
            const auto* src=(const uint8_t*)t->data+i*t->nb[1];
            for(int j=0;j<n/2;j++){
                unsigned v=src[(j/128)*136+8+j%128];
                codes[j].set(v);directions[j].set(index[v]);diagonal+=((v&15)==(v>>4));
            }
        }
        int64_t used=0,distinct=0;
        for(int j=0;j<n/2;j++){
            used+=codes[j].count();distinct+=directions[j].count();
            check(codes[j].count()>=directions[j].count()&&codes[j].count()-directions[j].count()<=15,"unexpected collapse");
        }
        cout<<rec.first<<','<<n<<','<<rows<<','<<int64_t(n/2)*rows<<','<<diagonal<<','<<used<<','<<distinct<<','<<n/2<<'\n';
        count++;
    }
    check(count==179,"IQ4_XS coverage");
}catch(const exception& e){cerr<<e.what()<<endl;return 1;}
