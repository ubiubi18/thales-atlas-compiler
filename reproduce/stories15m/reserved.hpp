#pragma once
#include "matrix.hpp"
// Priority vocabulary. The 12-bit token row holds both halves of a protected
// embedding. The remaining tokens start at row zero with 8- and 4-bit residuals.
struct Priority : Matrix {
    Direct head;
    vector<uint16_t> direct;
    vector<Word> ids;
    Floats middle,tail;
    static constexpr int K=4096;
    Priority()=default;
    Priority(const float* table,istream& input,bool residual) {
        vector<pair<pair<int,double>,int>> order;
        for(int i=0;i<V;i++){
            int count;if(!(input>>count) || count<0)throw runtime_error("invalid training counts");
            double d=0;
            for(int j=0;j<D;j++){double x=table[i*D+j]-table[j];d+=x*x;}
            if(i)order.push_back({{-count,-d},i});
        }
        sort(order.begin(),order.end());
        vector<int> rank(V);
        head.append(table,true);
        for(int j=1;j<K;j++){
            int i=order[j-1].second;
            rank[i]=fold(j,12);head.append(table+i*D,true);
        }
        auto old=head;
        for(int j=0;j<K;j++){
            int dest=fold(j,12);
            copy_n(old.q.data()+D*j,D,head.q.data()+D*dest);head.scale[dest]=old.scale[j];
        }
        if(!residual) {direct.assign(rank.begin(),rank.end());return;}
        vector<int> extra;
        vector<Fields> code(V);
        for(int i=0;i<V;i++){
            code[i][0]=code[i][3]=rank[i];
            double d=0;
            for(int j=0;j<D;j++){double x=table[i*D+j]-table[j];d+=x*x;}
            if(!rank[i] && d>=1.e-8)extra.push_back(i);
        }
        Floats x;Row common;head.input(0,common);
        for(int i:extra)for(int j=0;j<D;j++)x.push_back(table[i*D+j]-common[j]);
        vector<unsigned> ix(2*extra.size());mt19937 gen(33);
        for(int j=1;j<=2;j++){
            int k=1<<Width[j];auto& weights=j==1?middle:tail;
            BookStage book(x,k-1,ix,gen);weights.resize(k*M);
            for(int a=1;a<k;a++)copy_n(&book.centers[(a-1)*M],M,&weights[fold(a,Width[j])*M]);
            for(size_t a=0;a<ix.size();a++)code[extra[a/2]][j+3*(a%2)]=fold(ix[a]+1,Width[j]);
        }
        for(auto& f:code)ids.push_back(join(f));
    }
    void input(int i,Row& x)const override {
        if(ids.empty()){head.input(direct[i],x);return;}
        auto a=split(ids[i]);head.input(a[0],x);
        for(int h=0;h<2;h++)for(int j=0;j<M;j++)
            x[h*M+j]+=middle[a[3*h+1]*M+j]+tail[a[3*h+2]*M+j];
    }
    void output(const Row& x,Scores& z)const override {
        float core[K];head.multiply(x,core);
        if(ids.empty()){for(int i=0;i<V;i++)z[i]=core[direct[i]];return;}
        float b[2][256],c[2][16];
        for(int h=0;h<2;h++){
            mv(middle.data(),&x[h*M],b[h],256,M);mv(tail.data(),&x[h*M],c[h],16,M);
        }
        for(int i=0;i<V;i++){
            auto a=split(ids[i]);
            z[i]=core[a[0]]+b[0][a[1]]+c[0][a[2]]+b[1][a[4]]+c[1][a[5]];
        }
    }
    size_t bytes()const override {
        return head.bytes()+2*direct.size()+sizeof(Word)*ids.size()+4*(middle.size()+tail.size());
    }
};
