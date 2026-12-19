#include "candidates.hpp"
struct Group{
    llama_batch b=llama_batch_init(256,0,1);
    int last[16],answer[16];
    Group(Model& q,const vector<Example>& data,int task){
        b.n_tokens=0;
        for(int i=0;i<16;++i){
            auto e=data[4*i+task];auto ids=q.tokens(e.text);
            answer[i]=q.digits[e.y];
            for(size_t t=0;t<ids.size();++t){
                int j=b.n_tokens++;check(j<256,"batch too long");
                b.token[j]=ids[t];b.pos[j]=t;b.n_seq_id[j]=1;b.seq_id[j][0]=i;
                b.logits[j]=(t+1==ids.size());last[i]=j;
            }
        }
    }
    ~Group(){llama_batch_free(b);}
    double loss(Model& q){
        llama_memory_clear(llama_get_memory(q.ctx),false);
        check(!llama_decode(q.ctx,b),"training decode");
        double s=0;
        for(int i=0;i<16;i++){
            float *z=llama_get_logits_ith(q.ctx,last[i]);check(z,"missing training logits");
            double sum=0;float best=*max_element(z,z+q.nv);
            for(int j=0;j<q.nv;j++)sum+=expf(z[j]-best);
            s+=log(sum)+best-z[answer[i]];
        }
        check(isfinite(s),"nonfinite training loss");return s/16;
    }
};
int main(int argc,char** argv)try{
    check(argc==5,"train MODEL METHOD DEPTH OUT");int depth=stoi(argv[3]);check(depth>=1&&depth<=3,"depth");
    auto data=examples("train.tsv",64);auto t=Clock::now();
    Model q(argv[1],nullptr,nullptr,16);Pack pack;
    vector<unique_ptr<Gate>> gates;
    array<vector<Pair>,3> proposals;
    for(int l=0;l<3;l++){
        gates.emplace_back(make_unique<Gate>(q,l));pack.gate_crc[l]=gates[l]->checksum;
        if(l<depth){
            proposals[l]=candidates(*gates[l],l,argv[2]);
            check(proposals[l].size()==24,"candidate count");
            for(auto p:proposals[l])cout<<"pair\t"<<layers[l]<<'\t'<<int(p.a)<<'\t'<<int(p.b)<<'\n';
        }
    }
    vector<char> buf(3*bytes);
    cout<<setprecision(10);
    for(int task=0;task<4;task++){
        Group group(q,data,task);
        double best=group.loss(q);
        for(int l=0;l<depth;l++){
            Gate& gate=*gates[l];char* out=buf.data()+bytes*l;
            double initial=best;
            for(auto p:proposals[l]){
                gate.copy(out,p);gate.g->data=out;
                double nll=group.loss(q);
                if(nll<best){best=nll;pack.pairs[l][task]=p;}
            }
            Pair p=pack.pairs[l][task];gate.copy(out,p);gate.g->data=out;
            check(abs(group.loss(q)-best)<1e-4,"selected score drift");
            cout<<"fit\t"<<task<<'\t'<<layers[l]<<'\t'<<int(p.a)<<'\t'<<int(p.b)<<'\t'
                <<initial<<'\t'<<best<<'\t'<<ms(t)<<endl;
        }
        for(auto& gate:gates)gate->reset();
    }
    pack.save(argv[4]);cout<<"end\t"<<ms(t)<<endl;
}catch(const exception& e){cerr<<e.what()<<endl;return 1;}
