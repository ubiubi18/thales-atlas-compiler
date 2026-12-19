#include "batch_common.hpp"
int main(int argc,char** argv)try{
    bool quick=argc==2&&string(argv[1])=="--check";
    bool native32=argc==2&&string(argv[1])=="--default32";
#ifdef __APPLE__
    if(!native32){
        auto reg=ggml_backend_reg_by_name("BLAS");
        check(reg!=nullptr,"no BLAS registration");
        ggml_backend_unload(reg);
        check(!ggml_backend_reg_by_name("BLAS"),"BLAS is still registered");
    }
#endif
    Model q("compact.gguf",nullptr,nullptr,32);
    llama_set_n_threads(q.ctx,2,2);
    check(llama_n_threads(q.ctx)==2&&llama_n_threads_batch(q.ctx)==2,"thread count");
    Batch z;z.clear();
    int prefix=0;
    for(int i=0;i<32;i++){
        auto p=q.tokens("Room "+to_string(i+10));
        if(!i)prefix=p.size();
        check(int(p.size())==prefix,"length");
        for(int j=0;j<prefix;j++)z.add(i,j,p[j],j==prefix-1);
    }
    check(!llama_decode(q.ctx,z.batch),"prefill");llama_synchronize(q.ctx);
    const vector<int> steps=q.tokens(" is still warm");
    check(steps.size()==3,"teacher tokens");
    const char* names[]={"stock","direct","solo","shared"};
    Chunk choices[]={nullptr,dispatch<1>,dispatch<2>,dispatch<3>};
    vector<float> expected(size_t(32)*q.nv*steps.size());
    cout<<"batch,round,position,mode,steps,decode_ms,tokens_per_s,checked_logits,checked_ids,hook_chunks,shared_tiles\n"<<setprecision(10);
    for(int b:{1,2,4,8,16,32}){
        if(native32&&b!=32)continue;
        vector<int> refids;
        vector<long> hit(4),wide(4);
        for(int r=-1;r<(quick?0:4);r++)for(int j=0;j<4;j++){
            const int order[]={0,1,3,2};
            int mode=r<0?j:(r+order[j])%4;
            verify=r==-1;
            chunks=0;shared=0;
            atlas_set_chunk(choices[mode]);
            for(int i=0;i<b;i++)
                check(llama_memory_seq_rm(llama_get_memory(q.ctx),i,prefix,-1),"reset");
            vector<int> ids;ids.reserve(steps.size()*b);
            double elapsed=0;
            for(int step=0;step<int(steps.size());step++){
                z.clear();for(int i=0;i<b;i++)z.add(i,prefix+step,steps[step],true);
                auto begin=Clock::now();
                check(!llama_decode(q.ctx,z.batch),"decode");
                for(int i=0;i<b;i++){
                    auto* a=llama_get_logits_ith(q.ctx,i);check(a,"logits");
                    ids.push_back(q.top(a));
                }
                elapsed+=ms(begin);
                if(verify)for(int i=0;i<b;i++){
                    auto* a=llama_get_logits_ith(q.ctx,i);
                    auto* ref=expected.data()+size_t(step*b+i)*q.nv;
                    if(!mode){
                        check(all_of(a,a+q.nv,[](float x){return isfinite(x);}),"nonfinite output");
                        memcpy(ref,a,q.nv*4);
                    }else if(memcmp(ref,a,q.nv*4)){
                        cerr<<"mismatch at "<<b<<" "<<mode<<" "<<step<<" "<<i<<endl;
                        throw runtime_error("logit comparison");
                    }
                }
            }
            if(verify){
                if(!mode)refids=ids;
                hit[mode]=chunks.load();wide[mode]=shared.load();
                if(native32)check(!hit[mode],"unexpected CPU hook");
                else {
                    check(!mode||hit[mode]>0,"unused hook");
                    if(mode==3&&b>=2)check(wide[mode]>0,"no shared tile");
                }
            }
            check(ids==refids,"changed IDs");
            cout<<b<<','<<r<<','<<j<<','<<names[mode]<<','<<steps.size()<<','<<elapsed<<','<<1000*ids.size()/elapsed
                <<','<<(verify?ids.size()*q.nv:0)<<','<<ids.size()<<','<<hit[mode]<<','<<wide[mode]<<endl;
        }
    }
    atlas_set_chunk(nullptr);
}catch(const exception& e){cerr<<e.what()<<endl;return 1;}
