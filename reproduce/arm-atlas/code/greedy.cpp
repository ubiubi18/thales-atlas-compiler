#include "batch_common.hpp"
int main()try{
    constexpr int batch=4,budget=16;
    Model q("compact.gguf",nullptr,nullptr,batch);
    llama_set_n_threads(q.ctx,2,2);
    check(llama_n_threads(q.ctx)==2&&llama_n_threads_batch(q.ctx)==2,"thread count");
    array<vector<int>,batch> prompts={
        q.tokens("When the old lighthouse keeper opened the door, he saw"),
        q.tokens("The most important difference between weather and climate is"),
        q.tokens("To make a simple vegetable soup, first wash the"),
        q.tokens("In the middle of a forest, a little fox found")};
    const char* names[]={"stock","solo","shared"};
    Chunk choices[]={nullptr,dispatch<2>,dispatch<3>};
    vector<float> expected(size_t(batch)*budget*q.nv);
    vector<int> refids;array<int,3> order={0,1,2};
    cout<<"round,position,mode,prompt_ids,first_ms,decode_ms,total_ms,tokens_per_s,ids,checked_logits,shared_tiles\n"<<setprecision(10);
    Batch z;int r=-1;array<long,3> counts{};
    do{
        for(int p=0;p<3;p++){
            int mode=order[p];
            verify=r==-1;chunks=0;shared=0;
            atlas_set_chunk(nullptr);
            llama_memory_clear(llama_get_memory(q.ctx),false);
            z.clear();array<int,batch> index{};
            for(int i=0;i<batch;i++){
                for(int pos=0;pos<int(prompts[i].size());pos++){
                    z.add(i,pos,prompts[i][pos],pos+1==int(prompts[i].size()));
                }
                index[i]=z.batch.n_tokens-1;
            }
            int nt=z.batch.n_tokens;
            vector<int> ids;ids.reserve(batch*budget);
            auto begin=Clock::now();double first=0;
            for(int step=0;step<budget;step++){
                if(step){
                    z.clear();
                    for(int i=0;i<batch;i++){
                        z.add(i,int(prompts[i].size())+step-1,ids[(step-1)*batch+i],true);index[i]=i;
                    }
                }
                check(!llama_decode(q.ctx,z.batch),"greedy");
                for(int i=0;i<batch;i++){
                    auto* a=llama_get_logits_ith(q.ctx,index[i]);check(a,"logits");
                    int id=q.top(a);
                    check(!llama_vocab_is_eog(q.v,id),"early EOS");
                    ids.push_back(id);
                    if(verify){
                        auto* ref=expected.data()+size_t(step*batch+i)*q.nv;
                        if(!mode){
                            check(all_of(a,a+q.nv,[](float x){return isfinite(x);}),"nonfinite output");
                            memcpy(ref,a,q.nv*4);
                        }else check(!memcmp(a,ref,q.nv*4),"free-running logits mismatch");
                    }
                }
                if(!step){first=ms(begin);atlas_set_chunk(choices[mode]);}
            }
            double total=ms(begin),dec=total-first;
            if(verify){
                if(!mode)refids=ids;
                counts[mode]=shared.load();
                check(!mode||chunks>0,"inactive hook");
                check(mode!=2||shared>0,"no batched calls");
            }
            check(ids==refids,"changed IDs");
            cout<<r<<','<<p<<','<<names[mode]<<','<<nt<<','<<first<<','<<dec<<','<<total<<','
                <<1000.*batch*(budget-1)/dec<<','<<ids.size()<<','<<(verify?ids.size()*q.nv:0)<<','<<counts[mode]<<endl;
        }
        if(r>=0&&!next_permutation(order.begin(),order.end()))break;
        r++;
    }while(true);
    atlas_set_chunk(nullptr);
}catch(const exception& e){cerr<<e.what()<<endl;return 1;}
