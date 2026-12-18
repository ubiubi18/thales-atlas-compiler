// The ordinary prefixes never use a merged token. Compare all of them after BOS.
#include "control.hpp"
void normalizeScores(Scores& z){
    float peak=*max_element(z.begin(),z.end());
    double sum=0;
    for(float& x:z){x=expf(x-peak);sum+=x;}
    for(float& x:z)x/=sum;
}
int main(int argc,char** argv)try{
    require(argc==2,"probe stories15M.bin");
    FullVocab full(argv[1]);
    cout<<"method,merged_ids,different_input_vectors,distinct_full_top_choices,changed_choices,mean_total_variation,max_total_variation,max_input_l2\n";
    for(string name:{"A-Q8","B-Q4"}){
        Model m("models/"+name+".tac");
        Scores original,merged;
        m.forward(m.vocab,1,0,merged);
        m.forward(m.vocab,0,1,merged);
        normalizeScores(merged);
        int expected=max_element(merged.begin(),merged.end())-merged.begin();
        m.forward(full,1,0,original);
        int n=0,changed=0,different=0;
        vector<bool> choices(V);
        double total=0,maxTV=0,maxL2=0;
        Row ref;m.vocab.input(0,ref);
        for(int id=0;id<V;id++)if(!m.vocab.ids[id]){
            Row x;full.input(id,x);double l2=0;
            for(int j=0;j<D;j++){double e=x[j]-ref[j];l2+=e*e;}
            different+=(l2>0);maxL2=max(maxL2,sqrt(l2));
            // Reuse only the fixed start marker at t=0. Overwrite t=1 on every call.
            m.forward(full,id,1,original);normalizeScores(original);
            int top=max_element(original.begin(),original.end())-original.begin();
            choices[top]=true;changed+=(top!=expected);
            double diff=0;
            for(int j=0;j<V;j++)diff+=abs(original[j]-merged[j]);
            total+=diff*.5;maxTV=max(maxTV,diff*.5);n++;
        }
        require(n==16938,"group membership mismatch");
        cout<<name<<','<<n<<','<<different<<','<<count(choices.begin(),choices.end(),true)<<','<<changed<<','<<setprecision(10)<<total/n<<','<<maxTV<<','<<maxL2<<endl;
    }
    return 0;
}catch(const exception& e){cerr<<e.what()<<endl;return 1;}
