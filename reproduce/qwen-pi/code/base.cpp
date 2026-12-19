#include "model.hpp"
int main(int argc,char** argv)try{
    check(argc==2,"base MODEL");auto data=examples("test.tsv",32);
    cout<<setprecision(10);
    auto t=Clock::now(); Model q(argv[1]);
    cout<<"load\t"<<filesystem::file_size(argv[1])<<'\t'<<ms(t)<<'\t'<<mem("VmHWM")<<endl;
    q.prompt("1+1=");cout<<"warm\t"<<ms(t)<<'\t'<<mem("VmHWM")<<endl;
    for(int r=0;r<3;r++)q.generate(r);
    q.score(data,[](int){});
    cout<<"end\t"<<mem("VmRSS")<<'\t'<<mem("VmHWM")<<endl;
}catch(const exception& e){cerr<<e.what()<<endl;return 1;}
