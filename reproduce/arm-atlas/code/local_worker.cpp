// Private length-framed pipe for local.py. No prompt or continuation is written to disk.
#include "local.hpp"
#ifdef ATLAS_AU2
#include "au2_runtime.hpp"
#elif defined(ATLAS_AU_HEAD)
#include "au_head.hpp"
#endif

int main(int argc, char** argv) try {
#ifdef ATLAS_AU2
    check((argc==3 || (argc==4 && string(argv[3])=="reuse")) && string(argv[1])=="cache2",
          "use local.py with --mode cache2");
    string threads=argv[2];
    check(threads=="2" || threads=="3" || threads=="4","invalid CPU thread count");
    string mode=argv[1];
    local::Engine engine(true);
    int active_count=0;
#else
    check(argc==2,"use local.py");
    string mode=argv[1];
#ifdef ATLAS_AU_HEAD
    check(mode=="cache" || mode=="cache-fixed","use the standard worker for other modes");
#else
    check(mode=="stock" || mode=="shared" || mode=="prefix","unknown mode");
#endif
    local::Engine engine(mode=="cache");
#endif
    cout << setprecision(10);
    int count;
    while (cin>>count) {
        check(count>=1 && count<=local::max_requests,"request count");
        vector<local::Request> req(count);
        for (auto& item:req) {
            int length;
            check(bool(cin>>item.limit>>length) && length>=1 && length<=16384,"request length");
            check(cin.get()=='\n',"request framing");
            item.text.resize(length);
            check(bool(cin.read(item.text.data(),length)) && cin.get()=='\n',"short request");
        }
        try {
#ifdef ATLAS_AU2
            if (active_count!=count) {
                au2::configure(engine,stoi(threads),count);
                active_count=count;
            }
#elif defined(ATLAS_AU_HEAD)
            // Use the layouts selected on both hosts. Shorter groups use the
            // same 4, 2 and 1 input tails as the full-model measurements.
            atlas_set_head(count==1 ? au::apply<1> : count==8 ? au::apply<8> : au::apply<4,true>);
#endif
            auto run=engine.run(req,mode!="stock",mode=="prefix",{},false,argc==4);
            cout<<"OK "<<run.input<<' '<<run.evaluated<<' '<<run.prefix<<' '
                <<run.first_ms<<' '<<run.total_ms<<'\n';
            for (const auto& result:run.results) {
                string piece=engine.text(result);
                cout<<result.ids.size()<<' '<<result.stopped<<' '<<piece.size()<<'\n';
                cout.write(piece.data(),piece.size());
            }
        } catch (const invalid_argument& e) {
            cout<<"ERR "<<e.what()<<'\n';
        }
        cout.flush();
        check(bool(cout),"closed response pipe");
    }
#ifdef ATLAS_AU_HEAD
    atlas_set_head(nullptr);
#endif
    check(cin.eof(),"invalid input stream");
} catch (const exception& e) {
    cerr<<e.what()<<endl;
    return 1;
}
