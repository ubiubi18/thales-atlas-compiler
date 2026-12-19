// Private length-framed pipe for local.py. No prompt or continuation is written to disk.
#include "local.hpp"

int main(int argc, char** argv) try {
    check(argc==2,"use local.py");
    string mode=argv[1];
    check(mode=="stock" || mode=="shared" || mode=="prefix","unknown mode");
    local::Engine engine;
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
            auto run=engine.run(req,mode!="stock",mode=="prefix");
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
    check(cin.eof(),"invalid input stream");
} catch (const exception& e) {
    cerr<<e.what()<<endl;
    return 1;
}
