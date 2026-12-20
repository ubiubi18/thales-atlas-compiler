// SPDX-License-Identifier: MIT
// Compare compact and full predictor readers on a small frozen native input panel.
#include "compact.hpp"
using namespace bc;
int main() try {
    auto m=std::make_unique<Network>("cache/tied");
    auto wide=std::make_unique<Draft>("draft.bin");
    auto plain=std::make_unique<Small>("compact/plain.q4");
    auto small=std::make_unique<Small>("compact/corrected.q4");
    Index index("learned.u16");
    PackedIndex packed("learned.u16");
    Scores scratch;
    std::ifstream input("examples.bin",std::ios::binary);
    std::ofstream out("compact-check.bin",std::ios::binary);
    for(int i=0;i<16;i++) {
        State state;
        int token;
        input.read(reinterpret_cast<char*>(&state),sizeof(state));
        input.read(reinterpret_cast<char*>(&token),sizeof(token));
        input.seekg(sizeof(Vec)+3*(sizeof(int)+2*sizeof(float)),std::ios::cur);
        require(bool(input),"short input");
        for(const Small* reader:{static_cast<Small*>(nullptr),plain.get(),small.get()}) {
            Vec y;
            if(reader)reader->query(m->vocab,state,token,y);
            else wide->query(m->vocab,state,token,y);
            auto g=choose(m->vocab,y,&packed,scratch);
            auto ref=choose(m->vocab,y,&index,scratch);
            require(g.id==ref.id && g.first==ref.first && g.second==ref.second,"packed index mismatch");
            out.write(reinterpret_cast<const char*>(y.data()),sizeof(y));
            out.write(reinterpret_cast<const char*>(&g.id),sizeof(int));
            out.write(reinterpret_cast<const char*>(&g.first),sizeof(float));
            out.write(reinterpret_cast<const char*>(&g.second),sizeof(float));
        }
    }
    out.flush();
    require(input.peek()==EOF && out,"example stream length or write error");
} catch(const std::exception&){return 1;}
