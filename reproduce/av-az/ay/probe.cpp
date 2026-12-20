// SPDX-License-Identifier: MIT
// Test whether distinct partial-score filters keep the best Q8 shared row.
#include "target.hpp"
#include "heads.hpp"
#include <iostream>

struct Counts {int rows=0,keep=0,protected_rows=0,protected_keep=0,truth_rows=0;};
int main() try {
    uint16_t panel[32][32];
    verify::read("probe.u16",panel);
    auto net=std::make_unique<tiny::Network>("draft.aw");
    draft::Head gated("gated"),shared("shared"),small("short512"),medium("short4096");
    std::cout<<"window,stratum,stage,positions,rows_considered,survivors,kept_best,"
               "protected_survivors,protected_best,protected_truth,short512_best,short4096_best\n";
    for(int i=0;i<32;i++) {
        Counts counts[6]{};
        int s512=0,s4096=0;
        for(int p=0;p<32;p++) {
            auto h=net->body(p?panel[i][p-1]:1,p);
            int best=shared.top(h);
            s512+=std::binary_search(small.map.begin(),small.map.end(),best);
            s4096+=std::binary_search(medium.map.begin(),medium.map.end(),best);
            draft::Query a;
            draft::Head::encode(h,a);
            auto cut=gated.thresholds(a);
            unsigned best_row=shared.map[best];
            tiny::require(panel[i][p]<tiny::V,"input ID");
            unsigned truth=shared.map[panel[i][p]];
            for(unsigned r=0;r<gated.n;r++) {
                int pass=gated.passes(r,a,cut);
                for(int s=0;s<=5;s++) {
                    int keep=pass>=s,safe=keep || gated.protect[r];
                    counts[s].rows+=keep;
                    counts[s].keep+=keep && r==best_row;
                    counts[s].protected_rows+=safe;
                    counts[s].protected_keep+=safe && r==best_row;
                    counts[s].truth_rows+=safe && r==truth;
                }
            }
        }
        for(int s=0;s<=5;s++) {
            auto& c=counts[s];
            std::cout<<i<<','<<(i%2?"rare":"common")<<','<<s<<",32,"<<gated.n*32<<','
                     <<c.rows<<','<<c.keep<<','<<c.protected_rows<<','<<c.protected_keep<<','
                     <<c.truth_rows<<','<<s512<<','<<s4096<<'\n';
        }
    }
} catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
