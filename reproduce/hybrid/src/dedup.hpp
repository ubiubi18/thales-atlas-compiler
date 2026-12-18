#pragma once
#include "codec.hpp"
Dictionary deduplicate(const Table& a){
    Dictionary d{};d.rows=a.rows;d.width=a.width;
    unordered_map<string_view,unsigned> code;
    unordered_map<uint64_t,unsigned> entries;
    for(int i=0;i<a.rows;i++){
        auto [p,fresh]=code.emplace(string_view((const char*)a.row(i),a.width),code.size());
        if(fresh)d.codes.insert(d.codes.end(),a.row(i),a.row(i)+a.width);
        uint32_t bits;memcpy(&bits,&a.scale[i],4);
        auto [it,first]=entries.emplace((uint64_t(bits)<<32)|p->second,entries.size());
        if(first){d.scales.push_back(a.scale[i]);d.codeId.push_back(p->second);}
        d.rowId.push_back(it->second);
    }
    if(d.scales.size()==unsigned(a.rows))d.rowId.clear();
    if(code.size()==d.scales.size())d.codeId.clear();
    d.verify(a);return d;
}
