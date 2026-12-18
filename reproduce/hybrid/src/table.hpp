#pragma once
#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <numeric>
#include <string>
#include <unordered_map>
#include <vector>
#include <iomanip>
#include <stdexcept>
using namespace std;
struct Table {
    int rows,width;
    vector<int8_t> q;
    vector<float> scale;
    Table(string path,long offset,int count,int dim,string type):rows(count),width(dim),q(rows*width),scale(rows){
        ifstream file(path,ios::binary);
        file.seekg(offset);
        vector<uint16_t> buf(width);
        vector<float> x(width);
        for(int i=0;i<rows;i++){
            if(type=="F32")file.read((char*)x.data(),width*4);
            else if(type=="BF16"){
                file.read((char*)buf.data(),width*2);
                for(int j=0;j<width;j++){uint32_t t=uint32_t(buf[j])<<16;memcpy(&x[j],&t,4);}
            }else throw runtime_error("invalid element type");
            if(!file)throw runtime_error("missing or truncated tensor");
            float peak=0;for(float v:x)peak=max(peak,abs(v));
            scale[i]=max(peak/127,1e-12f);
            for(int j=0;j<width;j++)q[i*width+j]=int8_t(roundf(x[j]/scale[i]));
        }
    }
    const int8_t* row(int i)const{return q.data()+i*width;}
};
