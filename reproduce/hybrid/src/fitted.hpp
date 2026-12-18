#pragma once
#include "model.hpp"
// Start at the fixed circle directions. Each update minimizes squared
// distance to the chosen rays with the previous projected radii fixed.
inline void fit_rays(vector<float>& w,Atlas& d,float& cx,float& cy){
    double u=0,v=0;
    for(size_t i=0;i<w.size();i+=2){u+=w[i];v+=w[i+1];}
    cx=2*u/w.size();cy=2*v/w.size();
    for(size_t i=0;i<w.size();i+=2){w[i]-=cx;w[i+1]-=cy;}
    for(int pass=0;pass<6;pass++){
        double x[16]={},y[16]={};
        for(size_t i=0;i<w.size();i+=2){
            float a=w[i],b=w[i+1],best=0;
            int k=0;
            for(int j=0;j<16;j++){
                float dot=d.x[j]*a+d.y[j]*b;
                if(dot>best){best=dot;k=j;}
            }
            x[k]+=a*best;y[k]+=b*best;
        }
        for(int j=0;j<16;j++){
            double r=hypot(x[j],y[j]);
            if(r>0){d.x[j]=x[j]/r;d.y[j]=y[j]/r;}
        }
    }
}
