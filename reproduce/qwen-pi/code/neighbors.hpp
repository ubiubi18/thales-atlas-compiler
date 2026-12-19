#pragma once
#include "swap.hpp"
#include <tuple>
// A and B are the two half-block energies. Use a common center for circles
// of diameter A+B. In that coordinate frame x^2 + h^2 = (A+B)^2 / 4.
struct Point{double x,y;};
double distance2d(Point a,Point b){return hypot(a.x-b.x,a.y-b.y);}
double overlap(double a,double b,double d){
    const double pi=acos(-1.0);
    if(d>=a+b)return 0;
    if(d<=abs(a-b))return min(a*a,b*b)/max(a*a,b*b);
    auto angle=[](double x){return acos(clamp(x,-1.,1.));};
    double lens=a*a*angle((d*d+a*a-b*b)/(2*d*a))
               +b*b*angle((d*d+b*b-a*a)/(2*d*b))
               -0.5*sqrt(max(0.,(-d+a+b)*(d+a-b)*(d-a+b)*(d+a+b)));
    return lens/(pi*(a*a+b*b)-lens);
}
vector<Pair> neighbors(const array<double,48>& left,const array<double,48>& right,string method){
    const bool circles=method=="thales"||method=="lens";
    const bool intersections=method=="lens"||method=="cart-lens";
    check(circles||intersections||method=="cartesian","method");
    array<Point,48> p;array<double,48> radius;
    for(int i=0;i<48;i++){
        double a=left[i],b=right[i];
        Point th={(a-b)/2,sqrt(a*b)};
        check(abs(hypot(th.x,th.y)-(a+b)/2)<1e-10*(a+b),"circle");
        p[i]=circles?th:Point{a,b};
    }
    for(int i=0;i<48;i++){
        vector<double> ds;
        for(int j=0;j<48;j++)if(i!=j)ds.push_back(distance2d(p[i],p[j]));
        sort(ds.begin(),ds.end());radius[i]=ds[5];check(radius[i]>0,"coincident centers");
    }
    vector<tuple<double,int,int>> score;
    for(int i=0;i<48;i++)for(int j=i+1;j<48;j++){
        double d=distance2d(p[i],p[j]);
        score.emplace_back(intersections?-overlap(radius[i],radius[j],d):d,i,j);
    }
    sort(score.begin(),score.end());vector<Pair> pairs;
    for(int k=0;k<24;k++)pairs.push_back({uint8_t(get<1>(score[k])),uint8_t(get<2>(score[k]))});
    return pairs;
}
