#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>
#include <omp.h>
using namespace std;
constexpr double LO=-1.8,HI=1.8,DX=.02,BETA=16.;
constexpr int J=180,B=45,G=181,R=20;
struct RNG{mt19937_64 r;normal_distribution<double> norm{0.,1.};RNG(uint64_t s):r(s){}double u(){return generate_canonical<double,53>(r);}double n(){return norm(r);}int pick(int n){return min(n-1,int(u()*n));}};
struct P{double x,y,fx,fy;int j,anc;};
inline int bin(double x,int n){return max(0,min(n-1,int((x-LO)*n/(HI-LO))));}
inline double reflect(double x){if(x<LO||x>HI){double a=fmod(x-LO,2*(HI-LO));if(a<0)a+=2*(HI-LO);return LO+min(a,2*(HI-LO)-a);}return x;}
inline void calc(P&q){double x=q.x,y=q.y,e=exp(-50*x*x),om=1+31*e;q.fx=2*x*(x*x-1)-3100*x*e*om*y*y;q.fy=om*om*y;q.j=bin(x,J);}
inline double fref(double x){double e=exp(-50*x*x);return 2*x*(x*x-1)-3100*x*e/(16*(1+31*e));}
inline double Fref(double x){return .5*(x*x-1)*(x*x-1)+log(1+31*exp(-50*x*x))/16;}
struct Arm{vector<P> q,tmp;array<double,J>C{},M{},bias{};long long replacements=0;Arm(int K):q(K),tmp(K){}};
int apply(Arm&a,const vector<int>&off,RNG&r){int K=a.q.size();vector<int>dead,extra;for(int i=0;i<K;i++){if(!off[i])dead.push_back(i);else for(int j=1;j<off[i];j++)extra.push_back(i);}if(dead.size()!=extra.size())throw runtime_error("bad offspring");if(dead.empty())return 0;shuffle(extra.begin(),extra.end(),r.r);a.tmp=a.q;for(size_t j=0;j<dead.size();j++)a.q[dead[j]]=a.tmp[extra[j]];return dead.size();}
// Original repository uniform-FR: reflected binned Gaussian KDE, centered log score, candidate/pool selection.
int bd(Arm&a,double strength,RNG&r,const array<double,2*R+1>&kern){int K=a.q.size();array<double,G>hist{},p{};for(auto&q:a.q){int j=max(0,min(G-1,int(nearbyint((q.x-LO)/DX))));hist[j]++;}for(int j=0;j<G;j++)for(int k=-R;k<=R;k++){int m=j+k;if(m<0)m=-m;if(m>=G)m=2*(G-1)-m;p[j]+=kern[k+R]*hist[m];}double z=0;for(int j=0;j<G;j++)z+=p[j]*(j==0||j==G-1?.5:1.);z*=DX;double kl=0;for(int j=0;j<G;j++){p[j]=max(1e-30,p[j]/z);kl+=p[j]*log(p[j]*(HI-LO))*(j==0||j==G-1?.5:1.);}kl*=DX;
vector<int>die,clo;for(int i=0;i<K;i++){double pos=(a.q[i].x-LO)/DX;int j=max(0,min(G-2,int(floor(pos))));double v=p[j]+(pos-j)*(p[j+1]-p[j]);double score=clamp(log(max(v,1e-30)*(HI-LO))-kl,-3.,3.);if(r.u() < -expm1(-strength*abs(score))){if(score>0)die.push_back(i);else if(score<0)clo.push_back(i);}}
int cap=int(.08*K);if(int(die.size()+clo.size())>cap){int nd=nearbyint(double(cap)*die.size()/(die.size()+clo.size()));int nc=min(int(clo.size()),cap-nd);shuffle(die.begin(),die.end(),r.r);shuffle(clo.begin(),clo.end(),r.r);die.resize(min(nd,int(die.size())));clo.resize(nc);}if(die.empty()&&clo.empty())return 0;vector<int>off(K,1),pool;for(int j:die)off[j]=0;for(int j:clo)off[j]++;for(int i=0;i<K;i++)for(int j=0;j<off[i];j++)pool.push_back(i);if(int(pool.size())>K){shuffle(pool.begin(),pool.end(),r.r);pool.resize(K);}else if(int(pool.size())<K){vector<int>surv;for(int i=0;i<K;i++)if(off[i])surv.push_back(i);while(int(pool.size())<K)pool.push_back(surv[r.pick(surv.size())]);}fill(off.begin(),off.end(),0);for(int j:pool)off[j]++;return apply(a,off,r);}
// Exact histogram FR followed by grouped systematic resampling.
int smc(Arm&a,double strength,RNG&r){int K=a.q.size();array<int,B>h{};array<double,B>factor{};vector<int>order(K),off(K,0);for(auto&q:a.q)h[bin(q.x,B)]++;double theta=-expm1(-strength),sum=0;for(int j=0;j<B;j++)if(h[j]){factor[j]=exp(-theta*log(double(h[j])));sum+=h[j]*factor[j];}iota(order.begin(),order.end(),0);shuffle(order.begin(),order.end(),r.r);array<int,B>start{};for(int j=1;j<B;j++)start[j]=start[j-1]+h[j-1];auto cur=start;vector<int>sorted(K);for(int i:order)sorted[cur[bin(a.q[i].x,B)]++]=i;double U=r.u(),cdf=0;int placed=0;for(int j=0;j<K;j++){int i=sorted[j];cdf+=K*factor[bin(a.q[i].x,B)]/sum;if(j==K-1)cdf=K;while(placed<K&&U+placed<cdf){off[i]++;placed++;}}return apply(a,off,r);}
struct Metrics{double ef,em,ex,ess,pr;};
Metrics metrics(Arm&a){array<double,J+1>F{};for(int j=0;j<J;j++)F[j+1]=F[j]+DX*a.bias[j];double e=0,e2=0,m2=0;constexpr int NQ=3000;for(int i=0;i<NQ;i++){double x=-1.5+3.*(i+.5)/NQ;int j=bin(x,J);double f=F[j]+(x-(LO+j*DX))*a.bias[j]-Fref(x);e+=f;e2+=f*f;double d=a.bias[j]-fref(x);m2+=d*d;}array<int,B>hh{};vector<int>anc(a.q.size());int right=0;for(auto&q:a.q){hh[bin(q.x,B)]++;anc[q.anc]++;right+=q.x>.5;}double v=0,ss=0;int K=a.q.size();for(int n:hh){double d=double(n)*B/K-1.;v+=d*d;}for(int n:anc)ss+=double(n)*n;return{sqrt(max(0.,e2/NQ-pow(e/NQ,2))),sqrt(m2/NQ),sqrt(v/B)/(HI-LO),K/ss,double(right)/K};}
void run(int seed,int K,double dt,double T,string dir){int nsteps=llround(T/dt),fr_every=llround(.004/dt),save_every=llround(.1/dt);double amp=sqrt(2*dt/BETA);RNG init(1000+seed),noise(200000+seed),fr1(300000+seed),fr2(400000+seed);vector<Arm>A;for(int a=0;a<3;a++)A.emplace_back(K);for(int i=0;i<K;i++){P q{};q.x=reflect(-1+.05*init.n());double om=1+31*exp(-50*q.x*q.x);q.y=init.n()/(4*om);q.anc=i;calc(q);for(auto&a:A)a.q[i]=q;}array<double,2*R+1>kern{};for(int k=-R;k<=R;k++)kern[k+R]=exp(-.5*pow(k*DX/.1,2));vector<double>zx(K),zy(K);ofstream o(dir+"/seed_"+to_string(seed)+".csv");o<<setprecision(12)<<"seed,method,t,eF,eMean,eMarg,ancestor_ess_fraction,right_fraction,replacements\n";auto save=[&](int step){for(int i=0;i<3;i++){auto m=metrics(A[i]);o<<seed<<','<<i<<','<<step*dt<<','<<m.ef<<','<<m.em<<','<<m.ex<<','<<m.ess<<','<<m.pr<<','<<A[i].replacements<<'\n';}o.flush();};save(0);
for(int step=1;step<=nsteps;step++){for(int i=0;i<K;i++){zx[i]=noise.n()*amp;zy[i]=noise.n()*amp;}for(auto&a:A){for(int i=0;i<K;i++){auto&q=a.q[i];q.x=reflect(q.x+(-q.fx+a.bias[q.j])*dt+zx[i]);q.y+=-q.fy*dt+zy[i];calc(q);a.C[q.j]+=1;a.M[q.j]+=q.fx;}for(int j=0;j<J;j++)a.bias[j]=a.M[j]/(a.C[j]+1.);}if(step%fr_every==0){double t=step*dt,strength=1.5*(-expm1(-t/4.))*fr_every*dt;A[1].replacements+=bd(A[1],strength,fr1,kern);A[2].replacements+=smc(A[2],strength,fr2);}if(step%save_every==0||step==nsteps)save(step);}for(auto&a:A)for(auto&q:a.q)if(!isfinite(q.x)||!isfinite(q.y))throw runtime_error("nonfinite");
#pragma omp critical
{cerr<<"finished seed "<<seed<<"\n";}}
int main(int argc,char**argv){int K=stoi(argv[1]);double dt=stod(argv[2]),T=stod(argv[3]);int ns=stoi(argv[4]),seed0=stoi(argv[5]);string dir=argv[6];
#pragma omp parallel for schedule(dynamic) num_threads(4)
for(int i=0;i<ns;i++)run(seed0+i,K,dt,T,dir);}
