// PLAINTEXT model of the SIMD bitonic top-K pipeline (simd_topk/multicloud.py) on Letter Recognition and ISOLET.
// Nothing here is encrypted. Same key (dist*NG + global index, scale S=(B+1)*NG/0.9), layer schedule, f3^28 comparator,
// coordinator full sort and one-hot ArgMax as simd_topk/. Written in C++ so it can run on Windows beside a WSL experiment.
//   g++ -O3 -march=native -ffp-contract=off -static -o sim_newdata.exe exp/sim_newdata.cpp
//   sim_newdata exact <data_dir> <rep> <threads>
//   sim_newdata pipe  <data_dir> <rep> <threads> <M> <Kout> <sigma> <maxq>    sigma<0: exact comparator (self-check)
// rep: letter | isoletQ (features rounded to 0..Q) | pcaDxQ (PCA fitted on the database) | rpDxQ (public random projection)
// Split: letter first 16000 / last 4000 (UCI convention); ISOLET isolet1+2+3+4 / isolet5 (official).
// Noise model as simd_topk/sim_noise.py "real": N(0,sigma) every 4th f3 (random offset) and on D/labels every 9 layers.
#include <windows.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
using namespace std;
typedef long long ll; typedef vector<double> V; typedef vector<float> F;
const int IT=28,C=26,KS[]={1,3,5,7,11},NK=5;

struct Data{int n=0,m=0,f=0;vector<F> X,Q;vector<int> y,yq;double B=0;bool integer=true;string note;};
void readcsv(const string&p,bool letter,vector<F>&X,vector<int>&y){
  ifstream in(p);if(!in){printf("cannot open %s\n",p.c_str());exit(1);}string s;
  while(getline(in,s)){if(s.find(',')==string::npos)continue;F r;stringstream ss(s);string t;int lab=-1;bool first=true;
    while(getline(ss,t,',')){if(letter&&first){lab=t[0]-'A';first=false;}else r.push_back(stof(t));}
    if(!letter){lab=(int)lround(r.back())-1;r.pop_back();}
    if(lab<0||lab>=C){printf("bad label\n");exit(1);}X.push_back(r);y.push_back(lab);}}
double d2(const F&a,const F&b){float s=0;for(size_t i=0;i<a.size();i++){float d=a[i]-b[i];s+=d*d;}return s;}
template<class Fn>void par(int n,int T,Fn fn){vector<thread> t;for(int k=0;k<T;k++)t.emplace_back([=,&fn]{for(int i=k;i<n;i+=T)fn(i,k);});for(auto&x:t)x.join();}

void project(Data&D,int d,int q,bool pca,int T){
  int f=D.f;vector<double> mu(f,0);if(pca){for(auto&r:D.X)for(int j=0;j<f;j++)mu[j]+=r[j];for(auto&v:mu)v/=D.n;}
  mt19937_64 g(0);normal_distribution<double> N;vector<V> W(d,V(f));for(auto&w:W)for(auto&v:w)v=N(g);
  auto orth=[&]{for(int i=0;i<d;i++){for(int rep=0;rep<2;rep++)for(int k=0;k<i;k++){double s=0;for(int j=0;j<f;j++)s+=W[i][j]*W[k][j];for(int j=0;j<f;j++)W[i][j]-=s*W[k][j];}
    double s=0;for(double v:W[i])s+=v*v;s=sqrt(s);for(auto&v:W[i])v/=s;}};orth();
  if(pca){vector<V> Cv(f,V(f,0));par(f,T,[&](int a,int){for(auto&r:D.X){double u=r[a]-mu[a];for(int b=0;b<f;b++)Cv[a][b]+=u*(r[b]-mu[b]);}});
    for(int it=0;it<60;it++){vector<V> Z(d,V(f,0));par(d,T,[&](int i,int){for(int a=0;a<f;a++)for(int b=0;b<f;b++)Z[i][a]+=Cv[a][b]*W[i][b];});W=Z;orth();}}
  auto ap=[&](vector<F>&A){for(auto&r:A){F o(d);for(int i=0;i<d;i++){double s=0;for(int j=0;j<f;j++)s+=W[i][j]*(r[j]-mu[j]);o[i]=(float)s;}r=o;}};ap(D.X);ap(D.Q);
  F lo(d,1e9f),hi(d,-1e9f);for(auto&r:D.X)for(int i=0;i<d;i++){lo[i]=min(lo[i],r[i]);hi[i]=max(hi[i],r[i]);}
  float w=0;for(int i=0;i<d;i++)w=max(w,hi[i]-lo[i]);float c=q/w;                       // ONE scale for all components keeps distances
  D.B=0;for(int i=0;i<d;i++){double l=lround((hi[i]-lo[i])*c);D.B+=l*l;}ll clip=0;
  auto qz=[&](vector<F>&A){for(auto&r:A)for(int i=0;i<d;i++){float t=(float)lround((r[i]-lo[i])*c),mx=(float)lround((hi[i]-lo[i])*c);if(t<0||t>mx)clip++;r[i]=min(max(t,0.f),mx);}};qz(D.X);qz(D.Q);
  D.f=d;D.note=" clipped_query_values="+to_string(clip)+" of "+to_string((ll)D.m*d);}

Data load(const string&dir,const string&rep,int T){Data D;
  if(rep=="letter"){vector<F> A;vector<int> y;readcsv(dir+"/letter/raw/letter-recognition.data",true,A,y);
    D.X.assign(A.begin(),A.begin()+16000);D.Q.assign(A.begin()+16000,A.end());D.y.assign(y.begin(),y.begin()+16000);D.yq.assign(y.begin()+16000,y.end());D.f=16;D.B=16*225;
    for(auto&r:A)for(float v:r)if(v<0||v>15||v!=floor(v)){printf("range\n");exit(1);}}
  else{readcsv(dir+"/isolet/raw/isolet1+2+3+4.data",false,D.X,D.y);readcsv(dir+"/isolet/raw/isolet5.data",false,D.Q,D.yq);D.f=D.X[0].size();}
  D.n=D.X.size();D.m=D.Q.size();for(auto*A:{&D.X,&D.Q})for(auto&r:*A)if((int)r.size()!=D.f){printf("ragged\n");exit(1);}
  if(rep=="isoletraw")D.integer=false;
  else if(rep.rfind("isolet",0)==0){int q=stoi(rep.substr(6));D.B=(double)D.f*q*q;for(auto*A:{&D.X,&D.Q})for(auto&r:*A)for(auto&v:r){if(v<-1||v>1){printf("range\n");exit(1);}v=(float)lround((v+1)/2*q);}}
  else if(rep!="letter"){bool p=rep[0]=='p';string s=rep.substr(p?3:2);size_t x=s.find('x');project(D,stoi(s.substr(0,x)),stoi(s.substr(x+1)),p,T);}
  return D;}

struct L{int h;vector<int> lo;vector<char> up;};
vector<L> schedule(int N,int K){vector<L> R;for(int s=2;s<=K;s*=2)for(int h=s/2;h;h/=2){L l;l.h=h;for(int i=0;i<N;i++)if((i/h)%2==0){bool u=(i/K)%2==0;if(((i%K)/s)%2)u=!u;l.lo.push_back(i);l.up.push_back(u);}R.push_back(l);}
  int g=1,q=N/K;while(q>1){L l;l.h=g*K;for(int p=0;p<q/2;p++)for(int i=0;i<K;i++){l.lo.push_back(2*p*g*K+i);l.up.push_back(1);}R.push_back(l);q/=2;g*=2;
    if(q>1)for(int h=K/2;h;h/=2){L e;e.h=h;for(int p=0;p<q;p++)for(int i=0;i<K;i++)if((i/h)%2==0){e.lo.push_back(p*g*K+i);e.up.push_back(p%2==0);}R.push_back(e);}}return R;}
vector<L> fullsort(int n){vector<L> R;for(int s=2;s<=n;s*=2)for(int h=s/2;h;h/=2){L l;l.h=h;for(int i=0;i<n;i++)if((i/h)%2==0){l.lo.push_back(i);l.up.push_back((i/s)%2==0);}R.push_back(l);}return R;}
struct Rng{mt19937_64 g;normal_distribution<double> N;double operator()(){return N(g);}};
double f3(double x){double y=x*x;return x*(35+y*(-35+y*(21-5*y)))/16;}
double sgn(double x,double sig,Rng&r,int it=IT){if(sig<0)return x>0?1:x<0?-1:0;int off=sig>0?r.g()%4:0;
  for(int i=0;i<it;i++){double a=fabs(x);if(a>1-1e-15&&a<1+1e-9)return x>0?1:-1;if(sig>0&&a<1e-5&&(i+off)%4==0)x+=sig*r();x=f3(x);}return x;}
void run(vector<L>&S,V&D,vector<double>&Y,double sig,Rng&r){int n=0;for(auto&l:S){n++;
  if(sig>0&&n>1&&n%9==1){for(auto&v:D)v+=sig*r();for(auto&v:Y)v+=sig*r();}
  for(size_t t=0;t<l.lo.size();t++){int i=l.lo[t],j=i+l.h;double df=D[i]-D[j],s=sgn(df,sig,r),w=(1+(l.up[t]?s:-s))/2;if(w==0)continue;D[i]-=w*df;D[j]+=w*df;
    double*a=&Y[i*C],*b=&Y[j*C];for(int c=0;c<C;c++){double e=w*(a[c]-b[c]);a[c]-=e;b[c]+=e;}}}}
int p2(int n){int p=1;while(p<n)p*=2;return p;}
int voteit(int k){double x=0.5/(k+1);int t=0;while(1-x>1e-12){x=f3(x);t++;}return t;}
int argmax(const V&v){return max_element(v.begin(),v.end())-v.begin();}
string ci(int h,int n){double p=(double)h/n,z=1.96,c=(p+z*z/2/n)/(1+z*z/n),w=z*sqrt(p*(1-p)/n+z*z/4/n/n)/(1+z*z/n);char b[80];sprintf(b,"%.2f%% [%.2f,%.2f]",100*p,100*(c-w),100*min(1.0,c+w));return b;}

int main(int ac,char**av){SetPriorityClass(GetCurrentProcess(),IDLE_PRIORITY_CLASS);setvbuf(stdout,0,_IONBF,0);
  if(ac<5)return 1;string mode=av[1],dir=av[2],rep=av[3];int T=atoi(av[4]);auto t0=chrono::steady_clock::now();
  Data D=load(dir,rep,T);int n=D.n,NG=p2(n);double S=(D.B+1)*NG/0.9;
  auto dist=[&](int qi){V d(n);for(int i=0;i<n;i++)d[i]=d2(D.X[i],D.Q[qi]);return d;};
  auto order=[&](const V&d,int k){vector<int> o(n);iota(o.begin(),o.end(),0);partial_sort(o.begin(),o.begin()+k,o.end(),[&](int a,int b){return d[a]<d[b]||(d[a]==d[b]&&a<b);});o.resize(k);return o;};
  auto vote=[&](const vector<int>&o,int k){V v(C,0);for(int i=0;i<k;i++)v[D.y[o[i]]]++;return v;};
  if(mode=="exact"){vector<vector<int>> ok(T,vector<int>(NK)),tie=ok,close=ok;V mx(T,0);
    par(D.m,T,[&](int q,int t){V d=dist(q);mx[t]=max(mx[t],*max_element(d.begin(),d.end()));auto o=order(d,12);
      for(int a=0;a<NK;a++){int k=KS[a];V v=vote(o,k);ok[t][a]+=argmax(v)==D.yq[q];tie[t][a]+=d[o[k-1]]==d[o[k]];sort(v.rbegin(),v.rend());close[t][a]+=v[0]-v[1]<=1;}});
    printf("%s n=%d q=%d f=%d B=%.0f maxdist=%.0f gap=%.2e%s\n",rep.c_str(),n,D.m,D.f,D.B,*max_element(mx.begin(),mx.end()),D.integer?1/S:0.,D.note.c_str());
    for(int a=0;a<NK;a++){int o=0,ti=0,cl=0;for(int t=0;t<T;t++)o+=ok[t][a],ti+=tie[t][a],cl+=close[t][a];printf("  k=%-2d accuracy %s  rank k/k+1 tie %.1f%%  vote margin<=1 %.1f%%\n",KS[a],ci(o,D.m).c_str(),100.*ti/D.m,100.*cl/D.m);}
  }else{int M=atoi(av[5]),K=atoi(av[6]);double sig=atof(av[7]);int m=min(D.m,atoi(av[8]));
    vector<int> pm(n);iota(pm.begin(),pm.end(),0);mt19937 g(0);shuffle(pm.begin(),pm.end(),g);int N=p2((n+M-1)/M),nc=p2(M*K);auto sc=schedule(N,K),cs=fullsort(nc);
    vector<vector<int>> P(M);for(int i=0;i<n;i++)P[i%M].push_back(pm[i]);for(auto&p:P)sort(p.begin(),p.end());
    // per thread, per k: label agreement, accuracy, exact accuracy, top-k ids equal; cloud top-K sets ok; max one-hot error
    vector<vector<int>> ag(T,vector<int>(NK)),ac2=ag,ex=ag,tk=ag;vector<int> cok(T,0);V oh(T,0);
    par(m,T,[&](int q,int t){Rng r;r.g.seed(q);V d=dist(q),CD(nc,0.95);V CY(nc*C,0.);auto o=order(d,12);
      for(int c=0;c<M;c++){V X(N);V Y(N*C,0.);int sz=P[c].size();vector<ll> key(N);for(int i=0;i<N;i++){if(i<sz){key[i]=(ll)d[P[c][i]]*NG+P[c][i];Y[i*C+D.y[P[c][i]]]=1;}else key[i]=(ll)D.B*NG+(NG-1-(i-sz)%NG);X[i]=key[i]/S;}
        run(sc,X,Y,sig,r);vector<ll> a(K);for(int i=0;i<K;i++)a[i]=llround(X[i]*S);sort(a.begin(),a.end());partial_sort(key.begin(),key.begin()+K,key.end());cok[t]+=equal(a.begin(),a.end(),key.begin());
        copy(X.begin(),X.begin()+K,CD.begin()+c*K);copy(Y.begin(),Y.begin()+K*C,CY.begin()+c*K*C);}
      run(cs,CD,CY,sig,r);
      for(int a=0;a<NK;a++){int k=KS[a];if(k>K)continue;V v(C,0),e(C,1);for(int i=0;i<k;i++)for(int c=0;c<C;c++)v[c]+=CY[i*C+c];int it=voteit(k);
        for(int c=0;c<C;c++)for(int s=1;s<C;s++){int b=(c+s)%C;e[c]*=0.5+0.5*sgn((v[c]-v[b]+(c+s<C?0.5:-0.5))/(k+1),sig<0?-1:0,r,it);}
        int p=argmax(e),x=argmax(vote(o,k));for(int c=0;c<C;c++)oh[t]=max(oh[t],fabs(e[c]-(c==p)));ag[t][a]+=p==x;ac2[t][a]+=p==D.yq[q];ex[t][a]+=x==D.yq[q];
        bool same=true;for(int i=0;i<k;i++)same&=llround(CD[i]*S)==(ll)d[o[i]]*NG+o[i];tk[t][a]+=same;}});
    auto sum=[&](vector<vector<int>>&v,int a){int s=0;for(auto&r:v)s+=r[a];return s;};
    printf("%s M=%d K_out=%d sigma=%g queries=%d cloudN=%d layers=%d coord n=%d layers=%d gap=%.2e\n  cloud top-K sets correct %d/%d  max one-hot error %.1e\n",rep.c_str(),M,K,sig,m,N,(int)sc.size(),nc,(int)cs.size(),1/S,accumulate(cok.begin(),cok.end(),0),M*m,*max_element(oh.begin(),oh.end()));
    for(int a=0;a<NK;a++)if(KS[a]<=K)printf("  k=%-2d label=exact kNN %d/%d  top-k ids %d/%d  accuracy %.2f%% (exact %.2f%%)\n",KS[a],sum(ag,a),m,sum(tk,a),m,100.*sum(ac2,a)/m,100.*sum(ex,a)/m);}
  fprintf(stderr,"%.1fs\n",chrono::duration<double>(chrono::steady_clock::now()-t0).count());}
