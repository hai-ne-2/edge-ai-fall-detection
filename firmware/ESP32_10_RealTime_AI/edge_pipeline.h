#pragma once
#include <stdint.h>
#include <math.h>
#include <string.h>
#include <float.h>
namespace edge {
constexpr int N=200, C=6, STRIDE=100, F=34;
constexpr float MEAN[C]={-0.00024324192781932652f, -0.69407778978347778f, -0.13711214065551758f, -1.098396897315979f, 2.417724609375f, -0.36872255802154541f};
constexpr float STD[C]={0.40921273827552795f, 0.58557569980621338f, 0.48819351196289062f, 40.259048461914062f, 33.132724761962891f, 26.47172737121582f};
// Same float32 subtraction and division as M2 Python preprocessing.
inline void normalize(const float physical[C], float z[C]) {
  for(int c=0;c<C;c++) { float d=physical[c]-MEAN[c]; z[c]=d/STD[c]; }
}
struct Ring {
  float data[N][C]={}; unsigned next=0, filled=0, since=0;
  void reset(){next=filled=since=0;}
  bool push(const float z[C]) {
    memcpy(data[next],z,sizeof(data[0])); next=(next+1)%N;
    if(filled<N) { if(++filled==N) {since=0;return true;} return false; }
    if(++since==STRIDE){since=0;return true;} return false;
  }
  void snapshot(float x[N][C]) const {
    for(int i=0;i<N;i++) memcpy(x[i],data[(next+i)%N],sizeof(data[0]));
  }
};
// Source: feature_engineering.py: float64 accumulation, population std, float32 output.
inline bool features(const float x[N][C], float f[F]) {
  double mag[2][N], means[C]={};
  for(int i=0;i<N;i++) for(int c=0;c<C;c++) {if(!isfinite(x[i][c])) return false; means[c]+=(double)x[i][c];}
  for(int c=0;c<C;c++) {
    double mu=means[c]/N, var=0, lo=DBL_MAX, hi=-DBL_MAX;
    for(int i=0;i<N;i++){double v=x[i][c], d=v-mu; var+=d*d; if(v<lo)lo=v; if(v>hi)hi=v;}
    f[4*c]=(float)mu; f[4*c+1]=(float)sqrt(var/N); f[4*c+2]=(float)lo; f[4*c+3]=(float)hi;
  }
  for(int g=0;g<2;g++) {
    double sum=0, mx=0, dsum=0, dmax=0; int b=g*3;
    for(int i=0;i<N;i++) {
      double a=x[i][b], y=x[i][b+1], z=x[i][b+2];
      double r=sqrt(a*a+y*y+z*z); mag[g][i]=r;sum+=r;if(r>mx)mx=r;
      if(i){double da=a-x[i-1][b], dy=y-x[i-1][b+1], dz=z-x[i-1][b+2];
        double rate=sqrt(da*da+dy*dy+dz*dz)/0.005; dsum+=rate;if(rate>dmax)dmax=rate;}
    }
    double mu=sum/N, var=0;for(int i=0;i<N;i++){double d=mag[g][i]-mu;var+=d*d;}
    int k=24+g*3; f[k]=(float)mu;f[k+1]=(float)sqrt(var/N);f[k+2]=(float)mx;
    f[30+g*2]=(float)(dsum/(N-1));f[31+g*2]=(float)dmax;
  }
  for(int j=0;j<F;j++) if(!isfinite(f[j]))return false;
  return true;
}
inline void testPhysical(int i,float p[C]) {
  for(int c=0;c<C;c++) {int k=(i*(c+3)+17*c)%97-48; p[c]=(float)k/(c<3?32.0f:2.0f);}
  p[1]-=1.0f;
}
} // namespace edge
