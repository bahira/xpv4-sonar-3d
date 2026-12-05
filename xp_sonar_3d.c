#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <immintrin.h>
#include <omp.h>

#define D_DIM 64
#define CHUNK_SZ 16
#define PAGE_CHUNKS 16
#define PAGE_SZ 256

static inline double now_ms(void){ struct timespec ts; clock_gettime(CLOCK_MONOTONIC,&ts); return ts.tv_sec*1000.0+ts.tv_nsec*1e-6; }
static inline uint64_t splitmix64(uint64_t *x){ uint64_t z=(*x+=0x9e3779b97f4a7c15ULL); z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL; z=(z^(z>>27))*0x94d049bb133111ebULL; return z^(z>>31); }
static inline float rand_uniform(uint64_t *s){ return (float)((splitmix64(s)>>40)*(1.0/16777216.0)); }
static inline float rand_normal(uint64_t *s){ float u1=rand_uniform(s); if(u1<1e-7f)u1=1e-7f; return sqrtf(-2.0f*logf(u1))*cosf(6.283185307f*rand_uniform(s)); }
static void *aligned_alloc64(size_t b){ void *p=NULL; if(posix_memalign(&p,64,b)!=0)return NULL; memset(p,0,b); return p; }
static inline int8_t clamp_i8(int v){ return v<-127?-127:(v>127?127:(int8_t)v); }

static inline float avx2_hsum_ps(__m256 v){
    __m128 lo=_mm256_castps256_ps128(v), hi=_mm256_extractf128_ps(v,1);
    lo=_mm_add_ps(lo,hi); __m128 shuf=_mm_movehdup_ps(lo), sums=_mm_add_ps(lo,shuf);
    shuf=_mm_movehl_ps(shuf,sums); return _mm_cvtss_f32(_mm_add_ss(sums,shuf));
}
static inline int32_t avx2_hsum_epi32(__m256i v){
    __m128i lo=_mm256_castsi256_si128(v), hi=_mm256_extracti128_si256(v,1);
    lo=_mm_add_epi32(lo,hi); lo=_mm_add_epi32(lo,_mm_shuffle_epi32(lo,_MM_SHUFFLE(1,0,3,2)));
    lo=_mm_add_epi32(lo,_mm_shuffle_epi32(lo,_MM_SHUFFLE(2,3,0,1))); return _mm_cvtsi128_si32(lo);
}
static inline float dot64_fp32(const float *a, const float *b){
    __m256 a0=_mm256_setzero_ps(), a1=_mm256_setzero_ps();
    for(int d=0;d<64;d+=16){
        a0=_mm256_fmadd_ps(_mm256_loadu_ps(a+d),_mm256_loadu_ps(b+d),a0);
        a1=_mm256_fmadd_ps(_mm256_loadu_ps(a+d+8),_mm256_loadu_ps(b+d+8),a1);
    }
    return avx2_hsum_ps(_mm256_add_ps(a0,a1));
}
static inline int32_t avx2_box_ub_dot(const __m256i q0,const __m256i q1,const __m256i q2,const __m256i q3,const __m256i n0,const __m256i n1,const int8_t *L,const int8_t *U){
    __m256i l0=_mm256_load_si256((const __m256i*)L), u0=_mm256_load_si256((const __m256i*)U), b0=_mm256_blendv_epi8(u0,l0,n0);
    __m256i l1=_mm256_load_si256((const __m256i*)(L+32)), u1=_mm256_load_si256((const __m256i*)(U+32)), b1=_mm256_blendv_epi8(u1,l1,n1);
    __m256i acc=_mm256_madd_epi16(q0,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(b0)));
    acc=_mm256_add_epi32(acc,_mm256_madd_epi16(q1,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(b0,1))));
    acc=_mm256_add_epi32(acc,_mm256_madd_epi16(q2,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(b1))));
    acc=_mm256_add_epi32(acc,_mm256_madd_epi16(q3,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(b1,1))));
    return avx2_hsum_epi32(acc);
}
static inline int32_t avx2_i8_dot(const __m256i q0,const __m256i q1,const __m256i q2,const __m256i q3,const int8_t *k){
    __m256i k0=_mm256_loadu_si256((const __m256i*)k), k1=_mm256_loadu_si256((const __m256i*)(k+32));
    __m256i acc=_mm256_madd_epi16(q0,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k0)));
    acc=_mm256_add_epi32(acc,_mm256_madd_epi16(q1,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k0,1))));
    acc=_mm256_add_epi32(acc,_mm256_madd_epi16(q2,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k1))));
    acc=_mm256_add_epi32(acc,_mm256_madd_epi16(q3,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k1,1))));
    return avx2_hsum_epi32(acc);
}
static inline __m128i avx2_i8_dot4(const __m256i q0,const __m256i q1,const __m256i q2,const __m256i q3,const int8_t *k){
    __m256i a0,a1,a2,a3;
    { __m256i k0=_mm256_load_si256((const __m256i*)(k)), k1=_mm256_load_si256((const __m256i*)(k+32));
      a0=_mm256_madd_epi16(q0,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k0)));
      a0=_mm256_add_epi32(a0,_mm256_madd_epi16(q1,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k0,1))));
      a0=_mm256_add_epi32(a0,_mm256_madd_epi16(q2,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k1))));
      a0=_mm256_add_epi32(a0,_mm256_madd_epi16(q3,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k1,1)))); }
    { __m256i k0=_mm256_load_si256((const __m256i*)(k+64)), k1=_mm256_load_si256((const __m256i*)(k+96));
      a1=_mm256_madd_epi16(q0,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k0)));
      a1=_mm256_add_epi32(a1,_mm256_madd_epi16(q1,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k0,1))));
      a1=_mm256_add_epi32(a1,_mm256_madd_epi16(q2,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k1))));
      a1=_mm256_add_epi32(a1,_mm256_madd_epi16(q3,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k1,1)))); }
    { __m256i k0=_mm256_load_si256((const __m256i*)(k+128)), k1=_mm256_load_si256((const __m256i*)(k+160));
      a2=_mm256_madd_epi16(q0,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k0)));
      a2=_mm256_add_epi32(a2,_mm256_madd_epi16(q1,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k0,1))));
      a2=_mm256_add_epi32(a2,_mm256_madd_epi16(q2,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k1))));
      a2=_mm256_add_epi32(a2,_mm256_madd_epi16(q3,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k1,1)))); }
    { __m256i k0=_mm256_load_si256((const __m256i*)(k+192)), k1=_mm256_load_si256((const __m256i*)(k+224));
      a3=_mm256_madd_epi16(q0,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k0)));
      a3=_mm256_add_epi32(a3,_mm256_madd_epi16(q1,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k0,1))));
      a3=_mm256_add_epi32(a3,_mm256_madd_epi16(q2,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k1))));
      a3=_mm256_add_epi32(a3,_mm256_madd_epi16(q3,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k1,1)))); }
    __m256i h01=_mm256_hadd_epi32(a0,a1), h23=_mm256_hadd_epi32(a2,a3), h=_mm256_hadd_epi32(h01,h23);
    return _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h,1));
}
static inline __m256 fast_exp256_ps(__m256 x){
    x=_mm256_max_ps(x,_mm256_set1_ps(-87.0f));
    const __m256 log2e=_mm256_set1_ps(1.44269504088896341f), c1=_mm256_set1_ps(0.693359375f), c2=_mm256_set1_ps(-2.12194440e-4f);
    __m256 fx=_mm256_round_ps(_mm256_mul_ps(x,log2e),_MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC);
    x=_mm256_fnmadd_ps(fx,c2,_mm256_fnmadd_ps(fx,c1,x));
    __m256 y=_mm256_set1_ps(1.9875691500E-4f);
    y=_mm256_fmadd_ps(y,x,_mm256_set1_ps(1.3981999507E-3f));
    y=_mm256_fmadd_ps(y,x,_mm256_set1_ps(8.3334519073E-3f));
    y=_mm256_fmadd_ps(y,x,_mm256_set1_ps(4.1665795894E-2f));
    y=_mm256_fmadd_ps(y,x,_mm256_set1_ps(1.6666665459E-1f));
    y=_mm256_fmadd_ps(y,x,_mm256_set1_ps(5.0000001201E-1f));
    y=_mm256_fmadd_ps(y,_mm256_mul_ps(x,x),x);
    y=_mm256_add_ps(y,_mm256_set1_ps(1.0f));
    __m256i emm0=_mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(fx),_mm256_set1_epi32(127)),23);
    return _mm256_mul_ps(y,_mm256_castsi256_ps(emm0));
}
static inline void avx2_accum_i8(float *acc,const int8_t *v,float sw_f){
    __m256 sw=_mm256_set1_ps(sw_f);
    for(int d=0;d<64;d+=16){
        __m128i vi=_mm_loadu_si128((const __m128i*)(v+d));
        _mm256_storeu_ps(acc+d,  _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(vi)),sw,_mm256_loadu_ps(acc+d)));
        _mm256_storeu_ps(acc+d+8,_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(vi,8))),sw,_mm256_loadu_ps(acc+d+8)));
    }
}
static inline void avx2_scale_accum_i8(float *acc,float al_f,const int8_t *v,float sw_f){
    __m256 al=_mm256_set1_ps(al_f), sw=_mm256_set1_ps(sw_f);
    for(int d=0;d<64;d+=16){
        __m128i vi=_mm_loadu_si128((const __m128i*)(v+d));
        _mm256_storeu_ps(acc+d,  _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(vi)),sw,_mm256_mul_ps(_mm256_loadu_ps(acc+d),al)));
        _mm256_storeu_ps(acc+d+8,_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(vi,8))),sw,_mm256_mul_ps(_mm256_loadu_ps(acc+d+8),al)));
    }
}

typedef struct { int16_t q_i16[D_DIM]; float qs, q_l2, q_l1_err; __m256i q0,q1,q2,q3,neg_lo,neg_hi; } PreparedQ;
static void prepare_q(const float *Q, PreparedQ *pq){
    float amax=1e-12f, n2=0; for(int d=0;d<D_DIM;d++){float a=fabsf(Q[d]); if(a>amax)amax=a; n2+=Q[d]*Q[d];}
    pq->q_l2=sqrtf(n2); float qs=amax/32767.0f, inv=32767.0f/amax, l1=0; int8_t nb[64];
    for(int d=0;d<D_DIM;d++){int v=(int)lrintf(Q[d]*inv); if(v>32767)v=32767; if(v<-32767)v=-32767; pq->q_i16[d]=(int16_t)v; nb[d]=(v<0)?-1:0; l1+=fabsf(Q[d]-v*qs);}
    pq->qs=qs; pq->q_l1_err=l1;
    pq->q0=_mm256_loadu_si256((const __m256i*)pq->q_i16); pq->q1=_mm256_loadu_si256((const __m256i*)(pq->q_i16+16));
    pq->q2=_mm256_loadu_si256((const __m256i*)(pq->q_i16+32)); pq->q3=_mm256_loadu_si256((const __m256i*)(pq->q_i16+48));
    pq->neg_lo=_mm256_loadu_si256((const __m256i*)nb); pq->neg_hi=_mm256_loadu_si256((const __m256i*)(nb+32));
}


typedef struct __attribute__((aligned(64))) {
    int8_t L_q[64], U_q[64], mean_i8[64];
    float scale, mean_sc, radius, pos_mean[3];
} SonarPage;

typedef struct {
    int N, M2, P;
    float sensors[8][3];
    SonarPage *pages;
    int8_t *C_L_q, *C_U_q, *C_mean_i8, *k_i8;
    float *C_scale, *C_mean_sc, *C_radius, *K_fp, *pos_fp, *C_pos_mean;
} Sonar3D;

static inline void decode_morton_voxel(uint32_t m, int nx, float *x, float *y, float *z){
    if(nx == 32){
        uint32_t ix=0, iy=0, iz=0;
        for(int b=0;b<5;b++){ ix |= ((m>>(3*b+0))&1u)<<b; iy |= ((m>>(3*b+1))&1u)<<b; iz |= ((m>>(3*b+2))&1u)<<b; }
        *x = 3.125f*(float)ix; *y = 3.125f*(float)iy; *z = 1.5625f*(float)iz;
    } else {
        uint32_t ix=0, iy=0, iz=0;
        for(int b=0;b<6;b++){
            ix |= ((m>>(3*b+0))&1u)<<b;
            iy |= ((m>>(3*b+1))&1u)<<b;
            iz |= ((m>>(3*b+2))&1u)<<b;
        }
        ix |= ((m>>18)&1u)<<6;
        iy |= ((m>>19)&1u)<<6;
        *x = (100.0f/127.0f)*(float)ix;
        *y = (100.0f/127.0f)*(float)iy;
        *z = (50.0f/63.0f)*(float)iz;
    }
}

static void compute_steering(const float sensors[8][3], float x, float y, float z, float *out64){
    float dist[8];
    for(int s=0;s<8;s++){
        float dx=x-sensors[s][0], dy=y-sensors[s][1], dz=z-sensors[s][2];
        dist[s] = sqrtf(dx*dx + dy*dy + dz*dz + 1e-4f);
    }
    int idx = 0;
    const float k_w1 = 0.25f;
    for(int i=0;i<8;i++) for(int j=i+1;j<8;j++){
        float dt = dist[i] - dist[j];
        out64[idx++] = cosf(k_w1 * dt);
        out64[idx++] = sinf(k_w1 * dt);
    }
    for(int s=0;s<8;s++) out64[idx++] = 15.0f / (dist[s] + 5.0f);
    float n2=0; for(int d=0;d<64;d++) n2+=out64[d]*out64[d];
    float sc=8.0f/sqrtf(n2); for(int d=0;d<64;d++) out64[d]*=sc;
}

static Sonar3D build_sonar_grid(int N, double *out_build_ms){
    double t0 = now_ms();
    Sonar3D s3; s3.N=N; s3.M2=N/16; s3.P=N/256;
    for(int s=0;s<8;s++){
        s3.sensors[s][0] = (s & 1) ? 102.0f : -2.0f;
        s3.sensors[s][1] = (s & 2) ? 102.0f : -2.0f;
        s3.sensors[s][2] = (s & 4) ? 52.0f  : -2.0f;
    }
    s3.K_fp   = aligned_alloc64((size_t)N*64*4);
    s3.pos_fp = aligned_alloc64((size_t)N*3*4);
    int nx = (N==8192) ? 32 : 128;

    #pragma omp parallel for schedule(static)
    for(int t=0;t<N;t++){
        float x,y,z; decode_morton_voxel((uint32_t)t, nx, &x, &y, &z);
        s3.pos_fp[t*3+0]=x; s3.pos_fp[t*3+1]=y; s3.pos_fp[t*3+2]=z;
        compute_steering(s3.sensors, x, y, z, &s3.K_fp[t*64]);
    }

    s3.pages=aligned_alloc64((size_t)s3.P*sizeof(SonarPage));
    s3.C_L_q=aligned_alloc64((size_t)s3.M2*64); s3.C_U_q=aligned_alloc64((size_t)s3.M2*64);
    s3.C_mean_i8=aligned_alloc64((size_t)s3.M2*64); s3.C_scale=aligned_alloc64((size_t)s3.M2*4);
    s3.C_mean_sc=aligned_alloc64((size_t)s3.M2*4); s3.C_radius=aligned_alloc64((size_t)s3.M2*4);
    s3.C_pos_mean=aligned_alloc64((size_t)s3.M2*3*4); s3.k_i8=aligned_alloc64((size_t)N*64);

    #pragma omp parallel for schedule(static)
    for(int p=0;p<s3.P;p++){
        float pm[64],pM[64],pmn[64]={0},ppos[3]={0}; for(int d=0;d<64;d++){pm[d]=1e30f;pM[d]=-1e30f;}
        for(int pc=0;pc<16;pc++){
            int g=p*16+pc; float cm[64],cM[64],sk[64]={0},cpos[3]={0};
            for(int d=0;d<64;d++){cm[d]=1e30f;cM[d]=-1e30f;}
            for(int i=0;i<16;i++){
                int t=g*16+i;
                for(int c=0;c<3;c++){cpos[c]+=s3.pos_fp[t*3+c]; ppos[c]+=s3.pos_fp[t*3+c];}
                for(int d=0;d<64;d++){float kv=s3.K_fp[t*64+d];if(kv<cm[d])cm[d]=kv;if(kv>cM[d])cM[d]=kv;sk[d]+=kv;}
            }
            for(int c=0;c<3;c++) s3.C_pos_mean[g*3+c] = cpos[c]*0.0625f;
            float ca=1e-12f;for(int d=0;d<64;d++){if(cm[d]<pm[d])pm[d]=cm[d];if(cM[d]>pM[d])pM[d]=cM[d];float a=fabsf(cm[d])>fabsf(cM[d])?fabsf(cm[d]):fabsf(cM[d]);if(a>ca)ca=a;}
            float csc=ca/127.0f,ic=127.0f/ca; s3.C_scale[g]=csc;
            for(int d=0;d<64;d++){s3.C_L_q[g*64+d]=clamp_i8((int)floorf(cm[d]*ic));s3.C_U_q[g*64+d]=clamp_i8((int)ceilf(cM[d]*ic));}
            for(int i=0;i<16;i++){int t=g*16+i;for(int d=0;d<64;d++)s3.k_i8[t*64+d]=clamp_i8((int)lrintf(s3.K_fp[t*64+d]*ic));}
            float ka=1e-12f;for(int d=0;d<64;d++){sk[d]*=0.0625f;pmn[d]+=sk[d];if(fabsf(sk[d])>ka)ka=fabsf(sk[d]);}
            float k2=ka/127.0f,ik2=127.0f/ka,qm[64]; s3.C_mean_sc[g]=k2;
            for(int d=0;d<64;d++){int8_t qv=clamp_i8((int)lrintf(sk[d]*ik2));s3.C_mean_i8[g*64+d]=qv;qm[d]=qv*k2;}
            float mr=0;for(int i=0;i<16;i++){int t=g*16+i;float r=0;for(int d=0;d<64;d++){float df=s3.K_fp[t*64+d]-qm[d];r+=df*df;}if(r>mr)mr=r;} s3.C_radius[g]=sqrtf(mr);
        }
        SonarPage *sp=&s3.pages[p];
        for(int c=0;c<3;c++) sp->pos_mean[c] = ppos[c]*(1.0f/256.0f);
        float pa=1e-12f;for(int d=0;d<64;d++){float a=fabsf(pm[d])>fabsf(pM[d])?fabsf(pm[d]):fabsf(pM[d]);if(a>pa)pa=a;}
        float psc=pa/127.0f,ip=127.0f/pa; sp->scale=psc;
        for(int d=0;d<64;d++){sp->L_q[d]=clamp_i8((int)floorf(pm[d]*ip));sp->U_q[d]=clamp_i8((int)ceilf(pM[d]*ip));}
        float pka=1e-12f;for(int d=0;d<64;d++){pmn[d]*=0.0625f;if(fabsf(pmn[d])>pka)pka=fabsf(pmn[d]);}
        float pksc=pka/127.0f,ipk=127.0f/pka,pqm[64]; sp->mean_sc=pksc;
        for(int d=0;d<64;d++){int8_t qv=clamp_i8((int)lrintf(pmn[d]*ipk));sp->mean_i8[d]=qv;pqm[d]=qv*pksc;}
        float mr=0;for(int i=0;i<256;i++){int t=p*256+i;float r=0;for(int d=0;d<64;d++){float df=s3.K_fp[t*64+d]-pqm[d];r+=df*df;}if(r>mr)mr=r;} sp->radius=sqrtf(mr);
    }
    *out_build_ms = now_ms() - t0;
    return s3;
}

static void localize_3d_xpv4(const Sonar3D *s3, const float *Q_meas, float beta,
                             int *out_vox, float out_xyz[3], float out_bayes_xyz[3], int *out_ck)
{
    PreparedQ pq; prepare_q(Q_meas, &pq);
    const float base_mult=pq.qs*0.125f*beta, q_err_slack=pq.q_l1_err*127.0f*0.125f*beta, q_ball_mult=pq.q_l2*0.125f*beta;
    const float ln16=2.772588722f, ln256=5.545177444f, delta_cut=6.0f;

    int P=s3->P, mt=omp_get_max_threads();
    float *page_ub=alloca((size_t)P*4), *page_l3=alloca((size_t)P*4);
    int *tti=alloca((size_t)mt*8*4); float *ttv=alloca((size_t)mt*8*4);
    float *tm=alloca((size_t)mt*4), *tl0m=alloca((size_t)mt*4); double *tl=alloca((size_t)mt*8); int *tl0a=alloca((size_t)mt*4);
    float *tpos=alloca((size_t)mt*3*4);
    float m_best=-1e30f, thresh=0, thresh_l2=0, thresh_zero=0; int arg_best=0, ck=0;

    #pragma omp parallel reduction(+:ck)
    {
        int tid=omp_get_thread_num(), nthr=omp_get_num_threads();
        int *li=&tti[tid*8]; float *lv=&ttv[tid*8]; for(int k=0;k<8;k++){li[k]=0;lv[k]=-1e30f;}
        #pragma omp for schedule(static) nowait
        for(int p=0;p<P;p++){
            const SonarPage *sp=&s3->pages[p]; float psc=sp->scale;
            float ub_box=(float)avx2_box_ub_dot(pq.q0,pq.q1,pq.q2,pq.q3,pq.neg_lo,pq.neg_hi,sp->L_q,sp->U_q)*base_mult*psc+q_err_slack*psc;
            float l3_s=(float)avx2_i8_dot(pq.q0,pq.q1,pq.q2,pq.q3,sp->mean_i8)*base_mult*sp->mean_sc;
            page_l3[p]=l3_s;
            float ub_ball=l3_s+q_err_slack*sp->mean_sc+q_ball_mult*sp->radius;
            float ub=(ub_box<ub_ball)?ub_box:ub_ball; page_ub[p]=ub;
            if(ub>lv[7]){int pos=7;while(pos>0&&ub>lv[pos-1]){lv[pos]=lv[pos-1];li[pos]=li[pos-1];pos--;}lv[pos]=ub;li[pos]=p;}
        }
        #pragma omp barrier
        #pragma omp single
        {
            int t8[8]={0}; float v8[8]; for(int k=0;k<8;k++)v8[k]=-1e30f;
            for(int t=0;t<nthr;t++)for(int k=0;k<8;k++){float u=ttv[t*8+k];int id=tti[t*8+k];if(u>v8[7]){int pos=7;while(pos>0&&u>v8[pos-1]){v8[pos]=v8[pos-1];t8[pos]=t8[pos-1];pos--;}v8[pos]=u;t8[pos]=id;}}
            for(int i=0;i<8;i++){int p=t8[i];if(p>=P)continue;for(int pc=0;pc<16;pc++){int g=p*16+pc;float csc=s3->C_scale[g];
                float ub_box=(float)avx2_box_ub_dot(pq.q0,pq.q1,pq.q2,pq.q3,pq.neg_lo,pq.neg_hi,&s3->C_L_q[g*64],&s3->C_U_q[g*64])*base_mult*csc+q_err_slack*csc;
                float l2_s=(float)avx2_i8_dot(pq.q0,pq.q1,pq.q2,pq.q3,&s3->C_mean_i8[g*64])*base_mult*s3->C_mean_sc[g];
                if((ub_box<l2_s+q_err_slack*s3->C_mean_sc[g]+q_ball_mult*s3->C_radius[g]?ub_box:l2_s+q_err_slack*s3->C_mean_sc[g]+q_ball_mult*s3->C_radius[g])<m_best-delta_cut)continue;
                for(int j=0;j<16;j++){int t=g*16+j;float s=(float)avx2_i8_dot(pq.q0,pq.q1,pq.q2,pq.q3,&s3->k_i8[t*64])*base_mult*csc;if(s>m_best){m_best=s;arg_best=t;}}}}
            thresh=m_best-delta_cut; thresh_l2=m_best-(delta_cut+7.0f); thresh_zero=m_best-21.0f;
        }
        float m=-1e30f, l0m=-1e30f; double l=0; int l0a=0; float acc[3]={0};
        #pragma omp for schedule(dynamic,32) nowait
        for(int p=0;p<P;p++){
            float pub=page_ub[p]; if(pub<thresh_zero)continue;
            if(pub<thresh_l2){const SonarPage *sp=&s3->pages[p];float s=page_l3[p]+ln256;
                if(s>m){float al=(l==0)?0:expf(m-s);for(int c=0;c<3;c++)acc[c]=acc[c]*al+sp->pos_mean[c];l=l*al+1;m=s;}
                else{float w=expf(s-m);for(int c=0;c<3;c++)acc[c]+=w*sp->pos_mean[c];l+=w;} continue;}
            if(pub<thresh){for(int pc=0;pc<16;pc++){int g=p*16+pc;float s=(float)avx2_i8_dot(pq.q0,pq.q1,pq.q2,pq.q3,&s3->C_mean_i8[g*64])*base_mult*s3->C_mean_sc[g]+ln16;
                if(s>m){float al=(l==0)?0:expf(m-s);for(int c=0;c<3;c++)acc[c]=acc[c]*al+s3->C_pos_mean[g*3+c];l=l*al+1;m=s;}
                else{float w=expf(s-m);for(int c=0;c<3;c++)acc[c]+=w*s3->C_pos_mean[g*3+c];l+=w;}} continue;}
            for(int pc=0;pc<16;pc++){int g=p*16+pc;float csc=s3->C_scale[g];
                float ub_box=(float)avx2_box_ub_dot(pq.q0,pq.q1,pq.q2,pq.q3,pq.neg_lo,pq.neg_hi,&s3->C_L_q[g*64],&s3->C_U_q[g*64])*base_mult*csc+q_err_slack*csc;
                float l2_s=(float)avx2_i8_dot(pq.q0,pq.q1,pq.q2,pq.q3,&s3->C_mean_i8[g*64])*base_mult*s3->C_mean_sc[g];
                float ub_ball=l2_s+q_err_slack*s3->C_mean_sc[g]+q_ball_mult*s3->C_radius[g];
                if((ub_box<ub_ball?ub_box:ub_ball)<thresh){float s=l2_s+ln16;
                    if(s>m){float al=(l==0)?0:expf(m-s);for(int c=0;c<3;c++)acc[c]=acc[c]*al+s3->C_pos_mean[g*3+c];l=l*al+1;m=s;}
                    else{float w=expf(s-m);for(int c=0;c<3;c++)acc[c]+=w*s3->C_pos_mean[g*3+c];l+=w;}
                } else { ck++; __m256 sv=_mm256_set1_ps(base_mult*csc); int bt=g*16;
                    __m128i d0=avx2_i8_dot4(pq.q0,pq.q1,pq.q2,pq.q3,&s3->k_i8[(bt+0)*64]);
                    __m128i d1=avx2_i8_dot4(pq.q0,pq.q1,pq.q2,pq.q3,&s3->k_i8[(bt+4)*64]);
                    __m128i d2=avx2_i8_dot4(pq.q0,pq.q1,pq.q2,pq.q3,&s3->k_i8[(bt+8)*64]);
                    __m128i d3=avx2_i8_dot4(pq.q0,pq.q1,pq.q2,pq.q3,&s3->k_i8[(bt+12)*64]);
                    __m256 s0=_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_set_m128i(d1,d0)),sv), s1=_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_set_m128i(d3,d2)),sv);
                    float sb[16] __attribute__((aligned(32))); _mm256_store_ps(sb,s0); _mm256_store_ps(sb+8,s1);
                    for(int i=0;i<16;i++){
                        int t=bt+i; float s=sb[i];
                        if(s>l0m){l0m=s;l0a=t;}
                        if(s>m){float al=(l==0)?0:expf(m-s);for(int c=0;c<3;c++)acc[c]=acc[c]*al+s3->pos_fp[t*3+c];l=l*al+1;m=s;}
                        else{float w=expf(s-m);for(int c=0;c<3;c++)acc[c]+=w*s3->pos_fp[t*3+c];l+=w;}
                    }
                }
            }
        }
        tm[tid]=m; tl[tid]=l; tl0m[tid]=l0m; tl0a[tid]=l0a; for(int c=0;c<3;c++) tpos[tid*3+c]=acc[c];
    }
    int nt=omp_get_max_threads(); float gm=-1e30f, g0m=m_best; int g0a=arg_best;
    for(int i=0;i<nt;i++){if(tl[i]>0&&tm[i]>gm)gm=tm[i]; if(tl0m[i]>g0m){g0m=tl0m[i];g0a=tl0a[i];}}
    double gl=0; float gacc[3]={0}; for(int i=0;i<nt;i++){if(tl[i]==0)continue;float w=expf(tm[i]-gm);gl+=tl[i]*w;for(int c=0;c<3;c++)gacc[c]+=w*tpos[i*3+c];}
    float il=(float)(1.0/gl);
    *out_vox = g0a;
    for(int c=0;c<3;c++){ out_xyz[c]=s3->pos_fp[g0a*3+c]; out_bayes_xyz[c]=gacc[c]*il; }
    *out_ck = ck;
}

int main(int argc, char **argv){
    int smoke = (argc > 1 && strcmp(argv[1], "smoke") == 0);
    int N = smoke ? 8192 : 1048576;
    double bms=0;
    Sonar3D s3 = build_sonar_grid(N, &bms);

    int target_vox = smoke ? 4321 : 618293;
    float true_xyz[3] = { s3.pos_fp[target_vox*3+0], s3.pos_fp[target_vox*3+1], s3.pos_fp[target_vox*3+2] };
    float Q_meas[64]; uint64_t rng = 0x504A123ULL; float n2=0;
    for(int d=0;d<64;d++){ Q_meas[d] = s3.K_fp[target_vox*64+d] + 0.20f*rand_normal(&rng); n2+=Q_meas[d]*Q_meas[d]; }
    float sc=8.0f/sqrtf(n2); for(int d=0;d<64;d++) Q_meas[d]*=sc;

    double bf0=now_ms(); float bs=-1e30f; int bv=0;
    for(int t=0;t<N;t++){ float s=dot64_fp32(Q_meas,&s3.K_fp[t*64]); if(s>bs){bs=s;bv=t;} }
    double bf_ms = now_ms() - bf0;

    float beta = getenv("BETA") ? (float)atof(getenv("BETA")) : 6.0f;
    int found_vox=0, ck=0; float est_xyz[3], bayes_xyz[3];
    double mn=1e9, sum=0;
    for(int r=0;r<(smoke?2:15);r++){
        double t0=now_ms(); localize_3d_xpv4(&s3, Q_meas, beta, &found_vox, est_xyz, bayes_xyz, &ck);
        double dt=now_ms()-t0; if(dt<mn)mn=dt; sum+=dt;
    }
    float err_map = sqrtf(powf(est_xyz[0]-true_xyz[0],2)+powf(est_xyz[1]-true_xyz[1],2)+powf(est_xyz[2]-true_xyz[2],2));
    float err_bay = sqrtf(powf(bayes_xyz[0]-true_xyz[0],2)+powf(bayes_xyz[1]-true_xyz[1],2)+powf(bayes_xyz[2]-true_xyz[2],2));

    printf("=== 1M-VOXEL 3D PHASED-ARRAY / SONAR SRP-PHAT ENGINE (N=%d, beta=%.1f) ===\n", N, beta);
    printf("Morton-3D Acoustic Steering Grid Build: %.1f ms\n", bms);
    printf("Brute-Force 3D SRP-PHAT Scan (1M voxels): %.2f ms\n", bf_ms);
    printf("XPv4 3D Localization + Bayesian Posterior: %.3f ms min / %.3f ms avg (%.1fx, %.0f Hz 3D tracking)\n",
           mn, sum/(smoke?2:15), bf_ms/mn, 1000.0/mn);
    printf("Chunks Unpacked: %d/%d (%.4f%%) | BF_Vox=%d XP_Vox=%d (True=%d)\n",
           ck, s3.M2, 100.0*ck/s3.M2, bv, found_vox, target_vox);
    printf("  True Stealth Emitter : (%.2f, %.2f, %.2f) m\n", true_xyz[0], true_xyz[1], true_xyz[2]);
    printf("  XPv4 Peak / Posterior: Peak=(%.2f, %.2f, %.2f) [err=%.2fm] | Bayes=(%.2f, %.2f, %.2f) [err=%.2fm]\n",
           est_xyz[0], est_xyz[1], est_xyz[2], err_map, bayes_xyz[0], bayes_xyz[1], bayes_xyz[2], err_bay);

    free(s3.K_fp); free(s3.pos_fp); free(s3.pages); free(s3.C_L_q); free(s3.C_U_q);
    free(s3.C_mean_i8); free(s3.C_scale); free(s3.C_mean_sc); free(s3.C_radius); free(s3.C_pos_mean); free(s3.k_i8);
    return (found_vox == bv) ? 0 : 1;
}
