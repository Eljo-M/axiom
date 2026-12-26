/* Independent C11 reconstruction of the 24 source expressions.
   Operands stay in int32_t until explicit reduction to a signed 16-bit result. */
#include <stdint.h>
#include <stddef.h>
#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif
static inline int32_t s(int32_t v) {return (int32_t)(((uint32_t)v + 32768u)&65535u)-32768;}
static inline uint32_t u(int32_t v) {return (uint32_t)v&65535u;}
static inline int32_t mag(int32_t v) {return v<0?-v:v;}
static inline int32_t lo(int32_t a,int32_t b) {return a<b?a:b;}
static inline int32_t hi(int32_t a,int32_t b) {return a>b?a:b;}
/* Reports predicate occupancy after inversion, not conditional execution counts.
   Both alternatives may execute on hardware, especially for selp. */
#define ROW(K,PRE,YES,TRUEVAL,FALSEVAL) case K: { \
  for (uint32_t i=0;i<n;i++) { \
    uint32_t id=base+i; int32_t a=s((int32_t)(id>>16)),b=s((int32_t)(id&65535u)); \
    int32_t p=s(PRE); int test=(YES); int32_t tv=s(TRUEVAL), fv=s(FALSEVAL); \
    uint32_t answer=(uint32_t)(test?tv:fv); \
    if(observed[i]!=answer && !wrong) { counts[3]=id;counts[4]=answer;counts[5]=observed[i]; } \
    wrong += (observed[i]!=answer); yes += test; separated += (tv!=fv); \
  } break; }
EXPORT int compare_case(int key, uint32_t base, uint32_t n, const uint32_t *observed, uint64_t *counts) {
  if(!observed || !counts || !n || n>4194304u || (uint64_t)base+n>4294967296ull)return -1;
  uint64_t wrong=0,yes=0,separated=0;
  switch(key) {
    ROW(0,a-b,p<b,lo(p,a),mag(p))
    ROW(1,a^b,p>b,p+a,p&b)
    ROW(2,lo(a,b),p>b,p&a,p-b)
    ROW(3,a&b,p>=b,-p,mag(p))
    ROW(4,hi(a,b),u(p)>=u(b),hi(p,a),p&b)
    ROW(5,a|b,u(p)<=u(b),p-a,p-b)
    ROW(6,mag(a),u(p)>u(b),p|a,mag(p))
    ROW(7,a+b,u(p)<u(b),p^a,p&b)
    ROW(8,-a,p==b,mag(p),p-b)
    ROW(9,a-b,p!=b,lo(p,a),mag(p))
    ROW(10,a^b,p!=b,p+a,p&b)
    ROW(11,lo(a,b),p!=b,p&a,p-b)
    ROW(12,a&b,p<b,-p,mag(p))
    ROW(13,hi(a,b),p>b,hi(p,a),p&b)
    ROW(14,a|b,p>b,p-a,p-b)
    ROW(15,mag(a),p>=b,p|a,mag(p))
    ROW(16,a+b,u(p)>=u(b),p^a,p&b)
    ROW(17,-a,u(p)<=u(b),mag(p),p-b)
    ROW(18,a-b,u(p)>u(b),lo(p,a),mag(p))
    ROW(19,a^b,u(p)<u(b),p+a,p&b)
    ROW(20,lo(a,b),p==b,p&a,p-b)
    ROW(21,a&b,p!=b,-p,mag(p))
    ROW(22,hi(a,b),p!=b,hi(p,a),p&b)
    ROW(23,a|b,p!=b,p-a,p-b)
    default:return -2;
  }
  counts[0]=wrong;counts[1]=yes;counts[2]=separated;
  return 0;
}
