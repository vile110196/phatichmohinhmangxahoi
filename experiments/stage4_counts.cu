#define D DIM_VALUE
extern "C" {
__constant__ float link_w[D*3*D];
__constant__ float link_b[D];
__constant__ float link_v[D];
__constant__ float link_out[1];
}
// Exactly the initial bias + user FMA chain in canonical link_one.
extern "C" __global__ void user_prefix(const float* users,float* prefix,int rows) {
 int flat=blockIdx.x*blockDim.x+threadIdx.x;if(flat>=rows*D)return;
 int row=flat/D,h=flat%D;float z=link_b[h];
 #pragma unroll
 for(int m=0;m<D;m++)z=fmaf(link_w[h*3*D+m],users[row*D+m],z);
 prefix[flat]=z;
}
extern "C" __global__ void count_candidates_prefix(const float* users,const float* prefix,const float* items,
 const long long* meta,int* counts,int width,int rows) {
 int flat=blockIdx.x*blockDim.x+threadIdx.x;if(flat>=rows*width)return;
 int row=flat/width,col=flat%width;long long ur=meta[row];
 const float* u=users+ur*D;const float* item=items+(meta[rows+row]*width+col)*D;
 #pragma unroll
 for(int m=0;m<D;m++)if(!isfinite(u[m])||!isfinite(item[m])){atomicExch(counts+rows,1);return;}
 float result=link_out[0];
 #pragma unroll
 for(int h=0;h<D;h++) {
   float z=prefix[ur*D+h];
   #pragma unroll
   for(int m=0;m<D;m++)z=fmaf(link_w[h*3*D+D+m],item[m],z);
   #pragma unroll
   for(int m=0;m<D;m++)z=fmaf(link_w[h*3*D+2*D+m],u[m]*item[m],z);
   result=fmaf(link_v[h],fmaxf(z,0.f),result);
 }
 if(!isfinite(result)){atomicExch(counts+rows,1);return;}
 long long candidate=meta[4*rows+col],target=meta[2*rows+row];
 float target_score=__int_as_float((int)meta[3*rows+row]);
 if(candidate!=target&&(result>target_score||(result==target_score&&candidate<target)))atomicAdd(counts+row,1);
}
