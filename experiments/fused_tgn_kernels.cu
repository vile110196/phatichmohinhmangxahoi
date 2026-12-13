#define D DIM_VALUE
#define K HISTORY_VALUE
extern "C" {
__constant__ float link_w[D*3*D];
__constant__ float link_b[D];
__constant__ float link_v[D];
__constant__ float link_out[1];
}

extern "C" __global__ void encode_nodes(
 const long long* nodes,const long long* query_time,
 const float* a,const float* c,const float* l,const float* values,
 const long long* history_time,const unsigned char* mask,const float* time_table,
 const float* projection_t,float* output,int count,int all_users,int known_users,int known_items) {
 int thread=blockIdx.x*blockDim.x+threadIdx.x;
 int row=thread/D;int lane=thread%D;if(row>=count)return;
 long long global=nodes[row];long long node;
 if(global<all_users)node=global<known_users?global:known_users+known_items;
 else {long long item=global-all_users;node=item<known_items?known_users+item:known_users+known_items;}
 unsigned active=__activemask();float logits[K];float temporal[K];float projected[K];int valid_count=0;
 #pragma unroll
 for(int j=0;j<K;j++) {
   bool valid=mask[node*K+j];valid_count+=valid;
   float te=0.f;
   if(valid) {long long delta=query_time[row]-history_time[node*K+j];te=time_table[delta*D+lane];}
   temporal[j]=te;float prod=c[node*D+lane]*te;
   #pragma unroll
   for(int offset=D/2;offset>0;offset/=2)prod+=__shfl_down_sync(active,prod,offset,D);
   prod=__shfl_sync(active,prod,0,D);
   logits[j]=valid?l[node*K+j]+prod:-1.e30f;
   float z=0.f;
   #pragma unroll
   for(int m=0;m<D;m++)z=fmaf(projection_t[m*D+lane],__shfl_sync(active,te,m,D),z);
   projected[j]=z;
 }
 float context=0.f;
 if(valid_count) {
   float maximum=logits[0];
   #pragma unroll
   for(int j=1;j<K;j++)maximum=fmaxf(maximum,logits[j]);
   float alpha[K];float denominator=0.f;
   #pragma unroll
   for(int j=0;j<K;j++){alpha[j]=mask[node*K+j]?expf(logits[j]-maximum):0.f;denominator+=alpha[j];}
   float renormalize=0.f;
   #pragma unroll
   for(int j=0;j<K;j++){alpha[j]/=denominator;renormalize+=alpha[j];}
   #pragma unroll
   for(int j=0;j<K;j++)context+=(alpha[j]/renormalize)*(values[(node*K+j)*D+lane]+projected[j]);
 }
 output[row*D+lane]=tanhf(a[node*D+lane]+context);
}

__device__ __forceinline__ float link_one(const float* u,const float* item) {
 #pragma unroll
 for(int m=0;m<D;m++)if(!isfinite(u[m])||!isfinite(item[m]))return __int_as_float(0x7fffffff);
 float result=link_out[0];
 #pragma unroll
 for(int h=0;h<D;h++) {
   float z=link_b[h];
   #pragma unroll
   for(int m=0;m<D;m++)z=fmaf(link_w[h*3*D+m],u[m],z);
   #pragma unroll
   for(int m=0;m<D;m++)z=fmaf(link_w[h*3*D+D+m],item[m],z);
   #pragma unroll
   for(int m=0;m<D;m++)z=fmaf(link_w[h*3*D+2*D+m],u[m]*item[m],z);
   result=fmaf(link_v[h],fmaxf(z,0.f),result);
 }
 return result;
}

extern "C" __global__ void link_pairs(const float* embeddings,const long long* inverse,float* scores,int count) {
 int row=blockIdx.x*blockDim.x+threadIdx.x;if(row>=count)return;
 scores[row]=link_one(embeddings+inverse[row]*D,embeddings+inverse[count+row]*D);
}
extern "C" __global__ void link_candidates(const float* users,const float* items,
 const long long* user_row,const long long* time_row,float* scores,int width,int count) {
 int flat=blockIdx.x*blockDim.x+threadIdx.x;if(flat>=count)return;
 int row=flat/width;int column=flat%width;
 scores[flat]=link_one(users+user_row[row]*D,items+(time_row[row]*width+column)*D);
}

extern "C" __global__ void count_candidates(const float* users,const float* items,const long long* meta,
 int* counts,int width,int rows) {
 int flat=blockIdx.x*blockDim.x+threadIdx.x;if(flat>=rows*width)return;
 int row=flat/width;int col=flat%width;
 float result=link_one(users+meta[row]*D,items+(meta[rows+row]*width+col)*D);
 if(!isfinite(result)){atomicExch(counts+rows,1);return;}
 long long candidate=meta[4*rows+col];long long target=meta[2*rows+row];
 float target_score=__int_as_float((int)meta[3*rows+row]);
 if(candidate!=target && (result>target_score || (result==target_score && candidate<target)))atomicAdd(counts+row,1);
}
