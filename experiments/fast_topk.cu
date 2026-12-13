extern "C" __global__ void topk_keys(const float* scores,const float* values,const long long* indices,
 long long* output,int* invalid,int rows,int columns,int valid_columns,int item_start,int k) {
 int row=blockIdx.x*blockDim.x+threadIdx.x;if(row>=rows)return;
 const long long minimum=(-9223372036854775807LL-1LL);
 float cutoff=values[row*(k+1)+k-1];
 bool boundary_tie=values[row*(k+1)+k]==cutoff;
 int high=0;
 for(int j=0;j<k;j++) {
   int column=(int)indices[row*(k+1)+j];float score=values[row*(k+1)+j];
   if(column>=valid_columns){output[row*k+j]=minimum;continue;}
   if(!isfinite(score)){atomicExch(invalid,1);output[row*k+j]=minimum;continue;}
   if(score>cutoff)high++;
   if(score==0.f)score=0.f;
   unsigned bits=__float_as_uint(score);unsigned ordered=(bits&0x80000000u)?~bits:(bits^0x80000000u);
   output[row*k+j]=(long long)(((unsigned long long)(ordered^0x80000000u)<<32)|(0xffffffffu-(unsigned)(item_start+column)));
 }
 if(boundary_tie && high<k) {
   int position=high;
   for(int column=0;column<valid_columns && position<k;column++) {
     float score=scores[row*columns+column];if(score!=cutoff)continue;
     if(score==0.f)score=0.f;
     unsigned bits=__float_as_uint(score);unsigned ordered=(bits&0x80000000u)?~bits:(bits^0x80000000u);
     output[row*k+position++]=(long long)(((unsigned long long)(ordered^0x80000000u)<<32)|(0xffffffffu-(unsigned)(item_start+column)));
   }
   while(position<k)output[row*k+position++]=minimum;
 }
}
