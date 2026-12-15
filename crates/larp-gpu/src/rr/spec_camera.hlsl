cbuffer Projection : register(b0) { float4 rows[5]; };
RWTexture2D<float4> camera : register(u0);
[RootSignature("RootConstants(num32BitConstants=20,b0),DescriptorTable(UAV(u0))")]
[numthreads(1,1,1)]
void main() {
    [unroll] for (int i=0;i<5;i++) camera[int2(i,0)] = rows[i];
}
