// Snapshot the opaque resolve inputs while the title still binds them.
// t1+2 uses ray coordinates in a full-sized backing texture.
cbuffer Phase : register(b0) { uint2 dims; float2 phaseJitter; };
Texture2D<float4> radianceHit : register(t0);
Texture2D<uint> rayMask : register(t1);
RWTexture2D<uint> saved : register(u0);

[RootSignature("RootConstants(num32BitConstants=4,b0),DescriptorTable(SRV(t0,numDescriptors=2),UAV(u0))")]
[numthreads(8,8,1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint2 p = id.xy;
    if (any(p >= dims)) return;
    if (all(p == 0)) {
        saved[uint2(0, dims.y)] = asuint(phaseJitter.x);
        saved[uint2(1, dims.y)] = asuint(phaseJitter.y);
        saved[uint2(2, dims.y)] = 0x52465031;
    }
    uint mask = rayMask[p], family = mask >> 26;
    float z = radianceHit[p].x;
    // Only the observed opaque sparse pattern. The positive distance in
    // A8..AB belongs to a donor and never identifies an actual sample.
    bool own = family == 34 && z < 0;
    bool donor = family == 42 && z > 0;
    uint meta = (own ? 4u : 0u) | ((mask >> 24) & 3u);
    saved[p] = (own || donor) && abs(z) < 10000.0
        ? (f32tof16(abs(z)) & 65535u) | (meta << 16) : 0u;
}
