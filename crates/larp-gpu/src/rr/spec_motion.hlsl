#define RS "RootConstants(num32BitConstants=8,b0),DescriptorTable(SRV(t0,numDescriptors=8),UAV(u0))"
cbuffer Camera : register(b0) {
    float2 size, jitter;
    float2 scale, padding;
};
Texture2D<float2> motion : register(t0);
Texture2D<float> depth : register(t1);
Texture2D<float> hit : register(t2);
#ifdef LAYERS_UINT
Texture2D<uint2> layers : register(t3);
#else
Texture2D<float2> layers : register(t3);
#endif
Texture2D<float2> rays : register(t4);
Texture2D<uint> mask : register(t5);
Texture2D<float4> camera : register(t6);
Texture2D<uint> opaquePhase : register(t7);
RWTexture2D<float2> guide : register(u0);

[RootSignature(RS)]
[numthreads(8,8,1)]
void main(uint3 id : SV_DispatchThreadID) {
    int2 p = id.xy;
    if (any(p >= int2(size))) return;
    float2 mv = motion[p];
    if (!all(abs(mv) < 65504.0)) mv = 0;
    float4 params = camera[int2(0,0)], tag = camera[int2(4,0)];
    if (!(all(params.xy == size) && all(abs(tag.xy-jitter)<0.003) &&
          all(abs(tag.zw-scale)<0.001) && params.z>0 && params.w>0)) {
        guide[p] = mv; return;
    }
    float nearScale = params.z, bias = params.w;
    float4 px = camera[int2(1,0)], py = camera[int2(2,0)], pw = camera[int2(3,0)];
    float d = depth[p];
#ifdef LAYERS_UINT
    // R32G32_UINT stores the bit pattern of the second depth component.
    float g = asfloat(layers[p].y);
#else
    float g = layers[p].y;
#endif
    float distanceZ = hit[p];
    bool glass = g > d + 1e-6 && g <= 1 && d >= 0;
    if (glass) {
        // Match Alpha's 2x2 gather. Avoid pulling an isolated hit across a silhouette.
        int2 base = (p - 1) >> 1;
        float best = 10000;
        uint valid = 0;
        [unroll] for (int i = 0; i < 4; ++i) {
            int2 uv = clamp(base + int2(i & 1, i >> 1), 0, (int2(size) >> 1) - 1);
            float z = rays[uv].x;
            if (mask[uv] != 0xffffffff && z > 0 && z < 10000) {
                best = min(z, best);
                ++valid;
            }
        }
        if (valid < 3) { guide[p] = mv; return; }
        distanceZ = best;
    }
    if (!(distanceZ > 0 && distanceZ < 10000 && d >= 0 && d <= 1)) { guide[p] = mv; return; }
    float2 halfExtent = size * float2(0.5,-0.5);
    float3 ray = float3((p + 0.5 - size * 0.5) / halfExtent, 1);
    float3 rot = float3(dot(px.xyz,ray),dot(py.xyz,ray),dot(pw.xyz,ray));
    float3 trans = float3(px.w,py.w,pw.w);
    float3 opaque = rot + trans * ((d + bias) / nearScale);
    float front = nearScale / ((glass ? g : d) + bias);
    float3 prev = rot + trans / (front + distanceZ);
    if (opaque.z <= 0.001 || prev.z <= 0.001) { guide[p] = mv; return; }
    float2 delta = (prev.xy / prev.z - opaque.xy / opaque.z) * halfExtent;
    float2 residual = mv - (opaque.xy / opaque.z - ray.xy) * halfExtent;
    // Keep dynamic surfaces and untrusted projections on title motion.
    float confidence = saturate(1.0 - 4.0 * (max(abs(residual.x),abs(residual.y)) - 0.125));
    float2 corrected = mv + delta * confidence;
    // The title transports opaque history from an integer texel. Apply
    // this only to the observed far sparse family, with a matching GPU
    // frame tag. Alpha and discontinuous primary surfaces keep their guide.
    if (!glass && padding.x > 0 && confidence >= 1.0 && abs(front - distanceZ) < 0.01 * front) {
        uint2 q = uint2(p) >> 1;
        uint row = (uint)size.y >> 1;
        uint code = opaquePhase[q];
        float h = f16tof32(code & 65535u);
        if (h > 6.0 * front && h < 10000 && opaquePhase[uint2(2,row)] == 0x52465031) {
            float2 stamp = asfloat(uint2(opaquePhase[uint2(0,row)], opaquePhase[uint2(1,row)]));
            float3 virt = rot + trans / (front + h);
            if (all(abs(stamp - jitter) < 0.003) && virt.z > 0.001) {
                float2 shift = (virt.xy / virt.z - opaque.xy / opaque.z) * halfExtent;
                float2 physical = mv + shift;
                uint subpixel = (p.x & 1) | ((p.y & 1) << 1);
                bool fresh = ((code >> 16) & 7) == (4u | subpixel);
                float2 history = floor(physical) + smoothstep(0.25, 0.75, frac(physical));
                float2 mixed = 0.25 * (mv + physical) + 0.5 * history;
                float change = length(shift);
                float trust = smoothstep(6.0, 8.0, h / front) *
                              smoothstep(0.05, 0.1, change) *
                              (1.0 - smoothstep(1.25, 2.0, change));
                corrected = lerp(corrected, fresh ? physical : mixed, trust);
            }
        }
    }

    guide[p] = all(abs(corrected) < 65504.0) ? corrected : mv;
}
