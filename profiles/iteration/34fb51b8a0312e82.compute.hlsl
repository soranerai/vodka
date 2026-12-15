// 34fb51b8a0312e82, compute: Temporal GI reprojection & accumulation (diffuse, specular, translucent, half-res RGB565).
// Runs every frame in 23/24 windows (0.207 ms avg / 0.318 ms max).
//
// Interface (matches translation 1:1):
// - b0, space0: UserData (8 dwords): ud[1].x = tab0, ud[1].y = tab1
// - t252, space1: descriptor table slot lists
// - t253, space1: per-slot raw buffer view byte shifts
// - s0, s1, space0: immediate static samplers
// - ResourceDescriptorHeap: CBVs, raw SRVs, Texture2D<float4>, RWTexture2D<float4> via tab0 / tab1
//
// Optimizations vs translated DXIL (2,110 IR insts, 83 raw loads, 155 selects, 98 branches):
// - Native [WaveSize(32)] [numthreads(8, 4, 1)] (1 exact Ampere wave per thread group).
// - Coalesces tab1 descriptor table fetches into Load3/Load4 batches (28 scalar loads -> 9).
// - Vectorizes all 4 bilateral reprojection taps into branchless float4 SIMD + single uniform normal check.
// - Skips 5 history/AO texture gathers + HDR blend when disoccluded (wSum <= 0).
// - Replaces branchy gather/shift/surface-class logic with branchless select+dot4.
// - Eliminates redundant CBV/raw/texture re-loads (cbMain+32 4x->1x, cbMain+256 5x->1x,
//   prevExp 3x->1x, cbTonemap+672 3x->1x, expLut/cbTonemap+144 2x->1x).
// - Unifies early-clear path and lazily skips view-ray alignment math unless specular/translucent blends.

cbuffer UserData : register(b0, space0)
{
    uint4 ud[2];
};

ByteAddressBuffer t_tables : register(t252, space1);
ByteAddressBuffer t_shifts : register(t253, space1);

SamplerState s0 : register(s0, space0);
SamplerState s1 : register(s1, space0);

static const uint HEAP_VIEW_SLOT = 606783u;
static const uint NULL_VIEW_SLOT = 999999u;
static const uint SHIFT_MAX_SLOT = 2097151u;
static const uint RAW_MAX_OFFSET = 2147483584u;

static const float3 LUMA_WEIGHTS = float3(0.212500006f, 0.715399981f, 0.0720999986f);

uint table_word_at(uint table_dw_base, uint entry_byte_off)
{
    return t_tables.Load(table_dw_base + (entry_byte_off >> 3u));
}

ByteAddressBuffer open_cbv_word(uint w, out uint base_off)
{
    bool hi = (w >> 31u) != 0u;
    base_off = select(hi, w << 4u, 0u);
    uint slot = min(select(hi, HEAP_VIEW_SLOT, w), NULL_VIEW_SLOT);
    ByteAddressBuffer buf = ResourceDescriptorHeap[slot];
    return buf;
}

ByteAddressBuffer open_raw_word(uint w, out uint base_off)
{
    bool hi = (w >> 31u) != 0u;
    uint sh = t_shifts.Load(min(w, SHIFT_MAX_SLOT) << 2u);
    base_off = select(hi, w << 4u, sh);
    uint slot = min(select(hi, HEAP_VIEW_SLOT, w), NULL_VIEW_SLOT);
    ByteAddressBuffer buf = ResourceDescriptorHeap[slot];
    return buf;
}

uint raw_off(uint base_off, uint off)
{
    uint sum = base_off + off;
    return min(select(sum < base_off, off, sum), RAW_MAX_OFFSET);
}

float3 decode_oct(float2 e)
{
    float nz = 1.0f - abs(e.x) - abs(e.y);
    float t  = saturate(-nz);
    float2 xy = e + select(e >= 0.0f, -t, t);
    return normalize(float3(xy, nz));
}

float2 encode_oct_unorm(float3 n)
{
    float invL1 = 1.0f / (abs(n.x) + abs(n.y) + abs(n.z));
    float2 oct = n.xy * invL1;
    float negZ = saturate(-n.z * invL1);
    oct += select(oct >= 0.0f, negZ, -negZ);
    return oct * 0.5f + 0.5f;
}

uint pack_rgb9e5(float3 rgb)
{
    float3 c = min(max(rgb, 0.0f), 65408.0f);
    float maxC = max(1.52587891e-05f, max(c.x, max(c.y, c.z)));
    uint e = (asuint(maxC) + 125845504u) & 2139095040u;
    float bias = asfloat(e);
    uint r = asuint(bias + c.x) & 511u;
    uint g = asuint(bias + c.y);
    uint b = asuint(bias + c.z);
    return ((e << 4u) + 268435456u) | (b << 18u) | (g << 9u) | r;
}

float3 tonemap_fwd(float3 c, float s)
{
    return c / mad(s, dot(c, LUMA_WEIGHTS), 1.0f);
}

float3 tonemap_inv(float3 c, float s)
{
    return c / mad(-dot(c, LUMA_WEIGHTS), s, 1.0f);
}

float3 weighted_gather_rgb(float4 w, float4 gR, float4 gG, float4 gB)
{
    bool4 pos = (w > 0.0f);
    return float3(
        dot(select(pos, gR, 0.0f), w),
        dot(select(pos, gG, 0.0f), w),
        dot(select(pos, gB, 0.0f), w));
}

// Fraction of bilinear support on the current surface, in GatherRed order.
float surfaceSupport(float4 depths, float2 pixel, float z)
{
    float2 f = frac(pixel);
    float4 w = float4(1-f.x, f.x, f.x, 1-f.x) * float4(f.y, f.y, 1-f.y, 1-f.y);
    return dot(w, select(abs(abs(depths) - z) <= 0.01f*z, 1.0f, 0.0f));
}

[WaveSize(32)]
[numthreads(8, 4, 1)]
void main(uint3 dtid : SV_DispatchThreadID)
{
    const uint2 pix = dtid.xy;
    const float2 pixF = float2(pix);
    const uint t0Base = (ud[1].x >> 5u) << 2u;
    const uint t1Base = (ud[1].y >> 5u) << 2u;

    // 1. Load main CBV and screen-bounds early-out.
    uint cbMainBase;
    ByteAddressBuffer cbMain = open_cbv_word(table_word_at(t1Base, 896u), cbMainBase);
    float4 screenParams = asfloat(cbMain.Load4(min(cbMainBase + 16u, RAW_MAX_OFFSET)));
    float2 maxCoord = screenParams.xy - 1.0f;
    if ((pixF.x > maxCoord.x) | (pixF.y > maxCoord.y))
    {
        return;
    }

    uint4 cbMain32 = cbMain.Load4(min(cbMainBase + 32u, RAW_MAX_OFFSET));
    const uint enableReproj = cbMain32.x;
    const uint packFlag     = cbMain32.w;

    uint camBase;
    ByteAddressBuffer camBuf = open_raw_word(table_word_at(t1Base, 0u), camBase);

    // 2. Depth == 0 or optional 16x16 tile skip mask -> unified early clear.
    Texture2D<float4> depthTex = ResourceDescriptorHeap[min(table_word_at(t0Base, 2752u), NULL_VIEW_SLOT)];
    float depth = depthTex.Load(int3(pix, 0)).x;
    bool doClear = (depth == 0.0f);
    if (!doClear)
    {
        uint cbTileBase;
        ByteAddressBuffer cbTile = open_cbv_word(table_word_at(t0Base, 3936u), cbTileBase);
        uint2 tileEnable = cbTile.Load2(min(cbTileBase + 2520u, RAW_MAX_OFFSET)); // +2512 .zw
        if ((tileEnable.x != 0u) & (tileEnable.y != 0u))
        {
            Texture2D<float4> tileMaskTex = ResourceDescriptorHeap[min(table_word_at(t0Base, 1792u), NULL_VIEW_SLOT)];
            doClear = (asuint(tileMaskTex.Load(int3(pix >> 4u, 0)).x) != 0u);
        }
    }

    if (doClear)
    {
        uint4 uavPack = t_tables.Load4(t1Base + 80u); // tab1 + 640, 672, 704, 736
        if (packFlag != 0u)
        {
            RWTexture2D<float4> outDiffP = ResourceDescriptorHeap[min(uavPack.w, NULL_VIEW_SLOT)];
            RWTexture2D<float4> outSpecP = ResourceDescriptorHeap[min(uavPack.x, NULL_VIEW_SLOT)];
            outDiffP[pix] = 0.0f;
            outSpecP[pix] = 0.0f;
        }
        else
        {
            RWTexture2D<float4> outDiffU = ResourceDescriptorHeap[min(uavPack.z, NULL_VIEW_SLOT)];
            RWTexture2D<float4> outSpecU = ResourceDescriptorHeap[min(uavPack.y, NULL_VIEW_SLOT)];
            outDiffU[pix] = 0.0f;
            outSpecU[pix] = 0.0f;
        }

        float clearDepth = asfloat(camBuf.Load(raw_off(camBase, 56u)));
        uint3 uavGbuf = t_tables.Load3(t1Base + 64u); // tab1 + 512, 544, 576
        RWTexture2D<float4> outLinearDepth = ResourceDescriptorHeap[min(uavGbuf.x, NULL_VIEW_SLOT)];
        RWTexture2D<float4> outNormalOct   = ResourceDescriptorHeap[min(uavGbuf.z, NULL_VIEW_SLOT)];
        outLinearDepth[pix] = clearDepth.xxxx;
        outNormalOct[pix]   = 0.0f;
        return;
    }

    // 3. Batch-load tab1 descriptor slots (6 Load4 + 1 Load3 replaces 27 scalar table loads).
    uint3 tab1_032 = t_tables.Load3(t1Base + 4u);  // +32 prevDepth, +64 gbufNorm, +96 curTrans
    uint4 tab1_128 = t_tables.Load4(t1Base + 16u); // +128 prevMeta, +160 prevSpec, +192 gbufRough, +224 halfDepthAo
    uint4 tab1_256 = t_tables.Load4(t1Base + 32u); // +256 giFlags,  +288 prevDiff, +320 prevHalf,  +352 curSpec
    uint4 tab1_384 = t_tables.Load4(t1Base + 48u); // +384 curHalf,  +416 prevTrans,+448 prevNorm,  +480 curDiff
    uint4 tab1_512 = t_tables.Load4(t1Base + 64u); // +512 outZ,     +544 outMeta,  +576 outNorm,   +608 outSpec2P
    uint4 tab1_640 = t_tables.Load4(t1Base + 80u); // +640 outSpecP, +672 outSpecU, +704 outDiffU,  +736 outDiffP
    uint4 tab1_768 = t_tables.Load4(t1Base + 96u); // +768 outSpecA, +800 outSpec2U,+832 outHalf,   +864 cbPrevVP

    const float2 uv = saturate((pixF + 0.5f) * screenParams.zw);

    // 4. Load current G-buffer, exposure, camera basis, and motion vector.
    Texture2D<float4> gbufNormTex  = ResourceDescriptorHeap[min(tab1_032.y, NULL_VIEW_SLOT)];
    Texture2D<float4> gbufRoughTex = ResourceDescriptorHeap[min(tab1_128.z, NULL_VIEW_SLOT)];
    Texture2D<float4> curDiffTex   = ResourceDescriptorHeap[min(tab1_384.w, NULL_VIEW_SLOT)];
    Texture2D<float4> gbufMatTex   = ResourceDescriptorHeap[min(table_word_at(t0Base, 1856u), NULL_VIEW_SLOT)];
    Texture2D<float4> mvTex        = ResourceDescriptorHeap[min(table_word_at(t0Base, 2080u), NULL_VIEW_SLOT)];

    uint expBase;
    ByteAddressBuffer expBuf = open_raw_word(table_word_at(t0Base, 736u), expBase);
    Texture2D<float4> giFlagsTex = ResourceDescriptorHeap[min(tab1_256.x, NULL_VIEW_SLOT)];
    uint giFlags = asuint(giFlagsTex.Load(int3(pix, 0)).y);
    bool hasSpec  = ((giFlags >> 2u) & 1u) != 0u;
    bool hasTrans = (giFlags & 8u) != 0u;
    float2 expCur = asfloat(expBuf.Load2(raw_off(expBase, 0u)));

    float3 normRGB   = gbufNormTex.Load(int3(pix, 0)).xyz;
    uint   roughWord = asuint(gbufRoughTex.Load(int3(pix, 0)).x);
    uint   matFlags  = asuint(gbufMatTex.Load(int3(pix, 0)).y);
    float3 curDiff   = curDiffTex.Load(int3(pix, 0)).xyz * expCur.x;
    float2 mv        = mvTex.SampleLevel(s0, uv, 0.0f).xy;

    float4 cam8    = asfloat(camBuf.Load4(raw_off(camBase, 8u)));
    float4 cam24   = asfloat(camBuf.Load4(raw_off(camBase, 24u)));
    float3 cam40   = asfloat(camBuf.Load3(raw_off(camBase, 40u)));
    float2 mvScale = asfloat(camBuf.Load2(raw_off(camBase, 76u)));

    // Decode 24-bit packed 12+12 octahedral normal.
    uint3 n8 = uint3(255.0f * normRGB);
    uint n24 = n8.x | (n8.y << 8u) | (n8.z << 16u);
    float2 octRaw = mad(0.000488400517f, float2(n24 & 4095u, (n24 >> 12u) & 4095u), -1.0f);
    float3 N = decode_oct(octRaw);

    // Decode roughness and material surface class (branchless).
    uint roughBits3 = (roughWord >> 4u) & 7u;
    uint roughBits4 = roughWord & 15u;
    bool roughBit7  = ((roughWord >> 7u) & 1u) != 0u;
    float rough3 = (float)roughBits3 * 0.142857149f;
    float rough4 = (float)roughBits4 * 0.0666666701f;

    uint matId3 = matFlags & 7u;
    uint matId2 = matFlags & 3u;
    bool isMat1 = (matId2 == 1u);
    bool isMat2 = (matId3 == 2u);
    bool isMat1Or2 = isMat1 | isMat2;
    uint surfaceClass = select(isMat1, 1u,
        select(isMat2, 2u,
        select((matId3 == 3u) | ((matFlags & 64u) != 0u), 3u, 0u)));

    // Reconstruct linear depth and view/world-relative position.
    float2 ndc = float2(mad(uv.x, 2.0f, -1.0f), mad(uv.y, -2.0f, 1.0f));
    float linearZ = cam8.x / ((cam8.y + 1.0f) - depth);
    float3 rayDir = float3(
        mad(cam8.z,  ndc.x, mad(cam8.w,  ndc.y, cam24.x)),
        mad(cam24.y, ndc.x, mad(cam24.z, ndc.y, cam24.w)),
        mad(cam40.x, ndc.x, mad(cam40.y, ndc.y, cam40.z)));
    float3 pos = rayDir * linearZ;

    // Reprojected UV and gather coordinates.
    float2 prevUV = mad(mvScale, mv, uv);
    float2 prevPixF = mad(screenParams.xy, prevUV, -0.5f);
    float2 gatherUV = (floor(prevPixF) + 1.0f) * screenParams.zw;

    // 5. Temporal reprojection and diffuse GI accumulation.
    float4 reprojW = 0.0f;
    float4 specW = 0.0f;
    float specCoverage = 0.0f;
    float3 diffOut = curDiff;
    float  blendFactor = 0.0f;
    float  transBlend = 0.0f;
    float  specHistFactor = 1.0f;
    int    effHistCount = 1;
    float  negMaxPrevDepth = asfloat(0x80000000u);
    float  prevExp = 0.0f;
    float2 travel = abs(prevPixF - float2(pix));
    bool shortMotion = max(travel.x,travel.y) >= 0.125f && all(travel < 2.0f);
    bool verifiedMotion = false;

    bool reprojInBounds = (enableReproj != 0u) &
        (abs(mad(prevUV.x, 2.0f, -1.0f)) < 1.0f) &
        (abs(mad(prevUV.y, -2.0f, 1.0f)) < 1.0f);

    if (reprojInBounds)
    {
        float2 cbMain256 = asfloat(cbMain.Load2(min(cbMainBase + 264u, RAW_MAX_OFFSET))); // +256 .zw
        float  depthRejSlow = asfloat(cbMain.Load(min(cbMainBase + 124u, RAW_MAX_OFFSET))); // +112 .w
        uint3 cbMain128 = cbMain.Load3(min(cbMainBase + 132u, RAW_MAX_OFFSET)); // +128 .yzw
        int   maxHistA = asint(cbMain128.x);
        int   maxHistB = asint(cbMain128.y);
        float normalRejParam = asfloat(cbMain128.z);
        Texture2D<float4> prevDepthTex = ResourceDescriptorHeap[min(tab1_032.x, NULL_VIEW_SLOT)];
        Texture2D<float4> prevMetaTex  = ResourceDescriptorHeap[min(tab1_128.x, NULL_VIEW_SLOT)];

        uint cbPrevVPBase;
        ByteAddressBuffer cbPrevVP = open_cbv_word(tab1_768.w, cbPrevVPBase);
        float4 signedPrevDepth = prevDepthTex.GatherRed(s0, gatherUV);
        // Both VP matrices contain the current jitter. For moving edges only,
        // recognize the R2 sequence in the current projection and recover its
        // previous sample. Phase zero has no unique predecessor. Keep prevUV
        // unshifted for camera motion and parallax, only move the history taps.
        [branch] if (shortMotion && linearZ > 0.0f &&
                     surfaceSupport(signedPrevDepth, prevPixF, linearZ) < 0.5f)
        {
            float2 jitter = asfloat(cbPrevVP.Load2(min(cbPrevVPBase + 96u, RAW_MAX_OFFSET)))
                          * screenParams.xy * float2(0.5f,-0.5f);
            const float2 stepR2 = float2(-0.24512233375f,-0.430159709f);
            // 4*stepR2.x modulo one is ~0.01951, injective over phases 1..50.
            float phase = round(frac(jitter.x*4.0f) / (1.0f + 4.0f*stepR2.x));
            float2 expected = frac(phase*stepR2 + 0.5f) - 0.5f;
            float2 candidate = prevPixF + jitter - (frac((phase-1.0f)*stepR2 + 0.5f) - 0.5f);
            [branch] if (phase >= 1.0f && phase <= 50.0f && all(abs(expected-jitter)<0.0001f)
                      && all(candidate>=0.0f) && all(candidate<maxCoord)
                      && all(abs(mvScale*screenParams.xy-1.0f)<0.0001f))
            {
                float2 shiftedUV = (floor(candidate)+1.0f)*screenParams.zw;
                float4 shiftedDepth = prevDepthTex.GatherRed(s0,shiftedUV);
                if (surfaceSupport(shiftedDepth,candidate,linearZ) > 0.75f)
                {
                    signedPrevDepth = shiftedDepth;
                    prevPixF = candidate;
                    gatherUV = shiftedUV;
                }
            }
        }
        float4 gPrevDepth = abs(signedPrevDepth);
        uint4  gPrevMeta  = asuint(prevMetaTex.GatherRed(s0, gatherUV));

        // Reproject current position through previous view-projection to gauge parallax speed.
        float4 r0 = asfloat(cbPrevVP.Load4(min(cbPrevVPBase + 416u, RAW_MAX_OFFSET)));
        float4 r1 = asfloat(cbPrevVP.Load4(min(cbPrevVPBase + 432u, RAW_MAX_OFFSET)));
        float4 r2 = asfloat(cbPrevVP.Load4(min(cbPrevVPBase + 448u, RAW_MAX_OFFSET)));
        float4 r3 = asfloat(cbPrevVP.Load4(min(cbPrevVPBase + 464u, RAW_MAX_OFFSET)));

        float3 clipXYW = pos.x * r0.xyw + pos.y * r1.xyw + pos.z * r2.xyw + r3.xyw;
        float2 clipNdc = clipXYW.xy / clipXYW.z;
        float du = mad(-0.5f, clipNdc.x, prevUV.x - 0.5f);
        float dv = prevUV.y - mad(clipNdc.y, -0.5f, 0.5f);
        float uvDiff = sqrt(du * du + dv * dv);
        float motionFactor = saturate(999.999939f * uvDiff);
        float normalMotionTerm = saturate(250.0f * uvDiff);

        float maxPrevDepth = max(max(gPrevDepth.w, gPrevDepth.z), max(gPrevDepth.x, gPrevDepth.y));
        negMaxPrevDepth = -maxPrevDepth;

        float  depthRejScale = select(motionFactor > 0.5f, cbMain256.x, depthRejSlow);
        float  depthBias = cbMain256.y;


        // Vectorized 4-tap bilateral reprojection weights (Gather order: .w=(0,0), .z=(1,0), .x=(0,1), .y=(1,1)).
        // Use the same footprint as gatherUV, including the negative half texel.
        int2 basePos = int2(floor(prevPixF));
        int2 maxCoordI = int2(maxCoord);
        bool x0Ok = (basePos.x >= 0) & (basePos.x <= maxCoordI.x);
        bool x1Ok = ((basePos.x + 1) >= 0) & ((basePos.x + 1) <= maxCoordI.x);
        bool y0Ok = (basePos.y >= 0) & (basePos.y <= maxCoordI.y);
        bool y1Ok = ((basePos.y + 1) >= 0) & ((basePos.y + 1) <= maxCoordI.y);
        bool4 tapValid = and(bool4(x0Ok & y1Ok, x1Ok & y1Ok, x1Ok & y0Ok, x0Ok & y0Ok), (gPrevDepth != 0.0f));

        float invSafeZ = 1.0f / max(9.99999975e-06f, linearZ);
        float4 dz = gPrevDepth - linearZ;
        float4 relDz = min(abs(dz), abs(dz + depthBias)) * invSafeZ;
        uint4  tapClass = gPrevMeta >> 6u;
        float4 tapRough2 = (float4)((gPrevMeta >> 4u) & 3u) * 0.333333343f;
        float4 tapHist = (float4)(gPrevMeta & 15u);

        float4 disocc = select(tapClass == surfaceClass, saturate(relDz * depthRejScale), 1.0f);
        float accNormalConf = 0.0f;
        float4 tapNormalDot = 0.0f;

        [branch] if (normalRejParam > 0.0f)
        {
            Texture2D<float4> prevNormTex = ResourceDescriptorHeap[min(tab1_384.z, NULL_VIEW_SLOT)];
            float4 gPrevNormX = prevNormTex.GatherRed(s0, gatherUV);
            float4 gPrevNormY = prevNormTex.GatherGreen(s0, gatherUV);
            float4 ex = mad(gPrevNormX, 2.0f, -1.0f);
            float4 ey = mad(gPrevNormY, 2.0f, -1.0f);
            float4 nz = 1.0f - abs(ex) - abs(ey);
            float4 t  = saturate(-nz);
            float4 ox = ex + select(ex >= 0.0f, -t, t);
            float4 oy = ey + select(ey >= 0.0f, -t, t);
            float4 invL = rsqrt(ox * ox + oy * oy + nz * nz);
            float4 ndot = (ox * N.x + oy * N.y + nz * N.z) * invL;
            tapNormalDot = ndot;
            disocc = select(ndot < 0.75f, 1.0f, disocc);

            float normalMotionScale = normalRejParam * normalMotionTerm;
            float4 nConf = select(tapValid, saturate(100.0f * ((0.00999999978f - normalMotionScale) + ndot)), 0.0f);
            float maxNConf = max(max(nConf.x, nConf.y), max(nConf.z, nConf.w));
            accNormalConf = select((surfaceClass - 1u) < 2u, maxNConf, select(any(tapValid), 1.0f, 0.0f));
        }

        float2 f = frac(prevPixF);
        float2 omf = 1.0f - f;
        float4 bilinW = float4(omf.x * f.y, f.x * f.y, f.x * omf.y, omf.x * omf.y);
        reprojW = select(tapValid, bilinW * (1.0f - disocc), 0.0f);

        float wSum = reprojW.x + reprojW.y + reprojW.z + reprojW.w;
        if (wSum > 0.0f)
        {
            float invWSum = 1.0f / wSum;
            reprojW *= invWSum;
            // Only negative depth marks a written primary specular sample.
            // Leave all other channels and fully valid footprints unchanged.
            bool4 specValid = signedPrevDepth < 0.0f;
            specW = select(specValid, reprojW, 0.0f);
            specCoverage = any(and(!specValid, reprojW > 0.0f))
                ? saturate(dot(specW, 1.0f.xxxx)) : 1.0f;

            float histSum = dot(reprojW, tapHist);
            int histCount = (int)mad(histSum, 1.0f, 0.5f) + 1;

            float4 depthPenalty = mad(-0.5f * saturate(64.0f * relDz), motionFactor, 1.0f);
            float reprojConf = dot(reprojW, depthPenalty) * accNormalConf;

            // Load previous exposure, previous diffuse history, and half-res bilateral AO.
            float3 cbMain512 = asfloat(cbMain.Load3(min(cbMainBase + 512u, RAW_MAX_OFFSET)));
            float  useRoughDisocc = asfloat(cbMain.Load(min(cbMainBase + 220u, RAW_MAX_OFFSET))); // +208 .w
            float  specHistScale  = asfloat(cbMain.Load(min(cbMainBase + 488u, RAW_MAX_OFFSET))); // +480 .z
            float2 cbMain400 = asfloat(cbMain.Load2(min(cbMainBase + 400u, RAW_MAX_OFFSET)));
            uint prevExpBase;
            ByteAddressBuffer prevExpBuf = open_raw_word(table_word_at(t0Base, 1216u), prevExpBase);
            prevExp = asfloat(prevExpBuf.Load(raw_off(prevExpBase, 0u)));

            Texture2D<float4> prevDiffTex = ResourceDescriptorHeap[min(tab1_256.y, NULL_VIEW_SLOT)];
            float4 gDiffR = prevDiffTex.GatherRed(s1, gatherUV);
            float4 gDiffG = prevDiffTex.GatherGreen(s1, gatherUV);
            float4 gDiffB = prevDiffTex.GatherBlue(s1, gatherUV);
            float3 prevDiff = weighted_gather_rgb(reprojW, gDiffR, gDiffG, gDiffB) * prevExp;


            float conf = reprojConf;
            bool bentDrop = false;
            bool bentAmbiguous = false;
            if (((matFlags & 23u) != 3u) & (useRoughDisocc > 0.0f) & !roughBit7 & (matId3 != 5u))
            {
                Texture2D<float4> halfDepthAoTex = ResourceDescriptorHeap[min(tab1_128.w, NULL_VIEW_SLOT)];
                float2 cbMain176 = asfloat(cbMain.Load2(min(cbMainBase + 184u, RAW_MAX_OFFSET))); // +176 .zw
                float4 gHalfZ = halfDepthAoTex.GatherGreen(s1, uv);
                float2 halfF = frac(mad(cbMain512.xy, uv, -0.5f));
                float2 halfOmf = 1.0f - halfF;
                float invSafeZ2 = 1.0f / max(0.00100000005f, linearZ);

                float4 halfPass = select(abs(gHalfZ - linearZ) * invSafeZ2 < 0.0500000007f, 1.0f, 0.0f);
                float4 hw = halfPass * float4(
                    halfF.y * halfOmf.x,
                    halfF.x * halfF.y,
                    halfF.x * halfOmf.y,
                    halfOmf.x * halfOmf.y);

                float halfAo = 1.0f;
                if (any(hw > 0.0f))
                {
                    float4 gHalfAo = halfDepthAoTex.GatherRed(s1, uv);
                    halfAo = dot(gHalfAo, hw) / (hw.x + hw.y + hw.z + hw.w);
                }

                float ao1 = saturate(halfAo);
                float ao2 = ao1 * ao1;
                float ao4 = ao2 * ao2;
                float prevRough2 = dot(reprojW, tapRough2);
                float invDenom = 1.0f / (cbMain176.x - cbMain176.y);
                invDenom = select(isinf(invDenom), abs(invDenom), invDenom);
                float roughRamp = saturate((abs(rough3 - prevRough2) - cbMain176.y) * invDenom);
                float roughMod = mad(cbMain512.z, rough3 - 1.0f, 1.0f);
                conf = (reprojConf * ao4) * roughRamp * roughMod;
                // Bits 4..6 encode the quantized projection of the bent normal.
                bentDrop = prevRough2 - rough3 > 0.55f && roughRamp < 0.125f;
                // A stored code j represents either 2*j or 2*j+1 in the
                // original 3-bit signal. Accept only the 4 vs 5 step boundary.
                float gap = abs(rough3 - prevRough2);
                bentAmbiguous = gap > 0.62f && gap < 0.72f && roughRamp < 0.125f;
            }

            float roughMod4 = select(isMat1Or2 & (cbMain400.x > 0.0f), mad(cbMain400.y, 1.0f - rough4, rough4), rough4);

            specHistFactor = specHistScale * roughMod4;
            effHistCount = min((int)max(1.0f, 16.0f * conf * specHistFactor), histCount);
            int clampedHist = min(select(isMat1Or2, maxHistB, maxHistA), effHistCount);
            blendFactor = 1.0f - (1.0f / (float)clampedHist);
            transBlend = blendFactor;

            // Only reuse a mature, well aligned tap of the same opaque surface.
            // Never promote the age. Another rejection next frame must win.
            [branch] if (bentAmbiguous && effHistCount == 1 && surfaceClass == 0u &&
                         hasSpec && roughBits4 == 15u && maxHistA >= 2 &&
                         all(abs(mv) < 0.125f) && all(abs(prevPixF - float2(pix)) < 0.125f))
            {
                int4 steps = int(roughBits3) - int4((gPrevMeta >> 4u) & 3u) * 2;
                bool4 border = or(steps == -4, steps == 5);
                bool4 trusted = and(and(tapHist >= 3.0f, tapNormalDot > 0.995f),
                                    abs(signedPrevDepth + linearZ) < 0.002f * linearZ);
                if (wSum > 0.75f && any(and(and(border, trusted), reprojW > 0.95f)))
                    blendFactor = 0.5f;
            }

            // Perceptually compressed HDR temporal blend for diffuse GI.
            float3 prevComp = select(prevDiff > 1.0f, sqrt(prevDiff), prevDiff);
            float3 curComp  = select(curDiff  > 1.0f, sqrt(curDiff),  curDiff);
            // Bit 7 means the gather lacked a positive weight. Its fallback
            // can still return light, so test the actual diffuse signal.
            float diffuseWeight = blendFactor;
            // Only reuse mature taps from this face. Check unnormalised
            // coverage too: a lone surviving tap can have reprojW == 1.
            [branch] if (shortMotion && hasSpec && surfaceClass == 0u &&
                         effHistCount == 1 && roughBits4 == 15u && maxHistA >= 2 &&
                         normalRejParam > 0.0f && wSum > 0.75f)
            {
                bool4 same = and(and(tapValid, tapClass == surfaceClass),
                    and(tapHist >= 3.0f, and(tapNormalDot > 0.995f,
                        abs(signedPrevDepth + linearZ) < 0.002f * linearZ)));
                float4 mature = select(same, bilinW, 0.0f);
                float weight = dot(mature, 1.0f.xxxx);
                verifiedMotion = weight > 0.75f && dot(reprojW, select(same,1.0f,0.0f)) > 0.95f;
                float oldVis = dot(mature,tapRough2);
                float lum = dot(curDiff,LUMA_WEIGHTS);
                [branch] if (verifiedMotion && oldVis > (rough3 + 0.55f)*weight &&
                             lum >= 0.0f && lum < 0.5f * dot(prevDiff,LUMA_WEIGHTS))
                {
                    // Require independent visibility support, never borrow
                    // neighbour radiance. Keep the original reset and age.
                    static const int2 cross2[4] = {int2(-2,0),int2(2,0),int2(0,-2),int2(0,2)};
                    uint support = 0u;
                    [unroll] for (uint j=0; j<4; ++j)
                    {
                        int2 q = int2(pix)+cross2[j];
                        uint word = asuint(gbufRoughTex.Load(int3(q,0)).x);
                        float z = depthTex.Load(int3(q,0)).x;
                        float den = cam8.y + 1.0f - z;
                        uint3 bytes = uint3(255.0f*gbufNormTex.Load(int3(q,0)).xyz);
                        uint packed = bytes.x | (bytes.y<<8u) | (bytes.z<<16u);
                        float3 face = decode_oct(mad(0.000488400517f,float2(packed&4095u,packed>>12u),-1.0f));
                        support += uint(all(q>=0) && all(q<=int2(maxCoord)) && z>0 &&
                            abs(cam8.x-den*linearZ)<0.01f*abs(den*linearZ) &&
                            dot(face,N)>0.99f && ((word>>4u)&7u)>=roughBits3+2u);
                    }
                    if (support>=2u) diffuseWeight=0.33333334f;
                }
            }
            // A disappearing bent-normal term can reject otherwise consistent GI
            // on a static rail. Keep the actual age at 1 so this cannot persist.
            [branch] if (bentDrop && blendFactor == 0.0f && effHistCount == 1 && roughBits4 == 15u && histSum >= 1.99f)
            {
                float y = dot(curDiff, LUMA_WEIGHTS);
                if (y > 0.0f && y < 0.5f * dot(prevDiff, LUMA_WEIGHTS) &&
                    all(abs(mv) < 0.125f) && wSum > 0.75f &&
                    dot(reprojW, tapNormalDot) > 0.99f &&
                    dot(reprojW, abs(dz)) < 0.002f * linearZ)
                    diffuseWeight = 0.33333334f;
            }
            [branch] if ((roughWord & 127u) == 127u && effHistCount >= 15 && clampedHist >= 12)
            {
                float currY = dot(curDiff, LUMA_WEIGHTS);
                float prevY = dot(prevDiff, LUMA_WEIGHTS);
                [branch] if (currY < 0.5f * prevY && all(abs(mv) < 0.125f) &&
                             wSum > 0.75f && dot(reprojW, abs(dz)) < 0.005f * linearZ)
                {
                    float protection = 0.75f;
                    [branch] if (!all(curDiff == 0.0f))
                    {
                        // Test same-depth current lighting without mixing any neighbour colour.
                        static const int2 offsets[4] = {int2(-4,0),int2(4,0),int2(0,-4),int2(0,4)};
                        uint votes = 0u;
                        [unroll] for (uint j = 0u; j < 4u; ++j)
                        {
                            int2 q = int2(pix) + offsets[j];
                            float nd = depthTex.Load(int3(q,0)).x;
                            float ny = dot(curDiffTex.Load(int3(q,0)).xyz, LUMA_WEIGHTS) * expCur.x;
                            float denom = cam8.y + 1.0f - nd;
                            bool sameDepth = abs(cam8.x - denom * linearZ) < 0.012f * abs(denom * linearZ);
                            votes += uint(all(q >= 0) && all(q <= int2(maxCoord)) && nd > 0.0f && sameDepth && ny > 0.70f * prevY);
                        }
                        protection = select(votes >= 2u, 0.75f, select(votes == 1u, 0.50f, 0.0f));
                    }
                    // Age 14 disarms protection on the next frame of a sustained dip.
                    if (protection > 0.0f)
                    {
                        if (histSum > 14.5f)
                            diffuseWeight = lerp(blendFactor, 1.0f, protection);
                        effHistCount = 14;
                    }
                }
            }
            float3 blended  = lerp(curComp, prevComp, diffuseWeight);
            diffOut = select(blended > 1.0f, blended * blended, blended);
        }
    }

    // 6. Store diffuse GI, signed linear depth, octahedral normal, and packed history metadata.
    float3 diffFinal = diffOut * expCur.y;

    if (packFlag != 0u)
    {
        RWTexture2D<float4> outDiffP = ResourceDescriptorHeap[min(tab1_640.w, NULL_VIEW_SLOT)];
        outDiffP[pix] = asfloat(pack_rgb9e5(diffFinal)).xxxx;
    }
    else
    {
        RWTexture2D<float4> outDiffU = ResourceDescriptorHeap[min(tab1_640.z, NULL_VIEW_SLOT)];
        outDiffU[pix] = float4(diffFinal, 0.0f);
    }

    RWTexture2D<float4> outLinearDepth = ResourceDescriptorHeap[min(tab1_512.x, NULL_VIEW_SLOT)];
    RWTexture2D<float4> outMeta        = ResourceDescriptorHeap[min(tab1_512.y, NULL_VIEW_SLOT)];
    RWTexture2D<float4> outNormalOct   = ResourceDescriptorHeap[min(tab1_512.z, NULL_VIEW_SLOT)];

    outLinearDepth[pix] = select(hasSpec, -linearZ, linearZ).xxxx;
    outNormalOct[pix]   = float4(encode_oct_unorm(N), 0.0f, 0.0f);

    // For b in [0,7], b >> 1 equals round(3*b/7). Truncation biases
    // reprojected visibility downward and can spuriously reject history.
    uint rough2Packed = roughBits3 >> 1u;
    uint metaWord = (surfaceClass << 6u) | (rough2Packed << 4u) | (uint)min(15, effHistCount);
    outMeta[pix] = asfloat(metaWord).xxxx;

    // Lazily compute shared tonemap parameters and view-ray alignment only when needed.
    uint cbTonemapBase;
    ByteAddressBuffer cbTonemap = open_cbv_word(table_word_at(t0Base, 3840u), cbTonemapBase);
    uint packSpecFlag = cbTonemap.Load(min(cbTonemapBase + 672u, RAW_MAX_OFFSET));

    float tonemapScale = 0.0f;
    float viewAlign = 0.0f;
    if (hasSpec | (hasTrans & (blendFactor > 0.0f)))
    {
        Texture2D<float4> expLutTex = ResourceDescriptorHeap[min(table_word_at(t0Base, 2560u), NULL_VIEW_SLOT)];
        tonemapScale = asfloat(cbTonemap.Load(min(cbTonemapBase + 144u, RAW_MAX_OFFSET))) * expLutTex.Load(int3(0, 0, 0)).x;

        if (blendFactor > 0.0f)
        {
            float3 pr0 = asfloat(cbMain.Load3(min(cbMainBase + 336u, RAW_MAX_OFFSET)));
            float3 pr1 = asfloat(cbMain.Load3(min(cbMainBase + 352u, RAW_MAX_OFFSET)));
            float3 pr2 = asfloat(cbMain.Load3(min(cbMainBase + 368u, RAW_MAX_OFFSET)));
            float2 prevNdc = float2(mad(prevUV.x, 2.0f, -1.0f), mad(prevUV.y, -2.0f, 1.0f));
            float3 prevRay = float3(
                mad(pr0.x, prevNdc.x, mad(pr0.y, prevNdc.y, pr0.z)),
                mad(pr1.x, prevNdc.x, mad(pr1.y, prevNdc.y, pr1.z)),
                mad(pr2.x, prevNdc.x, mad(pr2.y, prevNdc.y, pr2.z)));
            float3 prevDir = normalize(prevRay * negMaxPrevDepth);
            float3 curDir  = normalize(pos);
            viewAlign = saturate((-dot(curDir, prevDir) - 0.995000005f) * 200.000198f);
        }
    }

    // 7. Specular GI temporal accumulation.
    if (hasSpec)
    {
        Texture2D<float4> curSpecTex = ResourceDescriptorHeap[min(tab1_256.w, NULL_VIEW_SLOT)];
        float3 curSpec = curSpecTex.Load(int3(pix, 0)).xyz * expCur.x;
        float3 tmSpec  = tonemap_fwd(curSpec, tonemapScale);

        if (blendFactor > 0.0f && specCoverage > 0.0f)
        {
            Texture2D<float4> prevSpecTex = ResourceDescriptorHeap[min(tab1_128.y, NULL_VIEW_SLOT)];
            float4 gSpecR = prevSpecTex.GatherRed(s1, gatherUV);
            float4 gSpecG = prevSpecTex.GatherGreen(s1, gatherUV);
            float4 gSpecB = prevSpecTex.GatherBlue(s1, gatherUV);
            // Condition the colour on valid taps, then fade history in the
            // same tonemapped domain as the original temporal blend.
            float3 prevSpec = weighted_gather_rgb(specW, gSpecR, gSpecG, gSpecB)
                            * (prevExp / max(specCoverage, 1.0e-8f));
            float3 tmPrevSpec = tonemap_fwd(prevSpec, tonemapScale);
            tmSpec = lerp(tmSpec, tmPrevSpec, (blendFactor * specHistFactor) * viewAlign * specCoverage);
        }

        // Bits 4..6 are bent-normal visibility. On a static surface its sudden
        // rise can reset specular history and pass an isolated firefly through.
        // Validate the same texel independently of the bilateral tap weights.
        // Keep the reset and current hue. A sustained change passes next frame.
        else if (reprojInBounds && effHistCount == 1 && surfaceClass == 0u &&
                          roughWord == 127u && ((all(abs(mv) < 0.125f) &&
                          all(abs(prevUV-uv) * screenParams.xy < 0.25f)) ||
                          (verifiedMotion && all(abs(frac(prevPixF+0.5f)-0.5f)<0.125f))))
        {
            int2 refPix = verifiedMotion ? int2(floor(prevPixF+0.5f)) : int2(pix);
            Texture2D<float4> oldMetaTex = ResourceDescriptorHeap[min(tab1_128.x, NULL_VIEW_SLOT)];
            Texture2D<float4> oldDepthTex = ResourceDescriptorHeap[min(tab1_032.x, NULL_VIEW_SLOT)];
            uint oldMeta = asuint(oldMetaTex.Load(int3(refPix,0)).x);
            float oldDepth = oldDepthTex.Load(int3(refPix,0)).x;
            [branch] if ((oldMeta >> 4u) <= 1u && (oldMeta & 15u) >= 3u &&
                         oldDepth < 0.0f && abs(oldDepth + linearZ) < 0.002f * linearZ)
            {
                Texture2D<float4> oldNormTex = ResourceDescriptorHeap[min(tab1_384.z, NULL_VIEW_SLOT)];
                float3 oldN = decode_oct(oldNormTex.Load(int3(refPix,0)).xy * 2.0f - 1.0f);
                Texture2D<float4> oldSpecTex = ResourceDescriptorHeap[min(tab1_128.y, NULL_VIEW_SLOT)];
                uint oldExpBase;
                ByteAddressBuffer oldExpBuf = open_raw_word(table_word_at(t0Base, 1216u), oldExpBase);
                float3 prevSpec = oldSpecTex.Load(int3(refPix,0)).xyz * asfloat(oldExpBuf.Load(raw_off(oldExpBase, 0u)));
                float y = dot(curSpec, LUMA_WEIGHTS);
                float y0 = dot(prevSpec, LUMA_WEIGHTS);
                [branch] if (dot(oldN, N) > 0.995f && y0 > 0.0f && y > 8.0f * y0)
                {
                    // Same-depth neighbours vote only. Never copy their colours.
                    static const int2 delta[4] = {int2(-3,0),int2(3,0),int2(0,-3),int2(0,3)};
                    uint dark = 0;
                    [unroll] for (uint j=0; j<4; ++j)
                    {
                        int2 q = int2(pix) + delta[j];
                        float z = depthTex.Load(int3(q,0)).x;
                        float den = cam8.y + 1.0f - z;
                        float n = dot(curSpecTex.Load(int3(q,0)).xyz, LUMA_WEIGHTS) * expCur.x;
                        bool same = abs(cam8.x - den * linearZ) < 0.012f * abs(den * linearZ);
                        dark += uint(all(q >= 0) && all(q <= int2(maxCoord)) && z > 0 && same && n > 0 && n < 0.3f * y);
                    }
                    if (dark >= (verifiedMotion ? 3u : 2u))
                    {
                        float fade = saturate(2.0f - 16.0f * y0 / y);
                        tmSpec = tonemap_fwd(curSpec * (1.0f - 0.5f * fade), tonemapScale);
                    }
                }
            }
        }
        float3 specFinal = tonemap_inv(tmSpec, tonemapScale) * expCur.y;

        if (packSpecFlag != 0u)
        {
            RWTexture2D<float4> outSpec2P = ResourceDescriptorHeap[min(tab1_512.w, NULL_VIEW_SLOT)];
            outSpec2P[pix] = asfloat(pack_rgb9e5(specFinal)).xxxx;
        }
        else
        {
            RWTexture2D<float4> outSpec2U = ResourceDescriptorHeap[min(tab1_768.y, NULL_VIEW_SLOT)];
            outSpec2U[pix] = float4(specFinal, 0.0f);
        }

        RWTexture2D<float4> outSpecAlways = ResourceDescriptorHeap[min(tab1_768.x, NULL_VIEW_SLOT)];
        outSpecAlways[pix] = float4(specFinal, 0.0f);
    }

    // 8. Secondary specular / translucent GI temporal accumulation.
    float3 transFinal = 0.0f;
    if (hasTrans)
    {
        Texture2D<float4> curTransTex = ResourceDescriptorHeap[min(tab1_032.z, NULL_VIEW_SLOT)];
        float3 transVal = curTransTex.Load(int3(pix, 0)).xyz * expCur.x;

        if (transBlend > 0.0f)
        {
            Texture2D<float4> prevTransTex = ResourceDescriptorHeap[min(tab1_384.y, NULL_VIEW_SLOT)];
            float4 gTR = prevTransTex.GatherRed(s1, gatherUV);
            float4 gTG = prevTransTex.GatherGreen(s1, gatherUV);
            float4 gTB = prevTransTex.GatherBlue(s1, gatherUV);
            float4 tw = select((gTR + gTG + gTB) > 0.0f, reprojW, 0.0f);
            float twSum = tw.x + tw.y + tw.z + tw.w;
            if (twSum > 0.0f)
            {
                float3 prevTransRaw = weighted_gather_rgb(tw, gTR, gTG, gTB) / twSum;
                if (any(prevTransRaw > 0.0f))
                {
                    float3 tmTrans     = tonemap_fwd(transVal, tonemapScale);
                    float3 tmPrevTrans = tonemap_fwd(prevTransRaw * prevExp, tonemapScale);
                    tmTrans = lerp(tmTrans, tmPrevTrans, (transBlend * specHistFactor) * viewAlign);
                    transVal = tonemap_inv(tmTrans, tonemapScale);
                }
            }
        }

        transFinal = transVal * expCur.y;
    }

    if (packSpecFlag != 0u)
    {
        RWTexture2D<float4> outSpecP = ResourceDescriptorHeap[min(tab1_640.x, NULL_VIEW_SLOT)];
        outSpecP[pix] = select(hasTrans, asfloat(pack_rgb9e5(transFinal)).xxxx, 0.0f);
    }
    else
    {
        RWTexture2D<float4> outSpecU = ResourceDescriptorHeap[min(tab1_640.y, NULL_VIEW_SLOT)];
        outSpecU[pix] = float4(transFinal, 0.0f);
    }

    // 9. Half-resolution 6-5-5 temporal accumulation (even pixels only).
    if (((pix.x | pix.y) & 1u) == 0u)
    {
        uint2 halfPix = pix >> 1u;
        Texture2D<float4> curHalfTex = ResourceDescriptorHeap[min(tab1_384.x, NULL_VIEW_SLOT)];
        uint cur16 = asuint(curHalfTex.Load(int3(halfPix, 0)).x);
        uint packed16 = cur16 & 65535u;

        [branch] if ((blendFactor != 0.0f) & (saturate(prevUV.x) == prevUV.x) & (saturate(prevUV.y) == prevUV.y))
        {
            uint2 prevHalfPix = min(uint2(round(prevPixF * 0.5f)), uint2(maxCoord) >> 1u);
            Texture2D<float4> prevHalfTex = ResourceDescriptorHeap[min(tab1_256.z, NULL_VIEW_SLOT)];
            uint prev16 = asuint(prevHalfTex.Load(int3(prevHalfPix, 0)).x);
            // Work directly in 6/5/5 codes. Truncating the blended value
            // always favoured decreases. Round the unsigned step instead.
            int3 c = int3(cur16 & 63u, (cur16 >> 6u) & 31u, (cur16 >> 11u) & 31u);
            int3 p = int3(prev16 & 63u, (prev16 >> 6u) & 31u, (prev16 >> 11u) & 31u);
            int3 delta = c - p;
            int3 gap = abs(delta);
            // Keep a one-code deadband for mature history to suppress
            // quantization chatter, but never stall multiple codes away.
            int3 advance = int3(mad(float3(gap), saturate(1.0f - blendFactor), 0.5f));
            advance = max(advance, int3(gap > 1));
            uint3 result = uint3(p + select(delta < 0, -advance, advance));
            packed16 = result.x | (result.y << 6u) | (result.z << 11u);
        }

        RWTexture2D<float4> outHalfTex = ResourceDescriptorHeap[min(tab1_768.z, NULL_VIEW_SLOT)];
        outHalfTex[halfPix] = asfloat(packed16).xxxx;
    }
}
