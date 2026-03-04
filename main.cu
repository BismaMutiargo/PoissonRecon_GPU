#include <cstdio>
#include <bitset>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <limits>
#include <string>
#include <vector>
#include <algorithm>
#include <unordered_map>
#include <unordered_set>
#include "Geometry.cuh"
#include "OctNode.cuh"
#include "cuda.h"
#include "cuda_runtime.h"
#include "PointStream.cuh"
#include "CmdLineParser.cuh"
#include "Debug.cuh"
#include "thrust/host_vector.h"
#include "thrust/device_vector.h"
#include "thrust/async/reduce.h"
#include "thrust/scan.h"
#include "thrust/sort.h"
#include "thrust/copy.h"
#include "thrust/execution_policy.h"
#include "Hash.cuh"
#include "PPolynomial.cuh"
#include "FunctionData.cuh"
#include "BinaryNode.cuh"
#include "ConfirmedPPolynomial.cuh"
#include "ConfirmedSparseMatrix.cuh"
#include "CG_CUDA.cuh"
#include "MarchingCubes.cuh"
#include "iomanip"

#define FORCE_UNIT_NORMALS 1


__device__ __host__ int qpow(int p,int q) {
    int res=1;
    while(q) {
        if(q&1) res *= p;
        q>>=1;
        p*=p;
    }
    return res;
}

//#define FORCE_UNIT_NORMALS 1
__global__ void outputDeviceArray(Point3D<float> *d_addr,int size) {
    printf("print array:\n");
    for(int i=0;i<size;++i) {
        printf("%f %f %f\n",d_addr[i].coords[0],d_addr[i].coords[1],d_addr[i].coords[2]);
    }
}

__global__ void outputDeviceArray(int *d_addr,int size) {
    printf("print array:\n");
    for(int i=0;i<size;++i) {
        printf("%d\n",d_addr[i]);
    }
}

__global__ void outputDeviceArray(float *d_addr,int size) {
    printf("print array:\n");
    for(int i=0;i<size;++i) {
        printf("%f\n",d_addr[i]);
    }
}

//__constant__ double EPSILON=float(1e-6);
#define EPSILON float(1e-6)
//__constant__ float ROUND_EPS=float(1e-5);
#define ROUND_EPS float(1e-5)
//__constant__ int maxDepth=9;
#ifndef MAX_DEPTH
#define MAX_DEPTH 9
#endif
#define maxDepth MAX_DEPTH
//__constant__ int markOffset=31;
#define markOffset 31
//__constant__ int resolution=1023;
#define resolution (1<<(maxDepth+1))-1
//#define resolution 511

#define stackCapacity 2000

#define convTimes 2

__constant__ int LUTparent[8][27]={
        {0,1,1,3,4,4,3,4,4,9,10,10,12,13,13,12,13,13,9,10,10,12,13,13,12,13,13},
        {1,1,2,4,4,5,4,4,5,10,10,11,13,13,14,13,13,14,10,10,11,13,13,14,13,13,14},
        {3,4,4,3,4,4,6,7,7,12,13,13,12,13,13,15,16,16,12,13,13,12,13,13,15,16,16},
        {4,4,5,4,4,5,7,7,8,13,13,14,13,13,14,16,16,17,13,13,14,13,13,14,16,16,17},
        {9,10,10,12,13,13,12,13,13,9,10,10,12,13,13,12,13,13,18,19,19,21,22,22,21,22,22},
        {10,10,11,13,13,14,13,13,14,10,10,11,13,13,14,13,13,14,19,19,20,22,22,23,22,22,23},
        {12,13,13,12,13,13,15,16,16,12,13,13,12,13,13,15,16,16,21,22,22,21,22,22,24,25,25},
        {13,13,14,13,13,14,16,16,17,13,13,14,13,13,14,16,16,17,22,22,23,22,22,23,25,25,26}
};
__constant__ int LUTchild[8][27]={
        {7,6,7,5,4,5,7,6,7,3,2,3,1,0,1,3,2,3,7,6,7,5,4,5,7,6,7},
        {6,7,6,4,5,4,6,7,6,2,3,2,0,1,0,2,3,2,6,7,6,4,5,4,6,7,6},
        {5,4,5,7,6,7,5,4,5,1,0,1,3,2,3,1,0,1,5,4,5,7,6,7,5,4,5},
        {4,5,4,6,7,6,4,5,4,0,1,0,2,3,2,0,1,0,4,5,4,6,7,6,4,5,4},
        {3,2,3,1,0,1,3,2,3,7,6,7,5,4,5,7,6,7,3,2,3,1,0,1,3,2,3},
        {2,3,2,0,1,0,2,3,2,6,7,6,4,5,4,6,7,6,2,3,2,0,1,0,2,3,2},
        {1,0,1,3,2,3,1,0,1,5,4,5,7,6,7,5,4,5,1,0,1,3,2,3,1,0,1},
        {0,1,0,2,3,2,0,1,0,4,5,4,6,7,6,4,5,4,0,1,0,2,3,2,0,1,0}
};

const int markOffset_h=31;
const int maxDepth_h=maxDepth;
#define normalize 0
using EncodedIndex = long long;

struct RuntimeOptions {
    std::string inputPath = "/home/bismasimtech/Downloads/engine/cloudply3.ply";
    std::string outputPath = "/home/bismasimtech/Downloads/engine/bunny_2.ply";
    float scaleFactor = 1.25f;
    bool noSubdivide = false;
    bool clampDx = false;
    float clampDxAbs = 0.0f;
    bool clampField = false;
    float clampFieldAbs = 0.0f;
    int smoothSolutionPasses = 0;
    float smoothSolutionBlend = 0.25f;
    int smoothFieldPasses = 0;
    float smoothFieldBlend = 0.35f;
    int requestedDepth = maxDepth_h;
    std::string isoMode = "trimmed";
    float isoTrimFraction = 0.02f;
    int stabilizeFieldPasses = 0;
    float stabilizeFieldThreshold = 0.0f;
    float stabilizeFieldConsensus = 0.75f;
    int fillHolesMaxLoop = 0;
};

struct DeviceArrayStats {
    float minValue = 0.0f;
    float maxValue = 0.0f;
    double meanValue = 0.0;
    int nanCount = 0;
    int infCount = 0;
    int clampCount = 0;
};

const float MC_FIELD_EPS = 1e-3f;
const double TRIANGLE_AREA2_EPS = 1e-16;

static void PrintUsage(const char* program) {
    printf("Usage: %s [options]\n", program);
    printf("  --input <path>            Input point cloud file\n");
    printf("  --output <path>           Output PLY file\n");
    printf("  --scale <float>           Bounding-box padding scale factor (default 1.25)\n");
    printf("  --depth <int>             Requested depth. Current binary is compiled for depth %d\n", maxDepth_h);
    printf("  --no-subdivide            Export only the base extraction mesh\n");
    printf("  --clamp-solution <float>  Clamp |d_x| to this value after CG\n");
    printf("  --clamp-field <float>     Clamp implicit field values before extraction\n");
    printf("  --smooth-solution-passes <int>  Number of finest-level d_x smoothing passes\n");
    printf("  --smooth-solution-blend <float> Blend for d_x smoothing in [0,1]\n");
    printf("  --smooth-field-passes <int>     Number of local vvalue smoothing passes\n");
    printf("  --smooth-field-blend <float>    Blend for vvalue smoothing in [0,1]\n");
    printf("  --iso-mode <mean|median|trimmed>  Isovalue estimator (default trimmed)\n");
    printf("  --iso-trim <float>            Trim fraction for trimmed isovalue in [0,0.49]\n");
    printf("  --stabilize-field-passes <int>  Near-zero sign stabilization passes for vvalue\n");
    printf("  --stabilize-field-threshold <float>  Only stabilize |vvalue| below this threshold\n");
    printf("  --stabilize-field-consensus <float>  Required neighbor sign agreement in [0.5,1]\n");
    printf("  --fill-holes-max-loop <int>  Fill closed boundary loops up to this edge count after extraction\n");
    printf("  --help                    Show this message\n");
}

static bool ParseIntArg(const char* text, int& out) {
    if(!text || !*text) return false;
    char* end = NULL;
    long value = strtol(text, &end, 10);
    if(!end || *end) return false;
    out = int(value);
    return true;
}

static bool ParseFloatArg(const char* text, float& out) {
    if(!text || !*text) return false;
    char* end = NULL;
    float value = strtof(text, &end);
    if(!end || *end) return false;
    out = value;
    return true;
}

static bool ParseArgs(int argc, char** argv, RuntimeOptions& options) {
    for(int i=1;i<argc;++i){
        const char* arg = argv[i];
        if(!strcmp(arg, "--help")){
            PrintUsage(argv[0]);
            return false;
        } else if(!strcmp(arg, "--input")){
            if(i+1 >= argc){
                fprintf(stderr, "--input requires a path\n");
                return false;
            }
            options.inputPath = argv[++i];
        } else if(!strcmp(arg, "--output")){
            if(i+1 >= argc){
                fprintf(stderr, "--output requires a path\n");
                return false;
            }
            options.outputPath = argv[++i];
        } else if(!strcmp(arg, "--scale")){
            if(i+1 >= argc || !ParseFloatArg(argv[++i], options.scaleFactor)){
                fprintf(stderr, "--scale requires a float\n");
                return false;
            }
        } else if(!strcmp(arg, "--depth")){
            if(i+1 >= argc || !ParseIntArg(argv[++i], options.requestedDepth)){
                fprintf(stderr, "--depth requires an integer\n");
                return false;
            }
            if(options.requestedDepth != maxDepth_h){
                fprintf(stderr, "This binary is compiled with maxDepth=%d. Rebuild to change depth.\n", maxDepth_h);
                return false;
            }
        } else if(!strcmp(arg, "--no-subdivide")){
            options.noSubdivide = true;
        } else if(!strcmp(arg, "--clamp-solution")){
            if(i+1 >= argc || !ParseFloatArg(argv[++i], options.clampDxAbs) || options.clampDxAbs <= 0.0f){
                fprintf(stderr, "--clamp-solution requires a positive float\n");
                return false;
            }
            options.clampDx = true;
        } else if(!strcmp(arg, "--clamp-field")){
            if(i+1 >= argc || !ParseFloatArg(argv[++i], options.clampFieldAbs) || options.clampFieldAbs <= 0.0f){
                fprintf(stderr, "--clamp-field requires a positive float\n");
                return false;
            }
            options.clampField = true;
        } else if(!strcmp(arg, "--smooth-solution-passes")){
            if(i+1 >= argc || !ParseIntArg(argv[++i], options.smoothSolutionPasses) || options.smoothSolutionPasses < 0){
                fprintf(stderr, "--smooth-solution-passes requires a non-negative integer\n");
                return false;
            }
        } else if(!strcmp(arg, "--smooth-solution-blend")){
            if(i+1 >= argc || !ParseFloatArg(argv[++i], options.smoothSolutionBlend) ||
               options.smoothSolutionBlend < 0.0f || options.smoothSolutionBlend > 1.0f){
                fprintf(stderr, "--smooth-solution-blend requires a float in [0,1]\n");
                return false;
            }
        } else if(!strcmp(arg, "--smooth-field-passes")){
            if(i+1 >= argc || !ParseIntArg(argv[++i], options.smoothFieldPasses) || options.smoothFieldPasses < 0){
                fprintf(stderr, "--smooth-field-passes requires a non-negative integer\n");
                return false;
            }
        } else if(!strcmp(arg, "--smooth-field-blend")){
            if(i+1 >= argc || !ParseFloatArg(argv[++i], options.smoothFieldBlend) ||
               options.smoothFieldBlend < 0.0f || options.smoothFieldBlend > 1.0f){
                fprintf(stderr, "--smooth-field-blend requires a float in [0,1]\n");
                return false;
            }
        } else if(!strcmp(arg, "--iso-mode")){
            if(i+1 >= argc){
                fprintf(stderr, "--iso-mode requires one of: mean, median, trimmed\n");
                return false;
            }
            options.isoMode = argv[++i];
            if(options.isoMode != "mean" && options.isoMode != "median" && options.isoMode != "trimmed"){
                fprintf(stderr, "--iso-mode requires one of: mean, median, trimmed\n");
                return false;
            }
        } else if(!strcmp(arg, "--iso-trim")){
            if(i+1 >= argc || !ParseFloatArg(argv[++i], options.isoTrimFraction) ||
               options.isoTrimFraction < 0.0f || options.isoTrimFraction >= 0.5f){
                fprintf(stderr, "--iso-trim requires a float in [0,0.49]\n");
                return false;
            }
        } else if(!strcmp(arg, "--stabilize-field-passes")){
            if(i+1 >= argc || !ParseIntArg(argv[++i], options.stabilizeFieldPasses) || options.stabilizeFieldPasses < 0){
                fprintf(stderr, "--stabilize-field-passes requires a non-negative integer\n");
                return false;
            }
        } else if(!strcmp(arg, "--stabilize-field-threshold")){
            if(i+1 >= argc || !ParseFloatArg(argv[++i], options.stabilizeFieldThreshold) || options.stabilizeFieldThreshold < 0.0f){
                fprintf(stderr, "--stabilize-field-threshold requires a non-negative float\n");
                return false;
            }
        } else if(!strcmp(arg, "--stabilize-field-consensus")){
            if(i+1 >= argc || !ParseFloatArg(argv[++i], options.stabilizeFieldConsensus) ||
               options.stabilizeFieldConsensus < 0.5f || options.stabilizeFieldConsensus > 1.0f){
                fprintf(stderr, "--stabilize-field-consensus requires a float in [0.5,1]\n");
                return false;
            }
        } else if(!strcmp(arg, "--fill-holes-max-loop")){
            if(i+1 >= argc || !ParseIntArg(argv[++i], options.fillHolesMaxLoop) || options.fillHolesMaxLoop < 0){
                fprintf(stderr, "--fill-holes-max-loop requires a non-negative integer\n");
                return false;
            }
        } else {
            fprintf(stderr, "Unknown argument: %s\n", arg);
            PrintUsage(argv[0]);
            return false;
        }
    }
    if(options.scaleFactor <= 0.0f){
        fprintf(stderr, "--scale must be positive\n");
        return false;
    }
    return true;
}

static DeviceArrayStats AnalyzeHostArray(float* values,int count,float clampAbs,bool doClamp) {
    DeviceArrayStats stats;
    if(count <= 0) return stats;
    stats.minValue = std::numeric_limits<float>::infinity();
    stats.maxValue = -std::numeric_limits<float>::infinity();
    double sum = 0.0;
    for(int i=0;i<count;++i){
        float value = values[i];
        bool changed = false;
        if(std::isnan(value)){
            ++stats.nanCount;
            if(doClamp){
                value = 0.0f;
                changed = true;
            } else {
                continue;
            }
        } else if(!std::isfinite(value)){
            ++stats.infCount;
            if(doClamp){
                value = value > 0.0f ? clampAbs : -clampAbs;
                changed = true;
            }
        }
        if(doClamp){
            if(value > clampAbs){
                value = clampAbs;
                changed = true;
            } else if(value < -clampAbs){
                value = -clampAbs;
                changed = true;
            }
            if(changed){
                values[i] = value;
                ++stats.clampCount;
            }
        }
        if(value < stats.minValue) stats.minValue = value;
        if(value > stats.maxValue) stats.maxValue = value;
        sum += value;
    }
    if(!std::isfinite(stats.minValue)) stats.minValue = 0.0f;
    if(!std::isfinite(stats.maxValue)) stats.maxValue = 0.0f;
    stats.meanValue = sum / double(count);
    return stats;
}

static DeviceArrayStats AnalyzeDeviceArray(const char* label,float* deviceValues,int count,float clampAbs,bool doClamp) {
    DeviceArrayStats stats;
    if(count <= 0 || !deviceValues){
        printf("%s stats: empty\n", label);
        return stats;
    }
    float* hostValues = (float*)malloc(sizeof(float) * count);
    if(!hostValues){
        fprintf(stderr, "failed to allocate host buffer for %s stats\n", label);
        return stats;
    }
    CHECK(cudaMemcpy(hostValues, deviceValues, sizeof(float) * count, cudaMemcpyDeviceToHost));
    stats = AnalyzeHostArray(hostValues, count, clampAbs, doClamp);
    if(doClamp){
        CHECK(cudaMemcpy(deviceValues, hostValues, sizeof(float) * count, cudaMemcpyHostToDevice));
    }
    printf("%s stats: min=%f max=%f mean=%f nan=%d inf=%d clamp=%d\n",
           label, stats.minValue, stats.maxValue, stats.meanValue,
           stats.nanCount, stats.infCount, stats.clampCount);
    free(hostValues);
    return stats;
}

static float ComputeIsoValueFromHost(const float* values,int count,const RuntimeOptions& options) {
    if(count <= 0 || !values) return 0.0f;
    if(options.isoMode == "mean"){
        double sum = 0.0;
        for(int i=0;i<count;++i) sum += values[i];
        return float(sum / double(count));
    }

    std::vector<float> sorted(values, values + count);
    std::sort(sorted.begin(), sorted.end());
    if(options.isoMode == "median"){
        if(count & 1) return sorted[count / 2];
        return 0.5f * (sorted[count / 2 - 1] + sorted[count / 2]);
    }

    int trim = int(double(count) * options.isoTrimFraction);
    int begin = trim;
    int end = count - trim;
    if(begin >= end){
        begin = 0;
        end = count;
    }
    double sum = 0.0;
    for(int i=begin;i<end;++i) sum += sorted[i];
    float median = (count & 1) ? sorted[count / 2] : 0.5f * (sorted[count / 2 - 1] + sorted[count / 2]);
    printf("isoValue distribution: p01=%f p50=%f p99=%f trim=%d/%d mode=%s\n",
           sorted[int((count - 1) * 0.01)],
           median,
           sorted[int((count - 1) * 0.99)],
           trim,
           count,
           options.isoMode.c_str());
    return float(sum / double(end - begin));
}

static float ComputeIsoValueFromDevice(float* deviceValues,int count,const RuntimeOptions& options) {
    if(count <= 0 || !deviceValues) return 0.0f;
    float* hostValues = (float*)malloc(sizeof(float) * count);
    if(!hostValues){
        fprintf(stderr, "failed to allocate host buffer for isoValue\n");
        return 0.0f;
    }
    CHECK(cudaMemcpy(hostValues, deviceValues, sizeof(float) * count, cudaMemcpyDeviceToHost));
    float isoValue = ComputeIsoValueFromHost(hostValues, count, options);
    free(hostValues);
    return isoValue;
}

static int WriteMesh(const char* outName,CoredVectorMeshData& mesh,const Point3D<float>& center,float scale) {
    int ply_ret = PlyWriteTriangles((char*)outName,&mesh, PLY_ASCII,center,scale,NULL,0);
    if(ply_ret==0){
        printf("ERROR: PlyWriteTriangles failed to open or write %s\n", outName);
    } else {
        printf("PlyWriteTriangles succeeded: wrote %d triangles to %s\n", mesh.triangleCount(), outName);
    }
    return ply_ret;
}

static double TriangleAreaSquared(const Point3D<float>& p0,
                                  const Point3D<float>& p1,
                                  const Point3D<float>& p2)
{
    const double ax = double(p1.coords[0]) - double(p0.coords[0]);
    const double ay = double(p1.coords[1]) - double(p0.coords[1]);
    const double az = double(p1.coords[2]) - double(p0.coords[2]);
    const double bx = double(p2.coords[0]) - double(p0.coords[0]);
    const double by = double(p2.coords[1]) - double(p0.coords[1]);
    const double bz = double(p2.coords[2]) - double(p0.coords[2]);
    const double cx = ay * bz - az * by;
    const double cy = az * bx - ax * bz;
    const double cz = ax * by - ay * bx;
    return cx * cx + cy * cy + cz * cz;
}

struct BoundaryEdgeInfo {
    int count = 0;
    int from = -1;
    int to = -1;
};

static unsigned long long UndirectedEdgeKey(const int a, const int b)
{
    const unsigned int lo = static_cast<unsigned int>(a < b ? a : b);
    const unsigned int hi = static_cast<unsigned int>(a < b ? b : a);
    return (static_cast<unsigned long long>(hi) << 32) | static_cast<unsigned long long>(lo);
}

static unsigned long long DirectedEdgeKey(const int a, const int b)
{
    return (static_cast<unsigned long long>(static_cast<unsigned int>(a)) << 32) |
           static_cast<unsigned long long>(static_cast<unsigned int>(b));
}

static void FillSmallBoundaryLoops(CoredVectorMeshData& mesh, const RuntimeOptions& options)
{
    if(options.fillHolesMaxLoop <= 2) return;

    std::vector<TriangleIndex> triangles;
    triangles.reserve(mesh.triangleCount());
    mesh.resetIterator();
    TriangleIndex tri;
    int inCoreFlag = 0;
    while(mesh.nextTriangle(tri, inCoreFlag)){
        triangles.push_back(tri);
    }

    std::unordered_map<unsigned long long, BoundaryEdgeInfo> edgeMap;
    edgeMap.reserve(size_t(triangles.size()) * 2);
    for(size_t i=0;i<triangles.size();++i){
        const TriangleIndex& t = triangles[i];
        const int vids[3] = { t.idx[0], t.idx[1], t.idx[2] };
        for(int e=0;e<3;++e){
            const int a = vids[e];
            const int b = vids[(e + 1) % 3];
            const unsigned long long key = UndirectedEdgeKey(a, b);
            BoundaryEdgeInfo& info = edgeMap[key];
            if(info.count == 0){
                info.from = a;
                info.to = b;
            }
            ++info.count;
        }
    }

    std::unordered_map<int, int> nextBoundary;
    std::unordered_map<int, int> prevBoundary;
    nextBoundary.reserve(edgeMap.size());
    prevBoundary.reserve(edgeMap.size());
    int boundaryEdgeCount = 0;
    int ambiguousBoundaryEdges = 0;
    for(std::unordered_map<unsigned long long, BoundaryEdgeInfo>::const_iterator it=edgeMap.begin(); it!=edgeMap.end(); ++it){
        const BoundaryEdgeInfo& info = it->second;
        if(info.count != 1) continue;
        ++boundaryEdgeCount;
        if(nextBoundary.find(info.from) != nextBoundary.end() || prevBoundary.find(info.to) != prevBoundary.end()){
            ++ambiguousBoundaryEdges;
            continue;
        }
        nextBoundary[info.from] = info.to;
        prevBoundary[info.to] = info.from;
    }

    std::unordered_set<unsigned long long> visited;
    visited.reserve(nextBoundary.size() * 2);
    int filledLoops = 0;
    int skippedLoops = 0;
    int addedTriangles = 0;
    int addedVertices = 0;
    int inCoreTriFlag = 0;
    for(int i=0;i<3;++i) inCoreTriFlag |= CoredMeshData::IN_CORE_FLAG[i];

    for(std::unordered_map<int,int>::const_iterator it=nextBoundary.begin(); it!=nextBoundary.end(); ++it){
        const int start = it->first;
        const int firstNext = it->second;
        const unsigned long long startKey = DirectedEdgeKey(start, firstNext);
        if(visited.find(startKey) != visited.end()) continue;

        std::vector<int> loop;
        loop.reserve(options.fillHolesMaxLoop + 1);
        loop.push_back(start);

        int current = start;
        bool closed = false;
        bool ambiguous = false;
        while(true){
            std::unordered_map<int,int>::const_iterator nextIt = nextBoundary.find(current);
            if(nextIt == nextBoundary.end()){
                ambiguous = true;
                break;
            }
            const int next = nextIt->second;
            const unsigned long long edgeKey = DirectedEdgeKey(current, next);
            if(visited.find(edgeKey) != visited.end()){
                ambiguous = true;
                break;
            }
            visited.insert(edgeKey);
            current = next;
            if(current == start){
                closed = true;
                break;
            }
            loop.push_back(current);
            if(int(loop.size()) > options.fillHolesMaxLoop){
                break;
            }
        }

        if(!closed){
            ++skippedLoops;
            continue;
        }
        const int loopEdges = int(loop.size());
        if(loopEdges < 3 || loopEdges > options.fillHolesMaxLoop){
            ++skippedLoops;
            continue;
        }
        if(ambiguous){
            ++skippedLoops;
            continue;
        }

        Point3D<float> centerPoint;
        for(int d=0;d<3;++d) centerPoint.coords[d] = 0.0f;
        for(size_t i=0;i<loop.size();++i){
            const Point3D<float>& p = mesh.inCorePoints[loop[i]];
            centerPoint.coords[0] += p.coords[0];
            centerPoint.coords[1] += p.coords[1];
            centerPoint.coords[2] += p.coords[2];
        }
        const float invLoop = 1.0f / float(loop.size());
        centerPoint.coords[0] *= invLoop;
        centerPoint.coords[1] *= invLoop;
        centerPoint.coords[2] *= invLoop;

        const int centerIdx = int(mesh.inCorePoints.size());
        mesh.inCorePoints.push_back(centerPoint);
        ++addedVertices;

        int loopTriangles = 0;
        for(int i=0;i<loopEdges;++i){
            const int a = loop[i];
            const int b = loop[(i + 1) % loopEdges];
            if(a == b || a == centerIdx || b == centerIdx) continue;
            if(TriangleAreaSquared(mesh.inCorePoints[b], mesh.inCorePoints[a], mesh.inCorePoints[centerIdx]) <= TRIANGLE_AREA2_EPS){
                continue;
            }
            TriangleIndex fillTri;
            fillTri.idx[0] = b;
            fillTri.idx[1] = a;
            fillTri.idx[2] = centerIdx;
            mesh.addTriangle(fillTri, inCoreTriFlag);
            ++loopTriangles;
            ++addedTriangles;
        }
        if(loopTriangles > 0){
            ++filledLoops;
        }else{
            mesh.inCorePoints.pop_back();
            --addedVertices;
            ++skippedLoops;
        }
    }

    printf("Hole fill: boundary_edges=%d ambiguous=%d filled_loops=%d skipped_loops=%d added_vertices=%d added_triangles=%d max_loop=%d\n",
           boundaryEdgeCount, ambiguousBoundaryEdges, filledLoops, skippedLoops,
           addedVertices, addedTriangles, options.fillHolesMaxLoop);
}

int LUTparent_h[8][27]={
        {0,1,1,3,4,4,3,4,4,9,10,10,12,13,13,12,13,13,9,10,10,12,13,13,12,13,13},
        {1,1,2,4,4,5,4,4,5,10,10,11,13,13,14,13,13,14,10,10,11,13,13,14,13,13,14},
        {3,4,4,3,4,4,6,7,7,12,13,13,12,13,13,15,16,16,12,13,13,12,13,13,15,16,16},
        {4,4,5,4,4,5,7,7,8,13,13,14,13,13,14,16,16,17,13,13,14,13,13,14,16,16,17},
        {9,10,10,12,13,13,12,13,13,9,10,10,12,13,13,12,13,13,18,19,19,21,22,22,21,22,22},
        {10,10,11,13,13,14,13,13,14,10,10,11,13,13,14,13,13,14,19,19,20,22,22,23,22,22,23},
        {12,13,13,12,13,13,15,16,16,12,13,13,12,13,13,15,16,16,21,22,22,21,22,22,24,25,25},
        {13,13,14,13,13,14,16,16,17,13,13,14,13,13,14,16,16,17,22,22,23,22,22,23,25,25,26}
};
int LUTchild_h[8][27]={
        {7,6,7,5,4,5,7,6,7,3,2,3,1,0,1,3,2,3,7,6,7,5,4,5,7,6,7},
        {6,7,6,4,5,4,6,7,6,2,3,2,0,1,0,2,3,2,6,7,6,4,5,4,6,7,6},
        {5,4,5,7,6,7,5,4,5,1,0,1,3,2,3,1,0,1,5,4,5,7,6,7,5,4,5},
        {4,5,4,6,7,6,4,5,4,0,1,0,2,3,2,0,1,0,4,5,4,6,7,6,4,5,4},
        {3,2,3,1,0,1,3,2,3,7,6,7,5,4,5,7,6,7,3,2,3,1,0,1,3,2,3},
        {2,3,2,0,1,0,2,3,2,6,7,6,4,5,4,6,7,6,2,3,2,0,1,0,2,3,2},
        {1,0,1,3,2,3,1,0,1,5,4,5,7,6,7,5,4,5,1,0,1,3,2,3,1,0,1},
        {0,1,0,2,3,2,0,1,0,4,5,4,6,7,6,4,5,4,0,1,0,2,3,2,0,1,0}
};

struct markCompact{
    __device__ bool operator()(const long long &x){
        return ( x & (1ll<<markOffset) ) > 0;
    }
};

__device__ long long encodePoint(const Point3D<float> &pos,const long long& idx){
    long long key=0ll;
    Point3D<float> myCenter;
    myCenter.coords[0]=float(0.5);
    myCenter.coords[1]=float(0.5);
    myCenter.coords[2]=float(0.5);

    float myWidth=0.25f;
    for(int i=maxDepth-1;i>=0;--i){
        if(pos.coords[0] > myCenter.coords[0]) {
            key |= 1ll << (3 * i + 34);
            myCenter.coords[0] += myWidth;
        }else{
            myCenter.coords[0] -= myWidth;
        }

        if(pos.coords[1] > myCenter.coords[1]) {
            key |= 1ll << (3 * i + 33);
            myCenter.coords[1] += myWidth;
        }else{
            myCenter.coords[1] -= myWidth;
        }

        if(pos.coords[2] > myCenter.coords[2]) {
            key |= 1ll << (3 * i + 32);
            myCenter.coords[2] += myWidth;
        }else{
            myCenter.coords[2] -= myWidth;
        }
        myWidth/=2;
    }
    return key+idx;
}

__global__ void generateCode(Point3D<float> *points,long long *code,int size){
    long long stride=gridDim.x * gridDim.y * gridDim.z * blockDim.x * blockDim.y * blockDim.z;
    long long blockId = (gridDim.x * blockIdx.y) + blockIdx.x;
    long long offset= (blockId * (blockDim.x * blockDim.y)) + (threadIdx.y * blockDim.x) + threadIdx.x;
    for(long long i=offset;i<size;i+=stride){
        code[i]= encodePoint(points[i],i);
    }
}

__global__ void generateStartHash(long long *key,KeyValue *hashTable,int size){
    int stride=gridDim.x * gridDim.y * gridDim.z * blockDim.x * blockDim.y * blockDim.z;
    int blockId = (gridDim.x * blockIdx.y) + blockIdx.x;
    int offset= (blockId * (blockDim.x * blockDim.y)) + (threadIdx.y * blockDim.x) + threadIdx.x;
    for(int i=offset;i<size;i+=stride){
        // same key[i]>>32 meet, the point at same node meet
        insertMin(hashTable,int(key[i]>>32),i);
    }
}

__global__ void generateCountHash(long long *key,KeyValue *hashTable,int size){
    int stride=gridDim.x * gridDim.y * gridDim.z * blockDim.x * blockDim.y * blockDim.z;
    int blockId = (gridDim.x * blockIdx.y) + blockIdx.x;
    int offset= (blockId * (blockDim.x * blockDim.y)) + (threadIdx.y * blockDim.x) + threadIdx.x;
    for(int i=offset;i<size;i+=stride){
        keyAdd(hashTable,int(key[i]>>32));
    }
}


__global__ void generateMark(long long *code,int size){
    int stride=gridDim.x * gridDim.y * gridDim.z * blockDim.x * blockDim.y * blockDim.z;
    int blockId = (gridDim.x * blockIdx.y) + blockIdx.x;
    int offset= (blockId * (blockDim.x * blockDim.y)) + (threadIdx.y * blockDim.x) + threadIdx.x;
    if(offset==0){
        code[0] &= ~((1ll<<32)-1);
        code[0]|=1ll<<markOffset;
        offset+=stride;
    }
    for(int i=offset;i<size;i+=stride){
        code[i] &= ~((1ll<<32)-1);
        code[i] += i;
        if(code[i]>>32 != code[i-1]>>32) {
            code[i] |= 1ll << markOffset;
        }
    }
}

__global__ void initUniqueNode(long long *uniqueCode, KeyValue *keyStart,KeyValue *keyCount,
                               int *OriginIdx,OctNode *uniqueNode, int size){
    int stride=gridDim.x * gridDim.y * gridDim.z * blockDim.x * blockDim.y * blockDim.z;
    int blockId = (gridDim.x * blockIdx.y) + blockIdx.x;
    int offset= (blockId * (blockDim.x * blockDim.y)) + (threadIdx.y * blockDim.x) + threadIdx.x;
    for(int i=offset;i<size;i+=stride){
        uniqueNode[i].key= int(uniqueCode[i] >> 32 ) ;
        uniqueNode[i].pidx=find(keyStart,uniqueNode[i].key);
        uniqueNode[i].pnum=find(keyCount,uniqueNode[i].key);
        OriginIdx[i]=int(uniqueCode[i] & ((1ll<<markOffset)-1) );
    }
}

__global__ void generateNodeNums(long long* uniqueCode,int *nodeNums,int size,int depthD){
    int stride=gridDim.x * gridDim.y * gridDim.z * blockDim.x * blockDim.y * blockDim.z;
    int blockId = (gridDim.x * blockIdx.y) + blockIdx.x;
    int offset= (blockId * (blockDim.x * blockDim.y)) + (threadIdx.y * blockDim.x) + threadIdx.x;
    if(offset==0){
        offset+=stride;
    }
    for(int i=offset;i<size;i+=stride){
        if( (uniqueCode[i-1]>>(32 + 3 * (maxDepth-depthD+1) ) )  != (uniqueCode[i]>>(32 + 3 * (maxDepth-depthD+1) ) ) ){
            nodeNums[i]=8;
        }
    }
}


__global__ void generateNodeArrayD(int *OriginIdx,OctNode *uniqueNode,int *nodeAddress,int *PointToNodeArrayD,OctNode *NodeArrayD,int size){
    int stride=gridDim.x * gridDim.y * gridDim.z * blockDim.x * blockDim.y * blockDim.z;
    int blockId = (gridDim.x * blockIdx.y) + blockIdx.x;
    int offset= (blockId * (blockDim.x * blockDim.y)) + (threadIdx.y * blockDim.x) + threadIdx.x;
    for(int i=offset;i<size;i+=stride){
        int idx=nodeAddress[i] + ( uniqueNode[i].key & 7);
        NodeArrayD[idx] = uniqueNode[i];
        PointToNodeArrayD[OriginIdx[i]] = idx;
    }
}

__global__ void processPointToNodeArrayD(int *PointToNodeArrayD,int count) {
    int stride=gridDim.x * gridDim.y * gridDim.z * blockDim.x * blockDim.y * blockDim.z;
    int blockId = (gridDim.x * blockIdx.y) + blockIdx.x;
    int offset= (blockId * (blockDim.x * blockDim.y)) + (threadIdx.y * blockDim.x) + threadIdx.x;
    for(int i=offset;i<count;i+=stride) {
        int nowIdx=i;
        int val=PointToNodeArrayD[nowIdx];
        while(val==-1) {
            --nowIdx;
            val=PointToNodeArrayD[nowIdx];
        }
        PointToNodeArrayD[i]=val;
    }
}

__global__ void initNodeArrayD_DIdxDnum(OctNode *NodeArrayD,int size){
    int stride=gridDim.x * gridDim.y * gridDim.z * blockDim.x * blockDim.y * blockDim.z;
    int blockId = (gridDim.x * blockIdx.y) + blockIdx.x;
    int offset= (blockId * (blockDim.x * blockDim.y)) + (threadIdx.y * blockDim.x) + threadIdx.x;
    for(int i=offset;i<size;i+=stride){
        NodeArrayD[i].dnum = 1;
        NodeArrayD[i].didx = i;
    }

}

__global__ void parallelSet0xff(OctNode *uniqueNode_D_1,int size){
    int stride=gridDim.x * gridDim.y * gridDim.z * blockDim.x * blockDim.y * blockDim.z;
    int blockId = (gridDim.x * blockIdx.y) + blockIdx.x;
    int offset= (blockId * (blockDim.x * blockDim.y)) + (threadIdx.y * blockDim.x) + threadIdx.x;
    for(int i=offset;i<size;i+=stride) {
        uniqueNode_D_1[i].pidx=0x7fffffff;
        uniqueNode_D_1[i].didx=0x7fffffff;
    }
}

__global__ void generateNodeKeyIndexHash(OctNode *uniqueNode,int *nodeAddress,int uniqueCount,int depthD,KeyValue *keyIndexHash){
    int stride=gridDim.x * gridDim.y * gridDim.z * blockDim.x * blockDim.y * blockDim.z;
    int blockId = (gridDim.x * blockIdx.y) + blockIdx.x;
    int offset= (blockId * (blockDim.x * blockDim.y)) + (threadIdx.y * blockDim.x) + threadIdx.x;
    for(int i=offset;i<uniqueCount;i+=stride){
        int fatherKey=uniqueNode[i].key & (~ (7<< (3 * (maxDepth-depthD) ) ) );
//        printf("key:%d\n",fatherKey);
        insertMin(keyIndexHash,fatherKey,nodeAddress[i]/8);
    }
}



__global__ void generateUniqueNodeArrayD_1(OctNode *NodeArray_D,int DSize,KeyValue *keyIndexHash,int depthD,OctNode *uniqueNodeArrayD_1,KeyValue *uniqueNode_D_1_Idx_To_NodeArray_D_Idx){
    int stride=gridDim.x * gridDim.y * gridDim.z * blockDim.x * blockDim.y * blockDim.z;
    int blockId = (gridDim.x * blockIdx.y) + blockIdx.x;
    int offset= (blockId * (blockDim.x * blockDim.y)) + (threadIdx.y * blockDim.x) + threadIdx.x;
    for(int i=offset;i<DSize;i+=stride){
        if(NodeArray_D[i].pnum==0){
            int st = i-i%8;
            int valid_idx;
            for(int j=0;j<8;++j){
                valid_idx = st+j;
                if(NodeArray_D[valid_idx].pnum != 0){
                    break;
                }
            }
            int fatherKey=NodeArray_D[valid_idx].key & (~ (7<< (3 * (maxDepth-depthD) ) ) );
            int idx=find(keyIndexHash,fatherKey);
            if(NodeArray_D[i].dnum!=0) {
                atomicAdd(&uniqueNodeArrayD_1[idx].dnum, NodeArray_D[i].dnum);
                atomicMin(&uniqueNodeArrayD_1[idx].didx, NodeArray_D[i].didx);
            }
            continue;
        }
        int fatherKey=NodeArray_D[i].key & (~ (7<< (3 * (maxDepth-depthD) ) ) );
        int idx=find(keyIndexHash,fatherKey);
        int sonKey = ( NodeArray_D[i].key >> (3 * (maxDepth-depthD)) ) & 7;
        uniqueNodeArrayD_1[idx].key=fatherKey;
        atomicAdd(&uniqueNodeArrayD_1[idx].pnum,NodeArray_D[i].pnum);
        atomicMin(&uniqueNodeArrayD_1[idx].pidx,NodeArray_D[i].pidx);
        atomicAdd(&uniqueNodeArrayD_1[idx].dnum,NodeArray_D[i].dnum);
        atomicMin(&uniqueNodeArrayD_1[idx].didx,NodeArray_D[i].didx);
        insert(uniqueNode_D_1_Idx_To_NodeArray_D_Idx,idx,i);
        uniqueNodeArrayD_1[idx].children[sonKey]=i;
    }
}

__global__ void generateNodeNumsD_1(OctNode *uniqueNodeArrayD_1,int *NodeNums_D_1,int size,int depthD){
    int stride=gridDim.x * gridDim.y * gridDim.z * blockDim.x * blockDim.y * blockDim.z;
    int blockId = (gridDim.x * blockIdx.y) + blockIdx.x;
    int offset= (blockId * (blockDim.x * blockDim.y)) + (threadIdx.y * blockDim.x) + threadIdx.x;
    if(offset==0){
        offset+=stride;
    }
    for(int i=offset;i<size;i+=stride){
        if( (uniqueNodeArrayD_1[i-1].key >> (3 * (maxDepth-depthD+1) ) )  != (uniqueNodeArrayD_1[i].key >> ( 3 * (maxDepth-depthD+1) ) ) ){
            NodeNums_D_1[i]=8;
        }
    }
}

__global__ void generateNodeArrayD_1(OctNode *uniqueNodeArrayD_1,int *nodeAddressD_1,OctNode *NodeArrayD_1,int size,int depthD,KeyValue *uniqueNode_D_1_Idx_To_NodeArray_D_Idx,OctNode *NodeArray_D){
    int stride=gridDim.x * gridDim.y * gridDim.z * blockDim.x * blockDim.y * blockDim.z;
    int blockId = (gridDim.x * blockIdx.y) + blockIdx.x;
    int offset= (blockId * (blockDim.x * blockDim.y)) + (threadIdx.y * blockDim.x) + threadIdx.x;
    for(int i=offset;i<size;i+=stride){
        int newIdx=nodeAddressD_1[i] + ( (uniqueNodeArrayD_1[i].key>>(3*(maxDepth-depthD+1) ) ) & 7);
        NodeArrayD_1[newIdx] = uniqueNodeArrayD_1[i];
        NodeArray_D[find(uniqueNode_D_1_Idx_To_NodeArray_D_Idx,i)].parent=newIdx;
    }
}

__host__ void pipelineUniqueNode_D_1(OctNode *uniqueNode_D,int *nodeAddress_D,int uniqueCount_D,OctNode *NodeArray_D,int allNodeNums_D,int depthD,
                                     OctNode *&uniqueNode_D_1, int &uniqueCount_D_1, KeyValue *&uniqueNode_D_1_Idx_To_NodeArray_D_Idx)
{
    if(uniqueNode_D_1_Idx_To_NodeArray_D_Idx!=NULL){
        destroy_hashtable(uniqueNode_D_1_Idx_To_NodeArray_D_Idx);
    }
    uniqueNode_D_1_Idx_To_NodeArray_D_Idx=create_hashtable();
    uniqueCount_D_1=allNodeNums_D/8;
    long long nByte = 1ll * sizeof(OctNode) * uniqueCount_D_1;
//    CHECK(cudaMalloc((OctNode **)&uniqueNode_D_1,nByte));
//    CHECK(cudaMemset(uniqueNode_D_1,0,nByte));
    KeyValue *keyIndexHash=create_hashtable();
    dim3 grid(32);
    dim3 block(32);
    parallelSet0xff<<<grid,block>>>(uniqueNode_D_1,uniqueCount_D_1);
    getLastCudaError("parallelSet0xff kernel launch");
    checkCudaErrors(cudaDeviceSynchronize());
    generateNodeKeyIndexHash<<<grid,block>>>(uniqueNode_D,nodeAddress_D,uniqueCount_D,depthD,keyIndexHash);
    getLastCudaError("generateNodeKeyIndexHash kernel launch");
    checkCudaErrors(cudaDeviceSynchronize());
    generateUniqueNodeArrayD_1<<<grid,block>>>(NodeArray_D,allNodeNums_D,keyIndexHash,depthD,uniqueNode_D_1,uniqueNode_D_1_Idx_To_NodeArray_D_Idx);
    getLastCudaError("generateUniqueNodeArrayD_1 kernel launch");
    checkCudaErrors(cudaDeviceSynchronize());
    destroy_hashtable(keyIndexHash);
}

__host__ void pipelineNodeAddress_D_1(OctNode *uniqueNode_D_1,int uniqueCount_D_1,int depthD,
                                      int *&NodeAddress_D_1)
{
    dim3 grid(32);
    dim3 block(32);
    int *NodeNums_D_1=NULL;
    long long nByte = 1ll * sizeof(int)*uniqueCount_D_1;
    CHECK(cudaMalloc((int **)&NodeNums_D_1,nByte));
    CHECK(cudaMemset(NodeNums_D_1,0,nByte));
//    CHECK(cudaMalloc((int **)&NodeAddress_D_1,nByte));
//    CHECK(cudaMemset(NodeAddress_D_1,0,nByte));
    generateNodeNumsD_1<<<grid,block>>>(uniqueNode_D_1, NodeNums_D_1, uniqueCount_D_1, depthD-1);
    getLastCudaError("generateNodeNumsD_1 kernel launch");
    checkCudaErrors(cudaDeviceSynchronize());

    thrust::device_ptr<int> NodeNums_D_1_ptr=thrust::device_pointer_cast<int>(NodeNums_D_1);
    thrust::device_ptr<int> NodeAddress_D_1_ptr=thrust::device_pointer_cast<int>(NodeAddress_D_1);
    thrust::inclusive_scan(NodeNums_D_1_ptr,NodeNums_D_1_ptr+uniqueCount_D_1,NodeAddress_D_1_ptr);
    cudaDeviceSynchronize();
    cudaFree(NodeNums_D_1);
}

__global__ void updateParentChildren(int *BaseAddressArray_d,OctNode *NodeArray,int size){
    int stride=gridDim.x * gridDim.y * gridDim.z * blockDim.x * blockDim.y * blockDim.z;
    int blockId = (gridDim.x * blockIdx.y) + blockIdx.x;
    int offset= (blockId * (blockDim.x * blockDim.y)) + (threadIdx.y * blockDim.x) + threadIdx.x;
    for(int i=offset;i<size;i+=stride){
        if(NodeArray[i].pnum == 0) continue;
        int depth;
        for(depth=0;depth<maxDepth_h;++depth){
            if(BaseAddressArray_d[depth] <= i && BaseAddressArray_d[depth+1] > i){
                break;
            }
        }
        if(i == 0){
            NodeArray[i].parent=-1;
#pragma unroll
            for(int child=0;child<8;++child){
                NodeArray[i].children[child] += BaseAddressArray_d[depth+1];
            }
        }else {
            NodeArray[i].parent += BaseAddressArray_d[depth - 1];
#pragma unroll
            for(int child=0;child<8;++child){
                if(NodeArray[i].children[child]!=0)
                    NodeArray[i].children[child] += BaseAddressArray_d[depth+1];
            }
        }
    }
}

__global__ void updateEmptyNodeInfo(int *BaseAddressArray_d,OctNode *NodeArray,int size){
    int stride=gridDim.x * gridDim.y * gridDim.z * blockDim.x * blockDim.y * blockDim.z;
    int blockId = (gridDim.x * blockIdx.y) + blockIdx.x;
    int offset= (blockId * (blockDim.x * blockDim.y)) + (threadIdx.y * blockDim.x) + threadIdx.x;
    for(int i=1+8*offset;i<size;i+=8*stride){
        int nowPIdx;
        int nowDIdx;
        int validIdx;
        int commonParent;
        for(validIdx=0;validIdx<8;++validIdx){
            if(NodeArray[i+validIdx].pnum!=0){
                nowPIdx=NodeArray[i+validIdx].pidx;
                nowDIdx=NodeArray[i+validIdx].didx;
                commonParent=NodeArray[i+validIdx].parent;
                break;
            }
        }
        int depth;
        for(depth=0;depth<maxDepth_h;++depth){
            if(BaseAddressArray_d[depth] <= i && BaseAddressArray_d[depth+1] > i){
                break;
            }
        }
        int baseKey = NodeArray[i+validIdx].key - ( ( NodeArray[i+validIdx].key ) & ( 7 << (3 * (maxDepth-depth)) ) );

        for(int j=0;j<8;++j){
            int idx=i+j;
            if(NodeArray[idx].pnum==0){
                for(int k=0;k<8;++k){
                    NodeArray[idx].children[k]=-1;
                }
            }else{
                int basePos;
                for(int k=0;k<8;++k){
                    if(NodeArray[idx].children[k]>0){
                        basePos=NodeArray[idx].children[k]-k;
                        break;
                    }
                }
                for(int k=0;k<8;++k){
                    NodeArray[idx].children[k]=basePos+k;
                }
            }
            NodeArray[idx].key = baseKey + ( j << (3 * (maxDepth-depth)) );

            NodeArray[idx].pidx = nowPIdx;
            nowPIdx += NodeArray[idx].pnum;

            if(depth != maxDepth) {
                NodeArray[idx].didx = nowDIdx;
                nowDIdx += NodeArray[idx].dnum;
            }

            NodeArray[idx].parent=commonParent;

        }
    }
}

__global__ void computeNeighbor(OctNode *NodeArray,int left,int right,int depthD){
    int stride=gridDim.x * gridDim.y * gridDim.z * blockDim.x * blockDim.y * blockDim.z;
    int blockId = (gridDim.x * blockIdx.y) + blockIdx.x;
    int offset= (blockId * (blockDim.x * blockDim.y)) + (threadIdx.y * blockDim.x) + threadIdx.x;
    offset+=left;
    for(int i=offset;i<right;i+=stride){
        for(int j=0;j<27;++j){
            int sonKey = ( NodeArray[i].key >> (3 * (maxDepth-depthD)) ) & 7;
            int parentIdx = NodeArray[i].parent;
            int neighParent = NodeArray[ parentIdx ].neighs[LUTparent[sonKey][j]];
            if(neighParent != -1){
                NodeArray[i].neighs[j] = NodeArray[ neighParent ].children[LUTchild[sonKey][j]];
            }else{
                NodeArray[i].neighs[j]= -1;
            }
        }
    }
}

__host__ void pipelineBuildNodeArray(char *fileName,float scaleFactor,Point3D<float> &center,float &scale,int &count,int &NodeArray_sz,
                                     int NodeArrayCount_h[maxDepth_h+1],int BaseAddressArray_h[maxDepth_h+1], //host
                                     Point3D<float> *&samplePoints_d,Point3D<float> *&sampleNormals_d,int *&PointToNodeArrayD,OctNode *&NodeArray)    //device
{
    count=0;
    PointStream<float>* pointStream;
    char* ext = GetFileExtension(fileName);
    if      (!strcasecmp(ext,"bnpts"))      pointStream = new BinaryPointStream<float>(fileName);
    else if (!strcasecmp(ext,"ply"))        pointStream = new PLYPointStream<float>(fileName);
    else                                    pointStream = new ASCIIPointStream<float>(fileName);

    Point3D<float> position,normal;
    Point3D<float> mx,mn;

    scale=1;
    double st=cpuSecond();

    /**     Step 1: compute bounding box     */
    while(pointStream->nextPoint(position,normal)){
        for(int i=0;i<DIMENSION;++i){
            if(!count || position.coords[i]<mn.coords[i]) mn.coords[i]=position.coords[i];
            if(!count || position.coords[i]>mx.coords[i]) mx.coords[i]=position.coords[i];
        }
        ++count;
    }

    for(int i=0;i<DIMENSION;++i){
        if(!i || scale<mx.coords[i]-mn.coords[i]) scale=float(mx.coords[i]-mn.coords[i]);
        center.coords[i]=float(mx.coords[i]+mn.coords[i])/2;
    }
    scale*=scaleFactor;
    for(int i=0;i<DIMENSION;++i)
        center.coords[i]-=scale/2;

    Point3D<float> *p_h=(Point3D<float> *)malloc(sizeof(Point3D<float>) * count);
    Point3D<float> *n_h=(Point3D<float> *)malloc(sizeof(Point3D<float>) * count);

    pointStream->reset();
    int idx=0;
    while(pointStream->nextPoint(position,normal)){
        int i;
        for(i=0;i<DIMENSION;++i)
            position.coords[i]=(position.coords[i]-center.coords[i])/scale;
        for(i=0;i<DIMENSION;++i)
            if(position.coords[i]<0 || position.coords[i]>1)
                break;
        p_h[idx]=position;

#if FORCE_UNIT_NORMALS
        float len=float(Length(normal));
        if(len>EPSILON)
            len=1.0f/len;
        len*=(2<<maxDepth);
        for(i=0;i<DIMENSION;++i)
            normal.coords[i]*=len;
#endif
        n_h[idx]=normal;
        ++idx;
    }

    //  input process may can be optimized as GPU parallel
    double mid=cpuSecond();
    printf("Total points number:%d ,Read takes:%lfs\n",count,mid-st);

    CHECK(cudaMalloc((Point3D<float> **)&samplePoints_d,sizeof(Point3D<float>) * count));
    CHECK(cudaMemcpy(samplePoints_d,p_h,sizeof(Point3D<float>) * count, cudaMemcpyHostToDevice));

    CHECK(cudaMalloc((Point3D<float> **)&sampleNormals_d,sizeof(Point3D<float>) * count));
    CHECK(cudaMemcpy(sampleNormals_d,n_h,sizeof(Point3D<float>) * count, cudaMemcpyHostToDevice));

    /**     Step 2: compute shuffled xyz key and sorting code   */
    long long *key=NULL;
    long long nByte = 1ll * sizeof(long long)*count;
    CHECK(cudaMalloc((long long **)&key, nByte));
    dim3 grid(32);
    dim3 block(32);
    generateCode<<<grid,block>>>(samplePoints_d,key,count);
    getLastCudaError("generateCode kernel launch");
    checkCudaErrors(cudaDeviceSynchronize());

    long long *key_backup=NULL;
    CHECK(cudaMalloc((long long **)&key_backup, nByte));
    CHECK(cudaMemcpy(key_backup,key,nByte,cudaMemcpyDeviceToDevice));

    /**     Step 3: sort all sample points      */
    thrust::device_ptr<long long> key_ptr=thrust::device_pointer_cast<long long>(key);
    thrust::sort_by_key(key_ptr,key_ptr+count,samplePoints_d);
    cudaDeviceSynchronize();

    key_ptr=thrust::device_pointer_cast<long long>(key_backup);
    thrust::sort_by_key(key_ptr,key_ptr+count,sampleNormals_d);
    cudaDeviceSynchronize();

    cudaFree(key_backup);
    key_ptr=thrust::device_pointer_cast<long long>(key);

    KeyValue* start_hashTable=create_hashtable();
    KeyValue* count_hashTable=create_hashtable();

    generateStartHash<<<grid,block>>>(key, start_hashTable,count);
    getLastCudaError("generateStartHash kernel launch");
    checkCudaErrors(cudaDeviceSynchronize());
    generateCountHash<<<grid,block>>>(key, count_hashTable,count);
    getLastCudaError("generateCountHash kernel launch");
    checkCudaErrors(cudaDeviceSynchronize());


    /**     Step 4: find the unique nodes       */
    generateMark<<<grid,block>>>(key,count);
    getLastCudaError("generateMark kernel launch");
    checkCudaErrors(cudaDeviceSynchronize());
    long long *uniqueCode=NULL;
    CHECK(cudaMalloc((long long **)&uniqueCode,sizeof(long long) * count));
    thrust::device_ptr<long long> uniqueCode_ptr=thrust::device_pointer_cast<long long>(uniqueCode);
    thrust::device_ptr<long long> uniqueCode_end=thrust::copy_if(key_ptr,key_ptr+count,uniqueCode_ptr,markCompact());
    cudaDeviceSynchronize();
    cudaFree(key);

    int uniqueCount_h=uniqueCode_end-uniqueCode_ptr;

    /**     Create uniqueNode according to uniqueCode   */
    OctNode *uniqueNode=NULL;
    nByte = 1ll * sizeof(OctNode)*uniqueCount_h;
    CHECK(cudaMalloc((OctNode **)&uniqueNode,nByte));
    CHECK(cudaMemset(uniqueNode,0,nByte));
    int *OriginIdx=NULL;
    nByte = 1ll * sizeof(int)*uniqueCount_h;
    CHECK(cudaMalloc((int**)&OriginIdx,nByte));
//    CHECK(cudaMemset(OriginIdx,-1,nByte));
    initUniqueNode<<<grid,block>>>(uniqueCode,start_hashTable,count_hashTable,
                                                   OriginIdx,uniqueNode,uniqueCount_h);
    getLastCudaError("initUniqueNode kernel launch");
    checkCudaErrors(cudaDeviceSynchronize());

    destroy_hashtable(start_hashTable);
    destroy_hashtable(count_hashTable);

    /**     Step 5: augment uniqueNode      */
    int *nodeNums=NULL;
    int *nodeAddress=NULL;
    nByte = 1ll * sizeof(int)*uniqueCount_h;
    CHECK(cudaMalloc((int **)&nodeNums,nByte));
    CHECK(cudaMemset(nodeNums,0,nByte));

    CHECK(cudaMalloc((int **)&nodeAddress,nByte));
    CHECK(cudaMemset(nodeAddress,0,nByte));

    generateNodeNums<<<grid,block>>>(uniqueCode,nodeNums,uniqueCount_h,maxDepth_h);
    getLastCudaError("generateNodeNums kernel launch");
    checkCudaErrors(cudaDeviceSynchronize());

    cudaFree(uniqueCode);

    thrust::device_ptr<int> nodeNums_ptr=thrust::device_pointer_cast<int>(nodeNums);
    thrust::device_ptr<int> nodeAddress_ptr=thrust::device_pointer_cast<int>(nodeAddress);

    thrust::inclusive_scan(nodeNums_ptr,nodeNums_ptr+uniqueCount_h,nodeAddress_ptr);
    cudaDeviceSynchronize();

    cudaFree(nodeNums);


    /**     Step 6: create NodeArrayD       */
    int lastAddr;
    CHECK(cudaMemcpy(&lastAddr,nodeAddress+uniqueCount_h-1,sizeof(int),cudaMemcpyDeviceToHost));

    int allNodeNums=lastAddr+8;
    OctNode *NodeArrayD=NULL;
    nByte = 1ll * sizeof(OctNode) * allNodeNums;
    CHECK(cudaMalloc((OctNode **)&NodeArrayD, nByte));
    CHECK(cudaMemset(NodeArrayD,0,nByte));
//    int *PointToNodeArrayD=NULL;
    nByte = 1ll * sizeof(int) * count;
    CHECK(cudaMalloc((int**)&PointToNodeArrayD,nByte));
    CHECK(cudaMemset(PointToNodeArrayD,-1,nByte));
    generateNodeArrayD<<<grid,block>>>(OriginIdx,uniqueNode,nodeAddress,PointToNodeArrayD,NodeArrayD,uniqueCount_h);
    getLastCudaError("generateNodeArrayD kernel launch");
    checkCudaErrors(cudaDeviceSynchronize());
    initNodeArrayD_DIdxDnum<<<grid,block>>>(NodeArrayD,allNodeNums);
    getLastCudaError("initNodeArrayD_DIdxDnum kernel launch");
    processPointToNodeArrayD<<<grid,block>>>(PointToNodeArrayD,count);
    getLastCudaError("processPointToNodeArrayD kernel launch");
    checkCudaErrors(cudaDeviceSynchronize());


//    OctNode *a=(OctNode *)malloc(sizeof(OctNode)*allNodeNums);
//    cudaMemcpy(a,NodeArrayD,sizeof(OctNode)*(allNodeNums),cudaMemcpyDeviceToHost);
//    for (int i = 0; i < 50; ++i) {
////            if(a[i].pnum==0) continue;
//        std::cout << i << " " <<std::bitset<32>(a[i].key) << " pidx:" << a[i].pidx << " pnum:" << a[i].pnum << " parent:"
//                  << a[i].parent << " didx:"<< a[i].didx << " dnum:" << a[i].dnum << std::endl;
////            for(int k=0;k<8;++k){
////                printf("children[%d]:%d ",k,a[i].children[k]);
////            }
////            puts("");
////            for(int k=0;k<27;++k){
////                printf("neigh[%d]:%d ",k,a[i].neighs[k]);
////            }
////            puts("");
//    }

    /**     D-1     */
    memset(BaseAddressArray_h,0,sizeof(int) * (maxDepth_h+1));
    OctNode **NodeArrays=(OctNode **)malloc(sizeof(OctNode *) * (maxDepth_h+1));
    NodeArrays[maxDepth_h]=NodeArrayD;

    OctNode *uniqueNode_D=uniqueNode;
    int *NodeAddress_D=nodeAddress;
    int uniqueCount_D=uniqueCount_h;
    int allNodeNums_D=allNodeNums;
    OctNode *NodeArray_D=NodeArrayD;
    for(int depthD=maxDepth_h;depthD>=1;--depthD){
//        printf("depthD:%d %d\n",depthD,allNodeNums_D);
        NodeArrayCount_h[depthD]=allNodeNums_D;

        OctNode *uniqueNode_D_1=NULL,*NodeArray_D_1=NULL;
        int D_1Nums=allNodeNums_D/8;
        nByte = 1ll * sizeof(OctNode) * D_1Nums;
        CHECK(cudaMalloc((OctNode **)&uniqueNode_D_1,nByte));
        CHECK(cudaMemset(uniqueNode_D_1,0,nByte));
        int *NodeAddress_D_1=NULL;
        nByte = 1ll * sizeof(int) * D_1Nums;
        CHECK(cudaMalloc((int **)&NodeAddress_D_1,nByte));
        CHECK(cudaMemset(NodeAddress_D_1,0,nByte));
        int uniqueCount_D_1;
        int allNodeNums_D_1;
        KeyValue *uniqueNode_D_1_Idx_To_NodeArray_D_Idx=NULL;
        pipelineUniqueNode_D_1(uniqueNode_D,NodeAddress_D,uniqueCount_D,NodeArray_D,allNodeNums_D,depthD,
                               uniqueNode_D_1,uniqueCount_D_1,uniqueNode_D_1_Idx_To_NodeArray_D_Idx);
        pipelineNodeAddress_D_1(uniqueNode_D_1,uniqueCount_D_1,depthD,
                                NodeAddress_D_1);

        if(depthD>1) {
            int lastAddrD_1;
            CHECK(cudaMemcpy(&lastAddrD_1, NodeAddress_D_1 + uniqueCount_D_1 - 1, sizeof(int), cudaMemcpyDeviceToHost));
            allNodeNums_D_1 = lastAddrD_1 + 8;

            nByte = 1ll * sizeof(OctNode) * allNodeNums_D_1;
            CHECK(cudaMalloc((OctNode **) &NodeArray_D_1, nByte));
            CHECK(cudaMemset(NodeArray_D_1, 0, nByte));

            // update NodeArray_D's parent in this global function
            generateNodeArrayD_1<<<grid, block>>>(uniqueNode_D_1, NodeAddress_D_1, NodeArray_D_1, uniqueCount_D_1, depthD,uniqueNode_D_1_Idx_To_NodeArray_D_Idx,NodeArray_D);
            getLastCudaError("generateNodeArrayD_1 kernel launch");
            checkCudaErrors(cudaDeviceSynchronize());
        }else{
            // D=1, D_1=0
            // the parent of NodeArray_D = 0, don't need to update
            allNodeNums_D_1 = 1;
            NodeArray_D_1=uniqueNode_D_1;
        }

        NodeArrays[depthD-1]=NodeArray_D_1;
        NodeArray_D=NodeArray_D_1;

//        nByte = 1ll * sizeof(OctNode) *uniqueCount_D_1;
//        OctNode *h=(OctNode*)malloc(nByte);
//        cudaMemcpy(h,uniqueNode_D_1,nByte,cudaMemcpyDeviceToHost);
//        for(int i=0;i<uniqueCount_D_1;++i){
//            std::cout<<std::bitset<32>(h[i].key)<<" pidx:"<<h[i].pidx<<" pnum:"<<h[i].pnum<<std::endl;
//        }
//        printf("depth:%d uniqueNode:%d NodeArray:%d\n",depthD,uniqueCount_D_1, allNodeNums_D_1);

        cudaFree(uniqueNode_D);
        uniqueNode_D=uniqueNode_D_1;
        cudaFree(NodeAddress_D);
        NodeAddress_D=NodeAddress_D_1;
        uniqueCount_D=uniqueCount_D_1;
        allNodeNums_D=allNodeNums_D_1;
    }

    NodeArrayCount_h[0]=1;
    for(int i=1;i<=maxDepth_h;++i){
        BaseAddressArray_h[i]=BaseAddressArray_h[i-1]+NodeArrayCount_h[i-1];
//        printf("%d %d\n",BaseAddressArray_h[i],NodeArrayCount_h[i]);
    }

    nByte = 1ll * sizeof(int)*(maxDepth_h+1);
//    int *NodeArrayCount_d=NULL;
//    CHECK(cudaMalloc((int **)&NodeArrayCount_d,nByte));
//    CHECK(cudaMemcpy(NodeArrayCount_d,NodeArrayCount_h,nByte,cudaMemcpyHostToDevice));
    int *BaseAddressArray_d=NULL;
    CHECK(cudaMalloc((int **)&BaseAddressArray_d,nByte));
    CHECK(cudaMemcpy(BaseAddressArray_d,BaseAddressArray_h,nByte,cudaMemcpyHostToDevice));

    nByte = 1ll * sizeof(OctNode)*(BaseAddressArray_h[maxDepth_h]+NodeArrayCount_h[maxDepth_h]);
//    printf("%d\n",BaseAddressArray[maxDepth_h]+NodeArrayCount_h[maxDepth_h]);
    CHECK(cudaMalloc((OctNode **)&NodeArray,nByte));
    for(int i=0;i<=maxDepth_h;++i){
        CHECK(cudaMemcpy(NodeArray+BaseAddressArray_h[i],NodeArrays[i],sizeof(OctNode) * NodeArrayCount_h[i], cudaMemcpyDeviceToDevice ));
        cudaFree(NodeArrays[i]);
    }

    NodeArray_sz=(BaseAddressArray_h[maxDepth_h]+NodeArrayCount_h[maxDepth_h]);
    updateParentChildren<<<grid,block>>>(BaseAddressArray_d,NodeArray,NodeArray_sz);
    getLastCudaError("updateParentChildren kernel launch");
    checkCudaErrors(cudaDeviceSynchronize());

    updateEmptyNodeInfo<<<grid,block>>>(BaseAddressArray_d,NodeArray,NodeArray_sz);
    getLastCudaError("updateEmptyNodeInfo kernel launch");
    checkCudaErrors(cudaDeviceSynchronize());

    cudaFree(BaseAddressArray_d);

    int Node_0_Neighs[27];
    for(int i=0;i<27;++i)
        Node_0_Neighs[i]=-1;
    Node_0_Neighs[13]=0;

    CHECK(cudaMemcpy(NodeArray[0].neighs,Node_0_Neighs,sizeof(int) * 27,cudaMemcpyHostToDevice));


    for(int depth=1;depth<=maxDepth_h;++depth){
        computeNeighbor<<<grid,block>>>(NodeArray,BaseAddressArray_h[depth],BaseAddressArray_h[depth]+NodeArrayCount_h[depth],depth);
        getLastCudaError("computeNeighbor kernel launch");
        checkCudaErrors(cudaDeviceSynchronize());
    }

//    OctNode *a=(OctNode *)malloc(sizeof(OctNode)*NodeArray_sz);
//    cudaMemcpy(a,NodeArray,sizeof(OctNode)*(BaseAddressArray_h[maxDepth_h]+NodeArrayCount_h[maxDepth_h]),cudaMemcpyDeviceToHost);
//    for(int j=0;j<=2;++j) {
//        int all=0;
//        for (int i = BaseAddressArray_h[j]; i < BaseAddressArray_h[j]+10; ++i) {
////            if(a[i].pnum==0) continue;
//            all+=a[i].dnum;
//            std::cout << i << " " <<std::bitset<32>(a[i].key) << " pidx:" << a[i].pidx << " pnum:" << a[i].pnum << " parent:"
//                      << a[i].parent << " didx:"<< a[i].didx << " dnum:" << a[i].dnum << std::endl;
//            for(int k=0;k<8;++k){
//                printf("children[%d]:%d ",k,a[i].children[k]);
//            }
//            puts("");
//            for(int k=0;k<27;++k){
//                printf("neigh[%d]:%d ",k,a[i].neighs[k]);
//            }
//            puts("");
//        }
//        printf("allD:%d\n",all);
//        std::cout<<std::endl;
//    }

    double ed=cpuSecond();
    printf("GPU NodeArray build takes:%lfs\n",ed-mid);

}

__host__ __device__ int getDepth(const int& idxOfNodeArray,int *&BaseAddressArray){
    int depth=0;
#if defined(__CUDA_ARCH__)
    for(depth=0;depth<maxDepth;++depth){
        if(BaseAddressArray[depth] <= idxOfNodeArray && BaseAddressArray[depth+1] > idxOfNodeArray){
            break;
        }
    }
#elif !defined(__CUDA_ARCH__)
    for(depth=0;depth<maxDepth_h;++depth){
        if(BaseAddressArray[depth] <= idxOfNodeArray && BaseAddressArray[depth+1] > idxOfNodeArray){
            break;
        }
    }
#endif
    return depth;
}

__host__ __device__ void getFunctionIdxOfNode(const int& key,const int &depthD,int idx[3]){
    idx[0]=(1<<depthD)-1;
    idx[1]=idx[0];
    idx[2]=idx[1];
#if defined(__CUDA_ARCH__)
    for(int depth=depthD;depth >= 1;--depth){
        int sonKeyX = ( key >> (3 * (maxDepth-depth) + 2) ) & 1;
        int sonKeyY = ( key >> (3 * (maxDepth-depth) + 1) ) & 1;
        int sonKeyZ = ( key >> (3 * (maxDepth-depth)) ) & 1;
        idx[0] += sonKeyX * (1<<(depthD-depth));
        idx[1] += sonKeyY * (1<<(depthD-depth));
        idx[2] += sonKeyZ * (1<<(depthD-depth));
    }
//    if(depthD==2) {
//        printf("%d %d %d\n",idx[0],idx[1],idx[2]);
//    }
#elif !defined(__CUDA_ARCH__)
    for(int depth=depthD;depth >= 1;--depth){
        int sonKeyX = ( key >> (3 * (maxDepth_h-depth) + 2) ) & 1;
        int sonKeyY = ( key >> (3 * (maxDepth_h-depth) + 1) ) & 1;
        int sonKeyZ = ( key >> (3 * (maxDepth_h-depth)) ) & 1;
        idx[0] += sonKeyX * (1<<(depthD-depth));
        idx[1] += sonKeyY * (1<<(depthD-depth));
        idx[2] += sonKeyZ * (1<<(depthD-depth));
    }
#endif
}

__host__ __device__ void getEncodedFunctionIdxOfNode(const int& key,const int &depthD,EncodedIndex *idx){
#if defined(__CUDA_ARCH__)
    *idx = ((1ll<<depthD)-1ll)*(1ll+(1ll<<(maxDepth+1))+(1ll<<(2*(maxDepth+1))) );
    for(int depth=depthD;depth >= 1;--depth){
        int sonKeyX = ( key >> (3 * (maxDepth-depth) + 2) ) & 1;
        int sonKeyY = ( key >> (3 * (maxDepth-depth) + 1) ) & 1;
        int sonKeyZ = ( key >> (3 * (maxDepth-depth)) ) & 1;
        *idx += EncodedIndex(sonKeyX) * (1ll<<(depthD-depth)) +
                EncodedIndex(sonKeyY) * (1ll<<(depthD-depth)) * (1ll<<(maxDepth+1)) +
                EncodedIndex(sonKeyZ) * (1ll<<(depthD-depth)) * (1ll<<(2*(maxDepth+1)));
    }
#elif !defined(__CUDA_ARCH__)
    *idx = ((1ll<<depthD)-1ll)*(1ll+(1ll<<(maxDepth_h+1))+(1ll<<(2*(maxDepth_h+1))) );
    for(int depth=depthD;depth >= 1;--depth){
        int sonKeyX = ( key >> (3 * (maxDepth_h-depth) + 2) ) & 1;
        int sonKeyY = ( key >> (3 * (maxDepth_h-depth) + 1) ) & 1;
        int sonKeyZ = ( key >> (3 * (maxDepth_h-depth)) ) & 1;
        *idx += EncodedIndex(sonKeyX) * (1ll<<(depthD-depth)) +
                EncodedIndex(sonKeyY) * (1ll<<(depthD-depth)) * (1ll<<(maxDepth_h+1)) +
                EncodedIndex(sonKeyZ) * (1ll<<(depthD-depth)) * (1ll<<(2*(maxDepth_h+1)));
    }
#endif
}

__device__ float F_center_width_Point(const ConfirmedPPolynomial<convTimes,convTimes+2> &BaseFunctionMaxDepth_d,const Point3D<float> &center,const float &width,const Point3D<float> &point){
    ConfirmedPPolynomial<convTimes,convTimes+2> thisFunction_X = BaseFunctionMaxDepth_d.shift(center.coords[0]);
    ConfirmedPPolynomial<convTimes,convTimes+2> thisFunction_Y = BaseFunctionMaxDepth_d.shift(center.coords[1]);
    ConfirmedPPolynomial<convTimes,convTimes+2> thisFunction_Z = BaseFunctionMaxDepth_d.shift(center.coords[2]);
    float x=value(thisFunction_X,point.coords[0]);
    float y=value(thisFunction_Y,point.coords[1]);
    float z=value(thisFunction_Z,point.coords[2]);
    float ret = x*y*z;
    switch(normalize){
        case 2:
            ret/=sqrt(1.0/(1<<(maxDepth)) );
            break;
        case 1:
            ret/= 1.0/(1<<(maxDepth)) ;
            break;
    }
    return ret;
}

__global__ void computeVectorField(ConfirmedPPolynomial<convTimes,convTimes+2> *BaseFunctionMaxDepth_d,Point3D<float> *samplePoints_d,Point3D<float> *sampleNormals_d,OctNode *NodeArray,int left,int right,Point3D<float> *VectorField){
    int stride=gridDim.x * gridDim.y * gridDim.z * blockDim.x * blockDim.y * blockDim.z;
    int blockId = (gridDim.x * blockIdx.y) + blockIdx.x;
    int offset= (blockId * (blockDim.x * blockDim.y)) + (threadIdx.y * blockDim.x) + threadIdx.x;
    offset+=left;
    for(int i=offset;i<right;i+=stride){
        int idx[3];
        float width;
        getFunctionIdxOfNode(NodeArray[i].key,maxDepth,idx);
        Point3D<float> o_c;
        BinaryNode<float>::CenterAndWidth(idx[0],o_c.coords[0],width);
        BinaryNode<float>::CenterAndWidth(idx[1],o_c.coords[1],width);
        BinaryNode<float>::CenterAndWidth(idx[2],o_c.coords[2],width);
        int IdxInMaxDepth=i-left;
        Point3D<float> val;
        for(int j=0;j<27;++j){
            int neigh=NodeArray[i].neighs[j];
            if(neigh!=-1){
                for(int k=0;k<NodeArray[neigh].pnum;++k){
                    int pointIdx=NodeArray[neigh].pidx+k;
                    float weight= F_center_width_Point(*BaseFunctionMaxDepth_d,samplePoints_d[pointIdx],width,o_c);
                    val.coords[0] += weight * sampleNormals_d[pointIdx].coords[0];
                    val.coords[1] += weight * sampleNormals_d[pointIdx].coords[1];
                    val.coords[2] += weight * sampleNormals_d[pointIdx].coords[2];
                }
            }
        }
        VectorField[IdxInMaxDepth].coords[0] += val.coords[0];
        VectorField[IdxInMaxDepth].coords[1] += val.coords[1];
        VectorField[IdxInMaxDepth].coords[2] += val.coords[2];
//        printf("%d %f\n",IdxInMaxDepth,VectorField[IdxInMaxDepth].coords[0]);
    }
}

__host__ __device__ float DotProduct(const Point3D<float> &p1,const Point3D<float> &p2){
    float res=0;
    res += p1.coords[0]*p2.coords[0];
    res += p1.coords[1]*p2.coords[1];
    res += p1.coords[2]*p2.coords[2];
    return res;
}

__host__ __device__ __forceinline__ bool IsDecodedFunctionIndexValid(const int (&idx)[3],int res)
{
    return idx[0] >= 0 && idx[0] < res &&
           idx[1] >= 0 && idx[1] < res &&
           idx[2] >= 0 && idx[2] < res;
}

//deprecated
__global__ void precomputeFunctionIdxOfNode(int *BaseAddressArray_d,OctNode *NodeArray,int NodeArray_sz,int *NodeIdxInFunction){
    int stride=gridDim.x * gridDim.y * gridDim.z * blockDim.x * blockDim.y * blockDim.z;
    int blockId = (gridDim.x * blockIdx.y) + blockIdx.x;
    int offset= (blockId * (blockDim.x * blockDim.y)) + (threadIdx.y * blockDim.x) + threadIdx.x;
    for(int i=offset;i<NodeArray_sz;i+=stride){
        int depthD= getDepth(i,BaseAddressArray_d);
        getFunctionIdxOfNode(NodeArray[i].key,depthD,NodeIdxInFunction+3*i);
    }
}

__global__ void precomputeEncodedFunctionIdxOfNode(int *BaseAddressArray_d,OctNode *NodeArray,int NodeArray_sz,EncodedIndex *NodeIdxInFunction){
    int stride=gridDim.x * gridDim.y * gridDim.z * blockDim.x * blockDim.y * blockDim.z;
    int blockId = (gridDim.x * blockIdx.y) + blockIdx.x;
    int offset= (blockId * (blockDim.x * blockDim.y)) + (threadIdx.y * blockDim.x) + threadIdx.x;
    for(int i=offset;i<NodeArray_sz;i+=stride){
        int depthD= getDepth(i,BaseAddressArray_d);
        getEncodedFunctionIdxOfNode(NodeArray[i].key,depthD,NodeIdxInFunction+i);
    }
}

__global__ void precomputeEncodedFunctionIdxOfNode(OctNode *NodeArray,int NodeArray_sz,
                                                   int *DepthBuffer,EncodedIndex *NodeIdxInFunction)
{
    int stride=gridDim.x * gridDim.y * gridDim.z * blockDim.x * blockDim.y * blockDim.z;
    int blockId = (gridDim.x * blockIdx.y) + blockIdx.x;
    int offset= (blockId * (blockDim.x * blockDim.y)) + (threadIdx.y * blockDim.x) + threadIdx.x;
    for(int i=offset;i<NodeArray_sz;i+=stride){
        int depthD= DepthBuffer[i];
        getEncodedFunctionIdxOfNode(NodeArray[i].key,depthD,NodeIdxInFunction+i);
    }
}

__global__ void computeEncodedFinerNodesDivergence(int *BaseAddressArray_d, EncodedIndex *EncodedNodeIdxInFunction,
                                                   OctNode *NodeArray, int left, int right,
                                                   Point3D<float> *VectorField,const double *dot_F_DF,
                                                   float *Divergence,int NodeArray_sz) {
    int stride=gridDim.x * gridDim.y * gridDim.z * blockDim.x * blockDim.y * blockDim.z;
    int blockId = (gridDim.x * blockIdx.y) + blockIdx.x;
    int offset= (blockId * (blockDim.x * blockDim.y)) + (threadIdx.y * blockDim.x) + threadIdx.x;
    offset+=left;
    int maxD=maxDepth;
    int start_D=BaseAddressArray_d[maxD];
    int maxDepthNodeCount = NodeArray_sz - start_D;
    int res=resolution;
    EncodedIndex decode_offset1=(1ll<<(maxD+1));
    EncodedIndex decode_offset2=(1ll<<(2*(maxD+1)));
    for(int i=offset;i<right;i+=stride) {
        double val=0;
#pragma unroll
        for(int j=0;j<27;++j){
            int neighIdx=NodeArray[i].neighs[j];
            if(neighIdx < 0 || neighIdx >= NodeArray_sz) continue;
            for(int k=0;k<NodeArray[neighIdx].dnum;++k){
                int Node_D_Idx=NodeArray[neighIdx].didx + k ;
                if(Node_D_Idx < 0 || Node_D_Idx >= maxDepthNodeCount) continue;
                const Point3D<float> &vo = VectorField[Node_D_Idx];

                int idxO_1[3],idxO_2[3];

                EncodedIndex encode_idx=EncodedNodeIdxInFunction[i];
                idxO_1[0]=encode_idx%decode_offset1;
                idxO_1[1]=(encode_idx/decode_offset1)%decode_offset1;
                idxO_1[2]=encode_idx/decode_offset2;
                if(!IsDecodedFunctionIndexValid(idxO_1,res)) continue;

                encode_idx=EncodedNodeIdxInFunction[start_D + Node_D_Idx];
                idxO_2[0]=encode_idx%decode_offset1;
                idxO_2[1]=(encode_idx/decode_offset1)%decode_offset1;
                idxO_2[2]=encode_idx/decode_offset2;
                if(!IsDecodedFunctionIndexValid(idxO_2,res)) continue;

                int scratch[3];
//                scratch[0] = idxO_1[0] * res + idxO_2[0];
//                scratch[1] = idxO_1[1] * res + idxO_2[1];
//                scratch[2] = idxO_1[2] * res + idxO_2[2];
                scratch[0] = idxO_1[0] + idxO_2[0] * res;
                scratch[1] = idxO_1[1] + idxO_2[1] * res;
                scratch[2] = idxO_1[2] + idxO_2[2] * res;

                Point3D<float> uo;
                uo.coords[0]=dot_F_DF[scratch[0]];
                uo.coords[1]=dot_F_DF[scratch[1]];
                uo.coords[2]=dot_F_DF[scratch[2]];
                val += DotProduct(vo,uo);
            }
        }
        Divergence[i] = val;
//        printf("%d %f\n",i,val);
    }
}

__global__ void computeCoverNums(OctNode *NodeArray,int idx,int NodeArray_sz,int *coverNums){
    *coverNums=0;
    for(int i=0;i<27;++i){
        int neigh=NodeArray[idx].neighs[i];
        if(neigh >= 0 && neigh < NodeArray_sz){
            *(coverNums+i+1) = NodeArray[neigh].dnum + *(coverNums+i);
        }else{
            *(coverNums+i+1) = *(coverNums+i);
        }
    }
}

__device__ int getNeighIdx(int *&coverNums,int threadId){
    int neighIdx=0;
    for(neighIdx=0;neighIdx<27;++neighIdx){
        if(coverNums[neighIdx] <= threadId && coverNums[neighIdx+1] > threadId){
            break;
        }
    }
    return neighIdx;
}

__global__ void generateDIdxArray(OctNode *NodeArray,int idx,int NodeArray_sz,int *coverNums,int *DIdxArray){
    int stride=gridDim.x * gridDim.y * gridDim.z * blockDim.x * blockDim.y * blockDim.z;
    int blockId = (gridDim.x * blockIdx.y) + blockIdx.x;
    int offset= (blockId * (blockDim.x * blockDim.y)) + (threadIdx.y * blockDim.x) + threadIdx.x;
    int size=coverNums[27];
    for(int i=offset;i<size;i+=stride){
        int neighIdx= getNeighIdx(coverNums,i);
        int owner = NodeArray[idx].neighs[neighIdx];
        if(owner < 0 || owner >= NodeArray_sz){
            DIdxArray[i] = -1;
            continue;
        }
        int st=NodeArray[owner].didx;
        DIdxArray[i]= st + i - coverNums[neighIdx];
    }
}


__global__ void computeEncodedCoarserNodesDivergence(int *DIdxArray,int coverNums,int *BaseAddressArray_d,
                                                     EncodedIndex *NodeIdxInFunction,
                                                     Point3D<float> *VectorField,const double *dot_F_DF,
                                                     int idx,float *divg,int NodeArray_sz){
    int stride=gridDim.x * gridDim.y * gridDim.z * blockDim.x * blockDim.y * blockDim.z;
    int blockId = (gridDim.x * blockIdx.y) + blockIdx.x;
    int offset= (blockId * (blockDim.x * blockDim.y)) + (threadIdx.y * blockDim.x) + threadIdx.x;
    int maxD=maxDepth;
    int start_D=BaseAddressArray_d[maxD];
    int maxDepthNodeCount = NodeArray_sz - start_D;
    int res=resolution;
    EncodedIndex decode_offset1=(1ll<<(maxD+1));
    EncodedIndex decode_offset2=(1ll<<(2*(maxD+1)));

    for(int i=offset;i<coverNums;i+=stride){
        int DIdx=DIdxArray[i];
        if(DIdx < 0 || DIdx >= maxDepthNodeCount) continue;
        const Point3D<float> &vo = VectorField[DIdx];

        int idxO_1[3],idxO_2[3];

        EncodedIndex encode_idx=NodeIdxInFunction[idx];
        idxO_1[0]=encode_idx%decode_offset1;
        idxO_1[1]=(encode_idx/decode_offset1)%decode_offset1;
        idxO_1[2]=encode_idx/decode_offset2;
        if(!IsDecodedFunctionIndexValid(idxO_1,res)) continue;

        encode_idx=NodeIdxInFunction[start_D+DIdx];
        idxO_2[0]=encode_idx%decode_offset1;
        idxO_2[1]=(encode_idx/decode_offset1)%decode_offset1;
        idxO_2[2]=encode_idx/decode_offset2;
        if(!IsDecodedFunctionIndexValid(idxO_2,res)) continue;

        int scratch[3];
//        scratch[0] = idxO_1[0] * res + idxO_2[0];
//        scratch[1] = idxO_1[1] * res + idxO_2[1];
//        scratch[2] = idxO_1[2] * res + idxO_2[2];
        scratch[0] = idxO_1[0] + idxO_2[0] * res;
        scratch[1] = idxO_1[1] + idxO_2[1] * res;
        scratch[2] = idxO_1[2] + idxO_2[2] * res;

        Point3D<float> uo;
        uo.coords[0]=dot_F_DF[scratch[0]];
        uo.coords[1]=dot_F_DF[scratch[1]];
        uo.coords[2]=dot_F_DF[scratch[2]];

        divg[i] = DotProduct(vo,uo);
    }
}

__device__ double GetLaplacianEntry(double *&dot_F_F,double *&dot_F_D2F,
                                    const int (&idx)[3])
{
    double dot[3];
    dot[0]=dot_F_F[idx[0]];
    dot[1]=dot_F_F[idx[1]];
    dot[2]=dot_F_F[idx[2]];
    double Entry=(
            dot_F_D2F[idx[0]]*dot[1]*dot[2]+
            dot_F_D2F[idx[1]]*dot[0]*dot[2]+
            dot_F_D2F[idx[2]]*dot[0]*dot[1]
    );
    return Entry;
    // return float(dot_F_F[idx[0]] * dot_F_F[idx[1]] * dot_F_F[idx[2]]
    //             * (dot_F_D2F[idx[0]] + dot_F_D2F[idx[1]] + dot_F_D2F[idx[2]]) );
}

__global__ void GenerateSingleNodeLaplacian(double *dot_F_F,double *dot_F_D2F,
                                            EncodedIndex *EncodedNodeIdxInFunction,OctNode *NodeArray,
                                            int left,int right,int NodeArray_sz,
                                            int *rowCount,int *colIdx,float *val,
                                            int *debugCounters)
{
    int stride=gridDim.x * gridDim.y * gridDim.z * blockDim.x * blockDim.y * blockDim.z;
    int blockId = (gridDim.x * blockIdx.y) + blockIdx.x;
    int offset= (blockId * (blockDim.x * blockDim.y)) + (threadIdx.y * blockDim.x) + threadIdx.x;
    int res=resolution;
    int maxD=maxDepth;
    offset+=left;
    double eps=EPSILON;

    EncodedIndex decode_offset1=(1ll<<(maxD+1));
    EncodedIndex decode_offset2=(1ll<<(2*(maxD+1)));

    for(int i=offset;i<right;i+=stride){
        int cnt=0;
        int rowIdx=i-left;
        int colStart=rowIdx * 27;

        int idxO_1[3];
        EncodedIndex encode_idx=EncodedNodeIdxInFunction[i];
        idxO_1[0]=encode_idx%decode_offset1;
        idxO_1[1]=(encode_idx/decode_offset1)%decode_offset1;
        idxO_1[2]=encode_idx/decode_offset2;
        if(!IsDecodedFunctionIndexValid(idxO_1,res)){
            atomicAdd(debugCounters + 0,1);
            rowCount[rowIdx]=0;
            continue;
        }

        for(int j=0;j<27;++j){
            int neigh=NodeArray[i].neighs[j];
            if(neigh == -1) continue;
            if(neigh < 0 || neigh >= NodeArray_sz){
                atomicAdd(debugCounters + 1,1);
                continue;
            }
            if(neigh < left || neigh >= right){
                atomicAdd(debugCounters + 2,1);
                continue;
            }

            int colIndex=neigh-left;

            int idxO_2[3];
            encode_idx=EncodedNodeIdxInFunction[neigh];
            idxO_2[0]=encode_idx%decode_offset1;
            idxO_2[1]=(encode_idx/decode_offset1)%decode_offset1;
            idxO_2[2]=encode_idx/decode_offset2;
            if(!IsDecodedFunctionIndexValid(idxO_2,res)){
                atomicAdd(debugCounters + 3,1);
                continue;
            }

            int scratch[3];
            scratch[0] = idxO_1[0] * res + idxO_2[0];
            scratch[1] = idxO_1[1] * res + idxO_2[1];
            scratch[2] = idxO_1[2] * res + idxO_2[2];

            double LaplacianEntryValue= GetLaplacianEntry(dot_F_F,dot_F_D2F,scratch);
            if(fabs(LaplacianEntryValue) > eps) {
                colIdx[colStart + cnt] = colIndex;
                val[colStart + cnt] = LaplacianEntryValue;
                ++cnt;
            }
        }
        rowCount[rowIdx]=cnt;
    }
}

struct validEntry{
    __device__ bool operator()(const int &x){
        return x >= 0;
    }
};



__host__ void LaplacianIteration(int *BaseAddressArray_h, int *NodeArrayCount_h, const int& nowDepth,   //host
                                 EncodedIndex *EncodedNodeIdxInFunction, OctNode *NodeArray, float *Divergence,//device
                                 const int &NodeArray_sz,
                                 double *dot_F_F,double *dot_F_D2F,
                                 float *&d_x)
{
    float total_time=0.0f;
    dim3 grid(32);
    dim3 block(32);
    long long nByte;
    nByte = 1ll * sizeof(float) * NodeArray_sz;
    CHECK(cudaMallocManaged((float**)&d_x,nByte));

    // run iteration for single depth nodes
    for(int i=0;i<=maxDepth_h;++i){
        printf("Depth %d Itetation...\n",i);
        int nowDepthNodesNum=NodeArrayCount_h[i];

        int *rowCount = NULL;
        nByte = 1ll * sizeof(int) * (nowDepthNodesNum+2);
        CHECK(cudaMallocManaged((int**)&rowCount,nByte));
        CHECK(cudaMemset(rowCount,0,nByte));

        int *colIdx = NULL;
        nByte = 1ll * sizeof(int) * nowDepthNodesNum * 27;
        CHECK(cudaMallocManaged((int**)&colIdx,nByte));
        CHECK(cudaMemset(colIdx,-1,nByte));

        float *val = NULL;
        nByte = 1ll * sizeof(float) * nowDepthNodesNum * 27;
        CHECK(cudaMallocManaged((float**)&val,nByte));
//        CHECK(cudaMemset(val,0,nByte));

        int *laplacianDebugCounters = NULL;
        CHECK(cudaMallocManaged((int**)&laplacianDebugCounters,4 * sizeof(int)));
        CHECK(cudaMemset(laplacianDebugCounters,0,4 * sizeof(int)));

        GenerateSingleNodeLaplacian<<<grid,block>>>(dot_F_F,dot_F_D2F,
                                EncodedNodeIdxInFunction,NodeArray,
                                BaseAddressArray_h[i],BaseAddressArray_h[i]+nowDepthNodesNum,NodeArray_sz,
                                rowCount + 1,colIdx,val,laplacianDebugCounters);
        getLastCudaError("GenerateSingleNodeLaplacian kernel launch");
        checkCudaErrors(cudaDeviceSynchronize());
        if(laplacianDebugCounters[0] || laplacianDebugCounters[1] ||
           laplacianDebugCounters[2] || laplacianDebugCounters[3]){
            printf("DEBUG: depth %d Laplacian guards center=%d invalid_neigh=%d cross_depth=%d neigh_encode=%d\n",
                   i,
                   laplacianDebugCounters[0],
                   laplacianDebugCounters[1],
                   laplacianDebugCounters[2],
                   laplacianDebugCounters[3]);
        }


        thrust::device_ptr<int> rowCount_ptr=thrust::device_pointer_cast<int>(rowCount);
//        int valNums_test=thrust::reduce(rowCount_ptr + 1,rowCount_ptr+nowDepthNodesNum + 1);

        int *RowBaseAddress = NULL;
        // first address number is meaningless
        nByte = 1ll * sizeof(int) * (nowDepthNodesNum + 2);
        CHECK(cudaMallocManaged((int**)&RowBaseAddress,nByte));
        thrust::device_ptr<int> RowBaseAddress_ptr=thrust::device_pointer_cast<int>(RowBaseAddress);
//        int temp=1;
//        CHECK(cudaMemcpy(rowCount,&temp,sizeof(int),cudaMemcpyHostToDevice));
        thrust::exclusive_scan(rowCount_ptr,rowCount_ptr+nowDepthNodesNum+1,RowBaseAddress_ptr);
        cudaDeviceSynchronize();
        int valNums;
        int lastRowNum;
        CHECK(cudaMemcpy(&valNums,RowBaseAddress+nowDepthNodesNum,sizeof(int),cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(&lastRowNum,rowCount+nowDepthNodesNum,sizeof(int),cudaMemcpyDeviceToHost));
        valNums+=lastRowNum;
        CHECK(cudaMemcpy(RowBaseAddress+nowDepthNodesNum+1,&valNums,sizeof(int),cudaMemcpyHostToDevice));

//        --valNums;
//        assert(valNums == valNums_test);


        int *MergedColIdx = NULL;
        nByte = 1ll * sizeof(int) * valNums;
        CHECK(cudaMallocManaged((int**)&MergedColIdx,nByte));
        thrust::device_ptr<int> colIdx_ptr=thrust::device_pointer_cast<int>(colIdx);
        thrust::device_ptr<int> MergedColIdx_ptr=thrust::device_pointer_cast<int>(MergedColIdx);

        float *MergedVal = NULL;
        nByte = 1ll * sizeof(float) * valNums;
        CHECK(cudaMallocManaged((float**)&MergedVal,nByte));
        thrust::device_ptr<float> val_ptr=thrust::device_pointer_cast<float>(val);
        thrust::device_ptr<float> MergedVal_ptr=thrust::device_pointer_cast<float>(MergedVal);

        thrust::device_ptr<float> MergedVal_end=thrust::copy_if(val_ptr,val_ptr+nowDepthNodesNum*27,colIdx_ptr,MergedVal_ptr,validEntry());
        thrust::device_ptr<int> MergedColIdx_end=thrust::copy_if(colIdx,colIdx+nowDepthNodesNum*27,MergedColIdx_ptr,validEntry());

        assert(MergedVal_end-MergedVal_ptr == valNums);
        assert(MergedColIdx_end-MergedColIdx_ptr == valNums);

        printf("valNums:%d\n",valNums);
//        for(int j=0;j<valNums;++j){
//            printf("matrix:%f\n",MergedVal[j]);
//        }
//
//        for(int j=0;j<nowDepthNodesNum;++j){
//            printf("V:%f\n",Divergence[BaseAddressArray_h[i]+j]);
//        }
        total_time += solverCG_DeviceToDevice(nowDepthNodesNum,valNums,
                                              RowBaseAddress+1,
                                              MergedColIdx,
                                              MergedVal,
                                              Divergence+BaseAddressArray_h[i],
                                              d_x+BaseAddressArray_h[i]);

//        for(int j=0;j<nowDepthNodesNum;++j){
//            printf("X:%f\n",d_x[BaseAddressArray_h[i]+j]);
//        }

        cudaFree(rowCount);
        cudaFree(colIdx);
        cudaFree(val);
        cudaFree(laplacianDebugCounters);
        cudaFree(RowBaseAddress);
        cudaFree(MergedColIdx);
        cudaFree(MergedVal);
    }

    printf("Pure CG solving process takes:%fms\n",total_time);
}

__global__ void calculatePointsImplicitFunctionValue(Point3D<float> *samplePoints_d,int *PointToNodeArrayD,int count,int start_D,
                                                     OctNode *NodeArray,float *d_x,
                                                     EncodedIndex *EncodedNodeIdxInFunction, ConfirmedPPolynomial<convTimes+1,convTimes+2> *baseFunctions_d,
                                                     float *pointValue,int NodeArray_sz,int *debugCounters)
{
//    printf("count:%d\n",count);
    int stride=gridDim.x * gridDim.y * gridDim.z * blockDim.x * blockDim.y * blockDim.z;
    int blockId = (gridDim.x * blockIdx.y) + blockIdx.x;
    int offset= (blockId * (blockDim.x * blockDim.y)) + (threadIdx.y * blockDim.x) + threadIdx.x;
    int maxD=maxDepth;
    int maxDepthNodeCount = NodeArray_sz - start_D;
    EncodedIndex decode_offset1=(1ll<<(maxD+1));
    EncodedIndex decode_offset2=(1ll<<(2*(maxD+1)));
    for(int i=offset;i<count;i+=stride){
        int leafLocalIdx = PointToNodeArrayD[i];
        if(leafLocalIdx < 0 || leafLocalIdx >= maxDepthNodeCount){
            atomicAdd(debugCounters + 0,1);
            pointValue[i]=0.0f;
            continue;
        }
        int leaveNodeIdx = start_D + leafLocalIdx;
        int nowNode = leaveNodeIdx;
        float val=0.0f;
        Point3D<float> samplePoint=samplePoints_d[i];
        while(nowNode != -1){
            if(nowNode < 0 || nowNode >= NodeArray_sz){
                atomicAdd(debugCounters + 1,1);
                break;
            }
            for(int j=0;j<27;++j){
                int neigh = NodeArray[nowNode].neighs[j];
                if(neigh >= 0 && neigh < NodeArray_sz){

                    int idxO[3];
                    EncodedIndex encode_idx=EncodedNodeIdxInFunction[neigh];
                    idxO[0]=encode_idx%decode_offset1;
                    idxO[1]=(encode_idx/decode_offset1)%decode_offset1;
                    idxO[2]=encode_idx/decode_offset2;
                    if(!IsDecodedFunctionIndexValid(idxO,resolution)){
                        atomicAdd(debugCounters + 2,1);
                        continue;
                    }

                    ConfirmedPPolynomial<convTimes+1,convTimes+2> funcX=baseFunctions_d[idxO[0]];
                    ConfirmedPPolynomial<convTimes+1,convTimes+2> funcY=baseFunctions_d[idxO[1]];
                    ConfirmedPPolynomial<convTimes+1,convTimes+2> funcZ=baseFunctions_d[idxO[2]];

                    val += d_x[neigh] * value(funcX,samplePoint.coords[0])
                                      * value(funcY,samplePoint.coords[1])
                                      * value(funcZ,samplePoint.coords[2]);
//                    printf("%f %f %f %f\n",d_x[neigh],value(funcX,samplePoint.coords[0]),
//                           value(funcY,samplePoint.coords[1]),
//                           value(funcZ,samplePoint.coords[2]));
//                    printf("val:%f ",val);
//                    printf("d_x:%f ",d_x[neigh]);
                }
            }
            int parent = NodeArray[nowNode].parent;
            if(parent < -1 || parent >= NodeArray_sz){
                atomicAdd(debugCounters + 3,1);
                break;
            }
            nowNode = parent;
        }
        pointValue[i]=val;
//        printf("%d: %f\n",i,val);
    }
}

// deprecated
__host__ __device__ void getNodeCenter(const int &key,Point3D<float> &myCenter){
    myCenter.coords[0]=float(0.5);
    myCenter.coords[1]=float(0.5);
    myCenter.coords[2]=float(0.5);
    float myWidth=0.25f;
    for(int i=maxDepth-1;i>=0;--i){
        if(( key >> (3 * i + 2) ) & 1)
            myCenter.coords[0] += myWidth;
        else myCenter.coords[0] -= myWidth;
        if(( key >> (3 * i + 1) ) & 1)
            myCenter.coords[1] += myWidth;
        else myCenter.coords[1] -=myWidth;
        if(( key >> (3 * i) ) & 1)
            myCenter.coords[2] += myWidth;
        else myCenter.coords[2] -=myWidth;
        myWidth/=2;
    }
}

__host__ __device__ void getNodeCenterAllDepth(const int &key,Point3D<float> &myCenter,int nowDepth){
    myCenter.coords[0]=float(0.5);
    myCenter.coords[1]=float(0.5);
    myCenter.coords[2]=float(0.5);
    float myWidth=0.25f;
    for(int i=maxDepth-1;i>=(maxDepth-nowDepth);--i){
        if(( key >> (3 * i + 2) ) & 1)
            myCenter.coords[0] += myWidth;
        else myCenter.coords[0] -= myWidth;
        if(( key >> (3 * i + 1) ) & 1)
            myCenter.coords[1] += myWidth;
        else myCenter.coords[1] -=myWidth;
        if(( key >> (3 * i) ) & 1)
            myCenter.coords[2] += myWidth;
        else myCenter.coords[2] -=myWidth;
        myWidth/=2;
    }
}


__global__ void precomputeDepthAndCenter(int *BaseAddressArray_d,OctNode *NodeArray,int NodeArray_sz,
                                         int *DepthBuffer,Point3D<float> *CenterBuffer)
{
    int stride=gridDim.x * gridDim.y * gridDim.z * blockDim.x * blockDim.y * blockDim.z;
    int blockId = (gridDim.x * blockIdx.y) + blockIdx.x;
    int offset= (blockId * (blockDim.x * blockDim.y)) + (threadIdx.y * blockDim.x) + threadIdx.x;
    for(int i=offset;i<NodeArray_sz;i+=stride){
        int nowDepth = getDepth(i,BaseAddressArray_d);
        DepthBuffer[i]= nowDepth;
        Point3D<float> nowCenter;
        getNodeCenterAllDepth(NodeArray[i].key,nowCenter,nowDepth);
        CenterBuffer[i]=nowCenter;
    }
}

__global__ void initVertexOwner(OctNode *NodeArray,int left,int right,
                                VertexNode *preVertexArray,
                                int *DepthBuffer,Point3D<float> *CenterBuffer){
    int stride=gridDim.x * gridDim.y * gridDim.z * blockDim.x * blockDim.y * blockDim.z;
    int blockId = (gridDim.x * blockIdx.y) + blockIdx.x;
    int offset= (blockId * (blockDim.x * blockDim.y)) + (threadIdx.y * blockDim.x) + threadIdx.x;
    offset+=left;
    int NodeOwnerKey[8];
    int NodeOwnerIdx[8];
    for(int i=offset;i<right;i+=stride){
        int depth = DepthBuffer[i];
        float halfWidth = 1.0f/(1<<(depth+1));
        float Width = 1.0f/(1<<depth);
        float Widthsq = Width * Width;
        Point3D<float> neighCenter[27];
        int neigh[27];
#pragma unroll
        for(int k=0;k<27;++k){
            neigh[k]=NodeArray[i].neighs[k];
            if(neigh[k] != -1){
                neighCenter[k]=CenterBuffer[neigh[k]];
            }
        }
        const Point3D<float> &nodeCenter = neighCenter[13];

        Point3D<float> vertexPos[8];
#pragma unroll
        for(int j=0;j<8;++j) {
            vertexPos[j].coords[0] = nodeCenter.coords[0] + (2 * (j & 1) - 1) * halfWidth;
            vertexPos[j].coords[1] = nodeCenter.coords[1] + (2 * ((j & 2) >> 1) - 1) * halfWidth;
            vertexPos[j].coords[2] = nodeCenter.coords[2] + (2 * ((j & 4) >> 2) - 1) * halfWidth;
        }

#pragma unroll
        for(int j=0;j<8;++j)
            NodeOwnerKey[j]=0x7fffffff;
#pragma unroll
        for(int j=0;j<8;++j)
            NodeOwnerIdx[j]=-1;
        for(int j=0;j<8;++j){
            for(int k=0;k<27;++k){
                if(neigh[k] != -1 && SquareDistance(vertexPos[j],neighCenter[k]) < Widthsq){
                    int neighKey=NodeArray[neigh[k]].key;
                    if(NodeOwnerKey[j]>neighKey){
                        NodeOwnerKey[j]=neighKey;
                        NodeOwnerIdx[j]=neigh[k];
                    }
                }
            }
        }
#pragma unroll
        for(int j=0;j<8;++j) {
            if(NodeOwnerIdx[j] == i) {
                int vertexIdx = 8 * (i - left) + j;
                preVertexArray[vertexIdx].ownerNodeIdx = i;
                preVertexArray[vertexIdx].pos.coords[0] = vertexPos[j].coords[0] ;
                preVertexArray[vertexIdx].pos.coords[1] = vertexPos[j].coords[1] ;
                preVertexArray[vertexIdx].pos.coords[2] = vertexPos[j].coords[2] ;
                preVertexArray[vertexIdx].vertexKind = j;
                preVertexArray[vertexIdx].depth = depth;
            }
        }
    }
}

// only process vertex at maxDepth
__global__ void initSubdivideVertexOwner(int NodeArray_sz,
                                         OctNode *SubdivideArray,int left,int right,
                                         VertexNode *SubdividePreVertexArray,
                                         Point3D<float> *SubdivideArrayCenterBuffer){
    int stride=gridDim.x * gridDim.y * gridDim.z * blockDim.x * blockDim.y * blockDim.z;
    int blockId = (gridDim.x * blockIdx.y) + blockIdx.x;
    int offset= (blockId * (blockDim.x * blockDim.y)) + (threadIdx.y * blockDim.x) + threadIdx.x;
    offset+=left;
    int NodeOwnerKey[8];
    int NodeOwnerIdx[8];
    for(int i=offset;i<right;i+=stride){
        int depth = maxDepth;
        float halfWidth = 1.0f/(1<<(depth+1));
        float Width = 1.0f/(1<<depth);
        float Widthsq = Width * Width;
        Point3D<float> neighCenter[27];
        int neigh[27];
#pragma unroll
        for(int k=0;k<27;++k){
            neigh[k]=SubdivideArray[i].neighs[k];
            if(neigh[k] != -1 && neigh[k] >= NodeArray_sz){
                neighCenter[k] = SubdivideArrayCenterBuffer[neigh[k] - NodeArray_sz];
            }
        }
        const Point3D<float> &nodeCenter = neighCenter[13];

        Point3D<float> vertexPos[8];
#pragma unroll
        for(int j=0;j<8;++j) {
            vertexPos[j].coords[0] = nodeCenter.coords[0] + (2 * (j & 1) - 1) * halfWidth;
            vertexPos[j].coords[1] = nodeCenter.coords[1] + (2 * ((j & 2) >> 1) - 1) * halfWidth;
            vertexPos[j].coords[2] = nodeCenter.coords[2] + (2 * ((j & 4) >> 2) - 1) * halfWidth;
        }

#pragma unroll
        for(int j=0;j<8;++j)
            NodeOwnerKey[j]=0x7fffffff;
#pragma unroll
        for(int j=0;j<8;++j)
            NodeOwnerIdx[j]=-1;
        for(int j=0;j<8;++j){
            for(int k=0;k<27;++k){
                if(neigh[k] != -1 && SquareDistance(vertexPos[j],neighCenter[k]) < Widthsq){
                    int neighKey;
                    if(neigh[k] < NodeArray_sz) continue;
                    else
                        neighKey=SubdivideArray[neigh[k]-NodeArray_sz].key;
                    if(NodeOwnerKey[j]>neighKey){
                        NodeOwnerKey[j]=neighKey;
                        NodeOwnerIdx[j]=neigh[k];
                    }
                }
            }
        }
#pragma unroll
        for(int j=0;j<8;++j) {
            if(NodeOwnerIdx[j] == NodeArray_sz + i) {
                int vertexIdx = 8 * (i - left) + j;
                SubdividePreVertexArray[vertexIdx].ownerNodeIdx = NodeOwnerIdx[j];
                SubdividePreVertexArray[vertexIdx].pos.coords[0] = vertexPos[j].coords[0] ;
                SubdividePreVertexArray[vertexIdx].pos.coords[1] = vertexPos[j].coords[1] ;
                SubdividePreVertexArray[vertexIdx].pos.coords[2] = vertexPos[j].coords[2] ;
                SubdividePreVertexArray[vertexIdx].vertexKind = j;
                SubdividePreVertexArray[vertexIdx].depth = depth;
            }
        }
    }
}

// only process vertex at maxDepth
__global__ void initSubdivideVertexOwner(int NodeArray_sz,
                                         EasyOctNode *SubdivideArray,int left,int right,
                                         VertexNode *SubdividePreVertexArray,
                                         Point3D<float> *SubdivideArrayCenterBuffer){
    int stride=gridDim.x * gridDim.y * gridDim.z * blockDim.x * blockDim.y * blockDim.z;
    int blockId = (gridDim.x * blockIdx.y) + blockIdx.x;
    int offset= (blockId * (blockDim.x * blockDim.y)) + (threadIdx.y * blockDim.x) + threadIdx.x;
    offset+=left;
    int NodeOwnerKey[8];
    int NodeOwnerIdx[8];
    for(int i=offset;i<right;i+=stride){
        int depth = maxDepth;
        float halfWidth = 1.0f/(1<<(depth+1));
        float Width = 1.0f/(1<<depth);
        float Widthsq = Width * Width;
        Point3D<float> neighCenter[27];
        int neigh[27];
#pragma unroll
        for(int k=0;k<27;++k){
            neigh[k]=SubdivideArray[i].neighs[k];
            if(neigh[k] != -1 && neigh[k] >= NodeArray_sz){
                neighCenter[k] = SubdivideArrayCenterBuffer[neigh[k] - NodeArray_sz];
            }
        }
        const Point3D<float> &nodeCenter = neighCenter[13];

        Point3D<float> vertexPos[8];
#pragma unroll
        for(int j=0;j<8;++j) {
            vertexPos[j].coords[0] = nodeCenter.coords[0] + (2 * (j & 1) - 1) * halfWidth;
            vertexPos[j].coords[1] = nodeCenter.coords[1] + (2 * ((j & 2) >> 1) - 1) * halfWidth;
            vertexPos[j].coords[2] = nodeCenter.coords[2] + (2 * ((j & 4) >> 2) - 1) * halfWidth;
        }

#pragma unroll
        for(int j=0;j<8;++j)
            NodeOwnerKey[j]=0x7fffffff;
#pragma unroll
        for(int j=0;j<8;++j)
            NodeOwnerIdx[j]=-1;
        for(int j=0;j<8;++j){
            for(int k=0;k<27;++k){
                if(neigh[k] != -1 && SquareDistance(vertexPos[j],neighCenter[k]) < Widthsq){
                    int neighKey;
                    if(neigh[k] < NodeArray_sz) continue;
                    else
                        neighKey=SubdivideArray[neigh[k]-NodeArray_sz].key;
                    if(NodeOwnerKey[j]>neighKey){
                        NodeOwnerKey[j]=neighKey;
                        NodeOwnerIdx[j]=neigh[k];
                    }
                }
            }
        }
#pragma unroll
        for(int j=0;j<8;++j) {
            if(NodeOwnerIdx[j] == NodeArray_sz + i) {
                int vertexIdx = 8 * (i - left) + j;
                SubdividePreVertexArray[vertexIdx].ownerNodeIdx = NodeOwnerIdx[j];
                SubdividePreVertexArray[vertexIdx].pos.coords[0] = vertexPos[j].coords[0] ;
                SubdividePreVertexArray[vertexIdx].pos.coords[1] = vertexPos[j].coords[1] ;
                SubdividePreVertexArray[vertexIdx].pos.coords[2] = vertexPos[j].coords[2] ;
                SubdividePreVertexArray[vertexIdx].vertexKind = j;
                SubdividePreVertexArray[vertexIdx].depth = depth;
            }
        }
    }
}

struct validVertex{
    __device__ bool operator()(const VertexNode &x){
        return x.ownerNodeIdx > 0;
    }
};

__global__ void maintainVertexNodePointerNonAtomic(VertexNode *VertexArray,int VertexArray_sz,
                                                   OctNode *NodeArray,
                                                   int *DepthBuffer,Point3D<float> *CenterBuffer){
    int stride=gridDim.x * gridDim.y * gridDim.z * blockDim.x * blockDim.y * blockDim.z;
    int blockId = (gridDim.x * blockIdx.y) + blockIdx.x;
    int offset= (blockId * (blockDim.x * blockDim.y)) + (threadIdx.y * blockDim.x) + threadIdx.x;
    for(int i=offset;i<VertexArray_sz;i+=stride){
        int owner=VertexArray[i].ownerNodeIdx;
        int depth = DepthBuffer[owner];
        float halfWidth = 1.0f/(1<<(depth+1));
        float Width = 1.0f/(1<<depth);
        float Widthsq = Width * Width;
        Point3D<float> neighCenter[27];
        Point3D<float> vertexPos=VertexArray[i].pos;

        int neigh[27];
        for(int k=0;k<27;++k){
            neigh[k]=NodeArray[owner].neighs[k];
            if(neigh[k] != -1){
                neighCenter[k]=CenterBuffer[neigh[k]];
            }
        }
        int cnt=0;
        for(int k=0;k<27;++k){
            if(neigh[k] != -1 && SquareDistance(vertexPos,neighCenter[k]) < Widthsq){
                VertexArray[i].nodes[cnt]=neigh[k];
                ++cnt;
                int idx=0;
                if(neighCenter[k].coords[0]-vertexPos.coords[0] < 0) idx|=1;
                if(neighCenter[k].coords[2]-vertexPos.coords[2] < 0) idx|=4;
                if(neighCenter[k].coords[1]-vertexPos.coords[1] < 0) {
                    if(idx & 1){
                        idx+=1;
                    }else{
                        idx+=3;
                    }
                }
                // debug: log any writes targeting node 0 to trace origin of bad indices
                if(neigh[k] == 0){
                    printf("DEBUG: write NodeArray[0].vertices[%d] = %d (owner=%d, vertex=%d, pos=%f %f %f)\n",
                           idx, i+1, owner, i+1,
                           vertexPos.coords[0], vertexPos.coords[1], vertexPos.coords[2]);
                }
                NodeArray[neigh[k]].vertices[idx] = i+1;
            }
        }
    }
}

// process only the maxDepth subdivide node
__global__ void maintainSubdivideVertexNodePointer(VertexNode *VertexArray,int VertexArray_sz,
                                                   int NodeArray_sz,
                                                   OctNode *SubdivideArray,
                                                   Point3D<float> *CenterBuffer,
                                                   Point3D<float> *SubdivideArrayCenterBuffer){
    int stride=gridDim.x * gridDim.y * gridDim.z * blockDim.x * blockDim.y * blockDim.z;
    int blockId = (gridDim.x * blockIdx.y) + blockIdx.x;
    int offset= (blockId * (blockDim.x * blockDim.y)) + (threadIdx.y * blockDim.x) + threadIdx.x;
    for(int i=offset;i<VertexArray_sz;i+=stride){
        int owner=VertexArray[i].ownerNodeIdx;
        int depth = maxDepth;
        float halfWidth = 1.0f/(1<<(depth+1));
        float Width = 1.0f/(1<<depth);
        float Widthsq = Width * Width;
        Point3D<float> neighCenter[27];
        Point3D<float> vertexPos=VertexArray[i].pos;

        int neigh[27];
        for (int k = 0; k < 27; ++k) {
            neigh[k]=SubdivideArray[owner-NodeArray_sz].neighs[k];
        }
        for(int k=0;k<27;++k){
            if(neigh[k] != -1){
                if(neigh[k] < NodeArray_sz) {
                    neighCenter[k] = CenterBuffer[neigh[k]];
                } else{
                    neighCenter[k] = SubdivideArrayCenterBuffer[neigh[k] - NodeArray_sz];
                }
            }
        }
        int cnt=0;
        for(int k=0;k<27;++k){
            if(neigh[k] != -1 && SquareDistance(vertexPos,neighCenter[k]) < Widthsq){
                VertexArray[i].nodes[cnt]=neigh[k];
                ++cnt;
                int idx=0;
                if(neighCenter[k].coords[0]-vertexPos.coords[0] < 0) idx|=1;
                if(neighCenter[k].coords[2]-vertexPos.coords[2] < 0) idx|=4;
                if(neighCenter[k].coords[1]-vertexPos.coords[1] < 0) {
                    if(idx & 1){
                        idx+=1;
                    }else{
                        idx+=3;
                    }
                }
                if(neigh[k] >= NodeArray_sz) {
                    if (SubdivideArray[neigh[k] - NodeArray_sz].vertices[idx] != 0) {
                        printf("idx:%d\n%d %d\n%f %f\n%f %f\n%f %f\nrelationship error\n",idx,SubdivideArray[neigh[k] - NodeArray_sz].vertices[idx],i+1,neighCenter[k].coords[0],
                               vertexPos.coords[0],neighCenter[k].coords[1],vertexPos.coords[1],
                               neighCenter[k].coords[2],vertexPos.coords[2]);
                    }
                    SubdivideArray[neigh[k] - NodeArray_sz].vertices[idx] = i + 1;
                }
            }
        }
    }
}

// process only the maxDepth subdivide node
__global__ void maintainSubdivideVertexNodePointer(VertexNode *VertexArray,int VertexArray_sz,
                                                   int NodeArray_sz,
                                                   EasyOctNode *SubdivideArray,
                                                   Point3D<float> *CenterBuffer,
                                                   Point3D<float> *SubdivideArrayCenterBuffer){
    int stride=gridDim.x * gridDim.y * gridDim.z * blockDim.x * blockDim.y * blockDim.z;
    int blockId = (gridDim.x * blockIdx.y) + blockIdx.x;
    int offset= (blockId * (blockDim.x * blockDim.y)) + (threadIdx.y * blockDim.x) + threadIdx.x;
    for(int i=offset;i<VertexArray_sz;i+=stride){
        int owner=VertexArray[i].ownerNodeIdx;
        int depth = maxDepth;
        float halfWidth = 1.0f/(1<<(depth+1));
        float Width = 1.0f/(1<<depth);
        float Widthsq = Width * Width;
        Point3D<float> neighCenter[27];
        Point3D<float> vertexPos=VertexArray[i].pos;

        int neigh[27];
        for (int k = 0; k < 27; ++k) {
            neigh[k]=SubdivideArray[owner-NodeArray_sz].neighs[k];
        }
        for(int k=0;k<27;++k){
            if(neigh[k] != -1){
                if(neigh[k] < NodeArray_sz) {
                    neighCenter[k] = CenterBuffer[neigh[k]];
                } else{
                    neighCenter[k] = SubdivideArrayCenterBuffer[neigh[k] - NodeArray_sz];
                }
            }
        }
        int cnt=0;
        for(int k=0;k<27;++k){
            if(neigh[k] != -1 && SquareDistance(vertexPos,neighCenter[k]) < Widthsq){
                VertexArray[i].nodes[cnt]=neigh[k];
                ++cnt;
                int idx=0;
                if(neighCenter[k].coords[0]-vertexPos.coords[0] < 0) idx|=1;
                if(neighCenter[k].coords[2]-vertexPos.coords[2] < 0) idx|=4;
                if(neighCenter[k].coords[1]-vertexPos.coords[1] < 0) {
                    if(idx & 1){
                        idx+=1;
                    }else{
                        idx+=3;
                    }
                }
                if(neigh[k] >= NodeArray_sz)
                    SubdivideArray[neigh[k] - NodeArray_sz].vertices[idx] = i + 1;
            }
        }
    }
}

__global__ void smoothNodeSolutionAtDepth(OctNode *NodeArray,int left,int right,
                                          float *src,float *dst,float blend){
    int stride=gridDim.x * gridDim.y * gridDim.z * blockDim.x * blockDim.y * blockDim.z;
    int blockId = (gridDim.x * blockIdx.y) + blockIdx.x;
    int offset= (blockId * (blockDim.x * blockDim.y)) + (threadIdx.y * blockDim.x) + threadIdx.x;
    offset += left;
    for(int i=offset;i<right;i+=stride){
        float self = src[i];
        if(!isfinite(self)){
            dst[i] = self;
            continue;
        }
        float sum = self;
        int cnt = 1;
        for(int j=0;j<27;++j){
            int neigh = NodeArray[i].neighs[j];
            if(neigh >= left && neigh < right){
                float other = src[neigh];
                if(isfinite(other)){
                    sum += other;
                    ++cnt;
                }
            }
        }
        float avg = sum / cnt;
        dst[i] = self * (1.0f - blend) + avg * blend;
    }
}

__global__ void smoothVertexImplicitFunctionValue(VertexNode *VertexArray,int VertexArray_sz,
                                                  OctNode *NodeArray,float *src,float *dst,float blend){
    int stride=gridDim.x * gridDim.y * gridDim.z * blockDim.x * blockDim.y * blockDim.z;
    int blockId = (gridDim.x * blockIdx.y) + blockIdx.x;
    int offset= (blockId * (blockDim.x * blockDim.y)) + (threadIdx.y * blockDim.x) + threadIdx.x;
    for(int i=offset;i<VertexArray_sz;i+=stride){
        float self = src[i];
        if(!isfinite(self)){
            dst[i] = self;
            continue;
        }
        int owner = VertexArray[i].ownerNodeIdx;
        if(owner < 0){
            dst[i] = self;
            continue;
        }
        float sum = self;
        int cnt = 1;
        for(int j=0;j<8;++j){
            int vidx = NodeArray[owner].vertices[j] - 1;
            if(vidx >= 0 && vidx < VertexArray_sz){
                float other = src[vidx];
                if(isfinite(other)){
                    sum += other;
                    ++cnt;
                }
            }
        }
        float avg = sum / cnt;
        dst[i] = self * (1.0f - blend) + avg * blend;
    }
}

__global__ void stabilizeVertexImplicitFunctionSign(VertexNode *VertexArray,int VertexArray_sz,
                                                    OctNode *NodeArray,int NodeArray_sz,
                                                    float *src,float *dst,
                                                    float threshold,float consensus,
                                                    int *debugCounter){
    int stride=gridDim.x * gridDim.y * gridDim.z * blockDim.x * blockDim.y * blockDim.z;
    int blockId = (gridDim.x * blockIdx.y) + blockIdx.x;
    int offset= (blockId * (blockDim.x * blockDim.y)) + (threadIdx.y * blockDim.x) + threadIdx.x;
    for(int i=offset;i<VertexArray_sz;i+=stride){
        float self = src[i];
        dst[i] = self;
        if(!isfinite(self) || fabsf(self) > threshold) continue;

        int pos = 0;
        int neg = 0;
        float sum = 0.0f;
        int cnt = 0;
        for(int n=0;n<8;++n){
            int nodeIdx = VertexArray[i].nodes[n];
            if(nodeIdx < 0 || nodeIdx >= NodeArray_sz) continue;
            for(int j=0;j<8;++j){
                int vidx = NodeArray[nodeIdx].vertices[j] - 1;
                if(vidx < 0 || vidx >= VertexArray_sz || vidx == i) continue;
                float other = src[vidx];
                if(!isfinite(other)) continue;
                sum += other;
                ++cnt;
                if(other < 0.0f) ++neg;
                else if(other > 0.0f) ++pos;
            }
        }
        if(cnt == 0) continue;

        int dominant = pos > neg ? pos : neg;
        if(float(dominant) / float(cnt) < consensus) continue;

        float avg = sum / cnt;
        if(!isfinite(avg) || fabsf(avg) < threshold * 0.25f) continue;
        float target = fmaxf(fabsf(self), threshold * 0.5f);
        dst[i] = avg < 0.0f ? -target : target;
        atomicAdd(debugCounter,1);
    }
}

__global__ void initEdgeArray(OctNode *NodeArray,int left,int right,
                              EdgeNode *preEdgeArray,
                              int *DepthBuffer,Point3D<float> *CenterBuffer){
    int stride=gridDim.x * gridDim.y * gridDim.z * blockDim.x * blockDim.y * blockDim.z;
    int blockId = (gridDim.x * blockIdx.y) + blockIdx.x;
    int offset= (blockId * (blockDim.x * blockDim.y)) + (threadIdx.y * blockDim.x) + threadIdx.x;
    offset+=left;
    int NodeOwnerKey[12];
    int NodeOwnerIdx[12];
    for(int i=offset;i<right;i+=stride){
        int depth = DepthBuffer[i];
        float halfWidth = 1.0f/(1<<(depth+1));
        float Width = 1.0f/(1<<depth);
        float Widthsq = Width * Width;
        Point3D<float> neighCenter[27];
        int neigh[27];
#pragma unroll
        for(int k=0;k<27;++k){
            neigh[k]=NodeArray[i].neighs[k];
            if(neigh[k] != -1){
                neighCenter[k]=CenterBuffer[neigh[k]];
            }
        }
        const Point3D<float> &nodeCenter = neighCenter[13];
        Point3D<float> edgeCenterPos[12];
        int orientation[12];
        int off[24];
#pragma unroll
        for(int j=0;j<12;++j) {
            orientation[j] = j>>2 ;
            off[2*j] = j&1;
            off[2*j+1] = (j&2)>>1;
            int multi[3];
            int dim=2*j;
            for(int k=0;k<3;++k){
                if(orientation[j]==k){
                    multi[k]=0;
                }else{
                    multi[k]=(2 * off[dim] - 1);
                    ++dim;
                }
            }
            edgeCenterPos[j].coords[0] = nodeCenter.coords[0] + multi[0] * halfWidth;
            edgeCenterPos[j].coords[1] = nodeCenter.coords[1] + multi[1] * halfWidth;
            edgeCenterPos[j].coords[2] = nodeCenter.coords[2] + multi[2] * halfWidth;
        }

#pragma unroll
        for(int j=0;j<12;++j)
            NodeOwnerKey[j]=0x7fffffff;
#pragma unroll
        for(int j=0;j<12;++j)
            NodeOwnerIdx[j]=-1;
        for(int j=0;j<12;++j){
            for(int k=0;k<27;++k){
                if(neigh[k] != -1 && SquareDistance(edgeCenterPos[j],neighCenter[k]) < Widthsq){
                    int neighKey=NodeArray[neigh[k]].key;
                    if(NodeOwnerKey[j]>neighKey){
                        NodeOwnerKey[j]=neighKey;
                        NodeOwnerIdx[j]=neigh[k];
                    }
                }
            }
        }
#pragma unroll
        for(int j=0;j<12;++j) {
            if(NodeOwnerIdx[j] == i) {
                int edgeIdx = 12 * (i - left) + j;
                preEdgeArray[edgeIdx].ownerNodeIdx = i;
                preEdgeArray[edgeIdx].edgeKind = j;
            }
        }
    }
}

// only use for node at maxDepth
__global__ void initSubdivideEdgeArray(OctNode *SubdivideArray,int left,int right,
                                       int NodeArray_sz,
                                       EdgeNode *SubdividePreEdgeArray,
                                       Point3D<float> *SubdivideArrayCenterBuffer){
    int stride=gridDim.x * gridDim.y * gridDim.z * blockDim.x * blockDim.y * blockDim.z;
    int blockId = (gridDim.x * blockIdx.y) + blockIdx.x;
    int offset= (blockId * (blockDim.x * blockDim.y)) + (threadIdx.y * blockDim.x) + threadIdx.x;
    offset+=left;
    int NodeOwnerKey[12];
    int NodeOwnerIdx[12];
    for(int i=offset;i<right;i+=stride){
        int depth = maxDepth;
        float halfWidth = 1.0f/(1<<(depth+1));
        float Width = 1.0f/(1<<depth);
        float Widthsq = Width * Width;
        Point3D<float> neighCenter[27];
        int neigh[27];
#pragma unroll
        for(int k=0;k<27;++k){
            neigh[k]=SubdivideArray[i].neighs[k];
            if(neigh[k] != -1 && neigh[k] >= NodeArray_sz){
                neighCenter[k]=SubdivideArrayCenterBuffer[neigh[k] - NodeArray_sz];
            }
        }
        const Point3D<float> &nodeCenter = neighCenter[13];
        Point3D<float> edgeCenterPos[12];
        int orientation[12];
        int off[24];
#pragma unroll
        for(int j=0;j<12;++j) {
            orientation[j] = j>>2 ;
            off[2*j] = j&1;
            off[2*j+1] = (j&2)>>1;
            int multi[3];
            int dim=2*j;
            for(int k=0;k<3;++k){
                if(orientation[j]==k){
                    multi[k]=0;
                }else{
                    multi[k]=(2 * off[dim] - 1);
                    ++dim;
                }
            }
            edgeCenterPos[j].coords[0] = nodeCenter.coords[0] + multi[0] * halfWidth;
            edgeCenterPos[j].coords[1] = nodeCenter.coords[1] + multi[1] * halfWidth;
            edgeCenterPos[j].coords[2] = nodeCenter.coords[2] + multi[2] * halfWidth;
        }

#pragma unroll
        for(int j=0;j<12;++j)
            NodeOwnerKey[j]=0x7fffffff;
#pragma unroll
        for(int j=0;j<12;++j)
            NodeOwnerIdx[j]=-1;
        for(int j=0;j<12;++j){
            for(int k=0;k<27;++k){
                if(neigh[k] != -1 && SquareDistance(edgeCenterPos[j],neighCenter[k]) < Widthsq){
                    int neighKey;
                    if(neigh[k] < NodeArray_sz) continue;
                    else
                        neighKey=SubdivideArray[neigh[k] - NodeArray_sz].key;
                    if(NodeOwnerKey[j]>neighKey){
                        NodeOwnerKey[j]=neighKey;
                        NodeOwnerIdx[j]=neigh[k];
                    }
                }
            }
        }
#pragma unroll
        for(int j=0;j<12;++j) {
            if(NodeOwnerIdx[j] == i + NodeArray_sz) {
                int edgeIdx = 12 * (i - left) + j;
                SubdividePreEdgeArray[edgeIdx].ownerNodeIdx = NodeOwnerIdx[j];
                SubdividePreEdgeArray[edgeIdx].edgeKind = j;
            }
        }
    }
}

// only use for node at maxDepth
__global__ void initSubdivideEdgeArray(EasyOctNode *SubdivideArray,int left,int right,
                                       int NodeArray_sz,
                                       EdgeNode *SubdividePreEdgeArray,
                                       Point3D<float> *SubdivideArrayCenterBuffer){
    int stride=gridDim.x * gridDim.y * gridDim.z * blockDim.x * blockDim.y * blockDim.z;
    int blockId = (gridDim.x * blockIdx.y) + blockIdx.x;
    int offset= (blockId * (blockDim.x * blockDim.y)) + (threadIdx.y * blockDim.x) + threadIdx.x;
    offset+=left;
    int NodeOwnerKey[12];
    int NodeOwnerIdx[12];
    for(int i=offset;i<right;i+=stride){
        int depth = maxDepth;
        float halfWidth = 1.0f/(1<<(depth+1));
        float Width = 1.0f/(1<<depth);
        float Widthsq = Width * Width;
        Point3D<float> neighCenter[27];
        int neigh[27];
#pragma unroll
        for(int k=0;k<27;++k){
            neigh[k]=SubdivideArray[i].neighs[k];
            if(neigh[k] != -1 && neigh[k] >= NodeArray_sz){
                neighCenter[k]=SubdivideArrayCenterBuffer[neigh[k] - NodeArray_sz];
            }
        }
        const Point3D<float> &nodeCenter = neighCenter[13];
        Point3D<float> edgeCenterPos[12];
        int orientation[12];
        int off[24];
#pragma unroll
        for(int j=0;j<12;++j) {
            orientation[j] = j>>2 ;
            off[2*j] = j&1;
            off[2*j+1] = (j&2)>>1;
            int multi[3];
            int dim=2*j;
            for(int k=0;k<3;++k){
                if(orientation[j]==k){
                    multi[k]=0;
                }else{
                    multi[k]=(2 * off[dim] - 1);
                    ++dim;
                }
            }
            edgeCenterPos[j].coords[0] = nodeCenter.coords[0] + multi[0] * halfWidth;
            edgeCenterPos[j].coords[1] = nodeCenter.coords[1] + multi[1] * halfWidth;
            edgeCenterPos[j].coords[2] = nodeCenter.coords[2] + multi[2] * halfWidth;
        }

#pragma unroll
        for(int j=0;j<12;++j)
            NodeOwnerKey[j]=0x7fffffff;
#pragma unroll
        for(int j=0;j<12;++j)
            NodeOwnerIdx[j]=-1;
        for(int j=0;j<12;++j){
            for(int k=0;k<27;++k){
                if(neigh[k] != -1 && SquareDistance(edgeCenterPos[j],neighCenter[k]) < Widthsq){
                    int neighKey;
                    if(neigh[k] < NodeArray_sz) continue;
                    else
                        neighKey=SubdivideArray[neigh[k] - NodeArray_sz].key;
                    if(NodeOwnerKey[j]>neighKey){
                        NodeOwnerKey[j]=neighKey;
                        NodeOwnerIdx[j]=neigh[k];
                    }
                }
            }
        }
#pragma unroll
        for(int j=0;j<12;++j) {
            if(NodeOwnerIdx[j] == i + NodeArray_sz) {
                int edgeIdx = 12 * (i - left) + j;
                SubdividePreEdgeArray[edgeIdx].ownerNodeIdx = NodeOwnerIdx[j];
                SubdividePreEdgeArray[edgeIdx].edgeKind = j;
            }
        }
    }
}

__global__ void maintainEdgeNodePointer(EdgeNode *EdgeArray,int EdgeArray_sz,
                                        OctNode *NodeArray,
                                        int *DepthBuffer,Point3D<float> *CenterBuffer){
    int stride=gridDim.x * gridDim.y * gridDim.z * blockDim.x * blockDim.y * blockDim.z;
    int blockId = (gridDim.x * blockIdx.y) + blockIdx.x;
    int offset= (blockId * (blockDim.x * blockDim.y)) + (threadIdx.y * blockDim.x) + threadIdx.x;
    for(int i=offset;i<EdgeArray_sz;i+=stride){
        EdgeNode nowEdge = EdgeArray[i];
        int owner = nowEdge.ownerNodeIdx;

        int depth = DepthBuffer[owner];
        float halfWidth = 1.0f/(1<<(depth+1));
        float Width = 1.0f/(1<<depth);
        float Widthsq = Width * Width;

        Point3D<float> neighCenter[27];
        int neigh[27];
        for(int k=0;k<27;++k){
            neigh[k]=NodeArray[owner].neighs[k];
            if(neigh[k] != -1){
                neighCenter[k]=CenterBuffer[neigh[k]];
            }
        }

        const Point3D<float> &nodeCenter = neighCenter[13];
        Point3D<float> edgeCenterPos;
        int multi[3];
        int dim=0;
        int orientation = nowEdge.edgeKind>>2;
        int off[2];
        off[0] = nowEdge.edgeKind & 1;
        off[1] = (nowEdge.edgeKind & 2)>>1;
        for(int k=0;k<3;++k){
            if(orientation==k){
                multi[k]=0;
            }else{
                multi[k]=(2 * off[dim] - 1);
                ++dim;
            }
        }
        edgeCenterPos.coords[0] = nodeCenter.coords[0] + multi[0] * halfWidth;
        edgeCenterPos.coords[1] = nodeCenter.coords[1] + multi[1] * halfWidth;
        edgeCenterPos.coords[2] = nodeCenter.coords[2] + multi[2] * halfWidth;

        int cnt=0;
        for(int k=0;k<27;++k){
            if(neigh[k] != -1 && SquareDistance(edgeCenterPos,neighCenter[k]) < Widthsq){
                EdgeArray[i].nodes[cnt] = neigh[k];
                ++cnt;
                int idx=orientation<<2;
                int dim=0;
                for(int j=0;j<3;++j){
                    if(orientation!=j){
                        if(neighCenter[k].coords[j]-edgeCenterPos.coords[j] < 0) idx |= (1<<dim);
                        ++dim;
                    }
                }
                NodeArray[neigh[k]].edges[idx] = i+1;
            }
        }
    }
}

// only use for edge at maxDepth
__global__ void maintainSubdivideEdgeNodePointer(EdgeNode *EdgeArray,int EdgeArray_sz,
                                                 int NodeArray_sz,
                                                 OctNode *SubdivideArray,
                                                 Point3D<float> *CenterBuffer,
                                                 Point3D<float> *SubdivideArrayCenterBuffer){
    int stride=gridDim.x * gridDim.y * gridDim.z * blockDim.x * blockDim.y * blockDim.z;
    int blockId = (gridDim.x * blockIdx.y) + blockIdx.x;
    int offset= (blockId * (blockDim.x * blockDim.y)) + (threadIdx.y * blockDim.x) + threadIdx.x;
    for(int i=offset;i<EdgeArray_sz;i+=stride){
        EdgeNode nowEdge = EdgeArray[i];
        int owner = nowEdge.ownerNodeIdx;

        int depth = maxDepth;
        float halfWidth = 1.0f/(1<<(depth+1));
        float Width = 1.0f/(1<<depth);
        float Widthsq = Width * Width;

        Point3D<float> neighCenter[27];
        int neigh[27];
        for(int k=0;k<27;++k){
            neigh[k]=SubdivideArray[owner - NodeArray_sz].neighs[k];
            if(neigh[k] != -1){
                if(neigh[k] < NodeArray_sz)
                    neighCenter[k]=CenterBuffer[neigh[k]];
                else
                    neighCenter[k]=SubdivideArrayCenterBuffer[neigh[k] - NodeArray_sz];
            }
        }

        const Point3D<float> &nodeCenter = neighCenter[13];
        Point3D<float> edgeCenterPos;
        int multi[3];
        int dim=0;
        int orientation = nowEdge.edgeKind>>2;
        int off[2];
        off[0] = nowEdge.edgeKind & 1;
        off[1] = (nowEdge.edgeKind & 2)>>1;
        for(int k=0;k<3;++k){
            if(orientation==k){
                multi[k]=0;
            }else{
                multi[k]=(2 * off[dim] - 1);
                ++dim;
            }
        }
        edgeCenterPos.coords[0] = nodeCenter.coords[0] + multi[0] * halfWidth;
        edgeCenterPos.coords[1] = nodeCenter.coords[1] + multi[1] * halfWidth;
        edgeCenterPos.coords[2] = nodeCenter.coords[2] + multi[2] * halfWidth;

        int cnt=0;
        for(int k=0;k<27;++k){
            if(neigh[k] != -1 && SquareDistance(edgeCenterPos,neighCenter[k]) < Widthsq){
                EdgeArray[i].nodes[cnt] = neigh[k];
                ++cnt;
                int idx=orientation<<2;
                int dim=0;
                for(int j=0;j<3;++j){
                    if(orientation!=j){
                        if(neighCenter[k].coords[j]-edgeCenterPos.coords[j] < 0) idx |= (1<<dim);
                        ++dim;
                    }
                }
                if(neigh[k] >= NodeArray_sz)
                    SubdivideArray[neigh[k] - NodeArray_sz].edges[idx] = i+1;
            }
        }
    }
}

// only use for edge at maxDepth
__global__ void maintainSubdivideEdgeNodePointer(EdgeNode *EdgeArray,int EdgeArray_sz,
                                                 int NodeArray_sz,
                                                 EasyOctNode *SubdivideArray,
                                                 Point3D<float> *CenterBuffer,
                                                 Point3D<float> *SubdivideArrayCenterBuffer){
    int stride=gridDim.x * gridDim.y * gridDim.z * blockDim.x * blockDim.y * blockDim.z;
    int blockId = (gridDim.x * blockIdx.y) + blockIdx.x;
    int offset= (blockId * (blockDim.x * blockDim.y)) + (threadIdx.y * blockDim.x) + threadIdx.x;
    for(int i=offset;i<EdgeArray_sz;i+=stride){
        EdgeNode nowEdge = EdgeArray[i];
        int owner = nowEdge.ownerNodeIdx;

        int depth = maxDepth;
        float halfWidth = 1.0f/(1<<(depth+1));
        float Width = 1.0f/(1<<depth);
        float Widthsq = Width * Width;

        Point3D<float> neighCenter[27];
        int neigh[27];
        for(int k=0;k<27;++k){
            neigh[k]=SubdivideArray[owner - NodeArray_sz].neighs[k];
            if(neigh[k] != -1){
                if(neigh[k] < NodeArray_sz)
                    neighCenter[k]=CenterBuffer[neigh[k]];
                else
                    neighCenter[k]=SubdivideArrayCenterBuffer[neigh[k] - NodeArray_sz];
            }
        }

        const Point3D<float> &nodeCenter = neighCenter[13];
        Point3D<float> edgeCenterPos;
        int multi[3];
        int dim=0;
        int orientation = nowEdge.edgeKind>>2;
        int off[2];
        off[0] = nowEdge.edgeKind & 1;
        off[1] = (nowEdge.edgeKind & 2)>>1;
        for(int k=0;k<3;++k){
            if(orientation==k){
                multi[k]=0;
            }else{
                multi[k]=(2 * off[dim] - 1);
                ++dim;
            }
        }
        edgeCenterPos.coords[0] = nodeCenter.coords[0] + multi[0] * halfWidth;
        edgeCenterPos.coords[1] = nodeCenter.coords[1] + multi[1] * halfWidth;
        edgeCenterPos.coords[2] = nodeCenter.coords[2] + multi[2] * halfWidth;

        int cnt=0;
        for(int k=0;k<27;++k){
            if(neigh[k] != -1 && SquareDistance(edgeCenterPos,neighCenter[k]) < Widthsq){
                EdgeArray[i].nodes[cnt] = neigh[k];
                ++cnt;
                int idx=orientation<<2;
                int dim=0;
                for(int j=0;j<3;++j){
                    if(orientation!=j){
                        if(neighCenter[k].coords[j]-edgeCenterPos.coords[j] < 0) idx |= (1<<dim);
                        ++dim;
                    }
                }
                if(neigh[k] >= NodeArray_sz)
                    SubdivideArray[neigh[k] - NodeArray_sz].edges[idx] = i+1;
            }
        }
    }
}


struct validEdge{
    __device__ bool operator()(const EdgeNode &x){
        return x.ownerNodeIdx > 0;
    }
};

__device__ void pushStack(int *stack,int &top,const int &val){
    if( top == stackCapacity){
        printf("Stack full, error\n");
//        for(int i=stackCapacity-10;i<stackCapacity;++i){
//            printf("%d\n",stack[i]);
//        }
    }else{
        stack[top]=val;
        ++top;
    }
}

__device__ int popStack(int *stack,int &top){
    if(top==0){
        printf("Stack empty,error.\n");
    }
    --top;
    return stack[top];
}

__device__ int findStack(int *stack,int &top,const int &val){
    for(int i=0;i<top;++i){
        if(stack[i]==val)
            return 1;
    }
    return 0;
}

__global__ void computeVertexImplicitFunctionValue(VertexNode *VertexArray,int VertexArray_sz,
                                                   OctNode *NodeArray,float *d_x,
                                                   EncodedIndex *EncodedNodeIdxInFunction,ConfirmedPPolynomial<convTimes+1,convTimes+2> *baseFunctions_d,
                                                   float *vvalue,float isoValue,int NodeArray_sz,
                                                   int *debugCounters)
{
    int stride=gridDim.x * gridDim.y * gridDim.z * blockDim.x * blockDim.y * blockDim.z;
    int blockId = (gridDim.x * blockIdx.y) + blockIdx.x;
    int offset= (blockId * (blockDim.x * blockDim.y)) + (threadIdx.y * blockDim.x) + threadIdx.x;
    int maxD=maxDepth;
    EncodedIndex decode_offset1=(1ll<<(maxD+1));
    EncodedIndex decode_offset2=(1ll<<(2*(maxD+1)));
    for(int i=offset;i<VertexArray_sz;i+=stride){
        VertexNode nowVertex = VertexArray[i];
        int depth = nowVertex.depth;
        float val=0.0f;
        int exceedChildrenId = childrenVertexKind[nowVertex.vertexKind];
        int nowNode = nowVertex.ownerNodeIdx;
        if(nowNode>0){
            while(nowNode != -1){
                if(nowNode < 0 || nowNode >= NodeArray_sz){
                    atomicAdd(debugCounters + 0,1);
                    break;
                }
                for(int k=0;k<27;++k){
                    int neigh = NodeArray[nowNode].neighs[k];
                    if(neigh >= 0 && neigh < NodeArray_sz){
                        int idxO[3];
                        EncodedIndex encode_idx=EncodedNodeIdxInFunction[neigh];
                        idxO[0]=encode_idx%decode_offset1;
                        idxO[1]=(encode_idx/decode_offset1)%decode_offset1;
                        idxO[2]=encode_idx/decode_offset2;
                        if(!IsDecodedFunctionIndexValid(idxO,resolution)){
                            atomicAdd(debugCounters + 1,1);
                            continue;
                        }

                        ConfirmedPPolynomial<convTimes+1,convTimes+2> funcX=baseFunctions_d[idxO[0]];
                        ConfirmedPPolynomial<convTimes+1,convTimes+2> funcY=baseFunctions_d[idxO[1]];
                        ConfirmedPPolynomial<convTimes+1,convTimes+2> funcZ=baseFunctions_d[idxO[2]];

                        val += d_x[neigh] * value(funcX,nowVertex.pos.coords[0])
                               * value(funcY,nowVertex.pos.coords[1])
                               * value(funcZ,nowVertex.pos.coords[2]);

                    }
                }
                int parent = NodeArray[nowNode].parent;
                if(parent < -1 || parent >= NodeArray_sz){
                    atomicAdd(debugCounters + 2,1);
                    break;
                }
                nowNode = parent;
            }
            nowNode = nowVertex.ownerNodeIdx;
            while(depth < maxDepth){
                if(nowNode < 0 || nowNode >= NodeArray_sz){
                    atomicAdd(debugCounters + 0,1);
                    break;
                }
                ++depth;
                nowNode = NodeArray[nowNode].children[exceedChildrenId];
                if(nowNode == -1) break;
                if(nowNode < 0 || nowNode >= NodeArray_sz){
                    atomicAdd(debugCounters + 3,1);
                    break;
                }
                for(int k=0;k<27;++k){
                    int neigh = NodeArray[nowNode].neighs[k];
                    if(neigh >= 0 && neigh < NodeArray_sz){
                        int idxO[3];
                        EncodedIndex encode_idx=EncodedNodeIdxInFunction[neigh];
                        idxO[0]=encode_idx%decode_offset1;
                        idxO[1]=(encode_idx/decode_offset1)%decode_offset1;
                        idxO[2]=encode_idx/decode_offset2;
                        if(!IsDecodedFunctionIndexValid(idxO,resolution)){
                            atomicAdd(debugCounters + 1,1);
                            continue;
                        }

                        ConfirmedPPolynomial<convTimes+1,convTimes+2> funcX=baseFunctions_d[idxO[0]];
                        ConfirmedPPolynomial<convTimes+1,convTimes+2> funcY=baseFunctions_d[idxO[1]];
                        ConfirmedPPolynomial<convTimes+1,convTimes+2> funcZ=baseFunctions_d[idxO[2]];

                        val += d_x[neigh] * value(funcX,nowVertex.pos.coords[0])
                               * value(funcY,nowVertex.pos.coords[1])
                               * value(funcZ,nowVertex.pos.coords[2]);
                    }
                }
            }
        }
        vvalue[i]=val-isoValue;
    }
}

__global__ void computeSubdivideVertexImplicitFunctionValue(VertexNode *SubdivideVertexArray,int SubdivideVertexArray_sz,
                                                            EasyOctNode *SubdivideArray, int rootId,
                                                            OctNode *NodeArray,int NodeArray_sz,
                                                            float *d_x, EncodedIndex *EncodedNodeIdxInFunction,
                                                            ConfirmedPPolynomial<convTimes+1,convTimes+2> *baseFunctions_d,
                                                            float *SubdivideVvalue,float isoValue)
{
    int stride=gridDim.x * gridDim.y * gridDim.z * blockDim.x * blockDim.y * blockDim.z;
    int blockId = (gridDim.x * blockIdx.y) + blockIdx.x;
    int offset= (blockId * (blockDim.x * blockDim.y)) + (threadIdx.y * blockDim.x) + threadIdx.x;
    int maxD=maxDepth;
    EncodedIndex decode_offset1=(1ll<<(maxD+1));
    EncodedIndex decode_offset2=(1ll<<(2*(maxD+1)));
    for(int i=offset;i<SubdivideVertexArray_sz;i+=stride){
        VertexNode nowVertex = SubdivideVertexArray[i];
        int depth = maxDepth;
        float val=0.0f;
        int nowNode = nowVertex.ownerNodeIdx;
        if(nowNode>0){
            while(nowNode != -1){
                for(int k=0;k<27;++k){
                    int neigh;
                    if(nowNode < NodeArray_sz)
                        neigh = NodeArray[nowNode].neighs[k];
                    else
                        neigh = SubdivideArray[nowNode - NodeArray_sz].neighs[k];
                    if(neigh != -1){
                        if(neigh == NodeArray_sz)
                            neigh = rootId;
                        int idxO[3];
                        EncodedIndex encode_idx;
                        if(neigh < NodeArray_sz)
                            encode_idx=EncodedNodeIdxInFunction[neigh];
                        else continue;  // d_x = 0 in Subdivide space
                        idxO[0]=encode_idx%decode_offset1;
                        idxO[1]=(encode_idx/decode_offset1)%decode_offset1;
                        idxO[2]=encode_idx/decode_offset2;

                        ConfirmedPPolynomial<convTimes+1,convTimes+2> funcX=baseFunctions_d[idxO[0]];
                        ConfirmedPPolynomial<convTimes+1,convTimes+2> funcY=baseFunctions_d[idxO[1]];
                        ConfirmedPPolynomial<convTimes+1,convTimes+2> funcZ=baseFunctions_d[idxO[2]];

                        val += d_x[neigh] * value(funcX,nowVertex.pos.coords[0])
                               * value(funcY,nowVertex.pos.coords[1])
                               * value(funcZ,nowVertex.pos.coords[2]);

                    }
                }
                if(nowNode < NodeArray_sz)
                    nowNode = NodeArray[nowNode].parent;
                else
                    nowNode = SubdivideArray[nowNode - NodeArray_sz].parent;
            }
        }
        SubdivideVvalue[i]=val-isoValue;
    }
}

__global__ void computeSubdivideVertexImplicitFunctionValue(VertexNode *SubdivideVertexArray,int SubdivideVertexArray_sz,
                                                            EasyOctNode *SubdivideArray, int *ReplacedNodeId,int *IsRoot,
                                                            OctNode *NodeArray,int NodeArray_sz,
                                                            float *d_x, EncodedIndex *EncodedNodeIdxInFunction,
                                                            ConfirmedPPolynomial<convTimes+1,convTimes+2> *baseFunctions_d,
                                                            float *SubdivideVvalue,float isoValue)
{
    int stride=gridDim.x * gridDim.y * gridDim.z * blockDim.x * blockDim.y * blockDim.z;
    int blockId = (gridDim.x * blockIdx.y) + blockIdx.x;
    int offset= (blockId * (blockDim.x * blockDim.y)) + (threadIdx.y * blockDim.x) + threadIdx.x;
    int maxD=maxDepth;
    EncodedIndex decode_offset1=(1ll<<(maxD+1));
    EncodedIndex decode_offset2=(1ll<<(2*(maxD+1)));
    for(int i=offset;i<SubdivideVertexArray_sz;i+=stride){
        VertexNode nowVertex = SubdivideVertexArray[i];
        int depth = maxDepth;
        float val=0.0f;
        int nowNode = nowVertex.ownerNodeIdx;
        if(nowNode>0){
            while(nowNode != -1){
                for(int k=0;k<27;++k){
                    int neigh;
                    if(nowNode < NodeArray_sz)
                        neigh = NodeArray[nowNode].neighs[k];
                    else
                        neigh = SubdivideArray[nowNode - NodeArray_sz].neighs[k];
                    if(neigh != -1){
                        if(neigh >= NodeArray_sz && IsRoot[neigh - NodeArray_sz])
                            neigh = ReplacedNodeId[neigh - NodeArray_sz];
                        int idxO[3];
                        EncodedIndex encode_idx;
                        if(neigh < NodeArray_sz)
                            encode_idx=EncodedNodeIdxInFunction[neigh];
                        else continue;  // d_x = 0 in Subdivide space
                        idxO[0]=encode_idx%decode_offset1;
                        idxO[1]=(encode_idx/decode_offset1)%decode_offset1;
                        idxO[2]=encode_idx/decode_offset2;

                        ConfirmedPPolynomial<convTimes+1,convTimes+2> funcX=baseFunctions_d[idxO[0]];
                        ConfirmedPPolynomial<convTimes+1,convTimes+2> funcY=baseFunctions_d[idxO[1]];
                        ConfirmedPPolynomial<convTimes+1,convTimes+2> funcZ=baseFunctions_d[idxO[2]];

                        val += d_x[neigh] * value(funcX,nowVertex.pos.coords[0])
                               * value(funcY,nowVertex.pos.coords[1])
                               * value(funcZ,nowVertex.pos.coords[2]);

                    }
                }
                if(nowNode < NodeArray_sz)
                    nowNode = NodeArray[nowNode].parent;
                else
                    nowNode = SubdivideArray[nowNode - NodeArray_sz].parent;
            }
        }
        SubdivideVvalue[i]=val-isoValue;
    }
}

__device__ int VertexIndex(const int &x,const int &y,const int &z){
    int ret = x | (z<<2);
    if(y==1){
        if(ret & 1){
            ++ret;
        }else{
            ret+=3;
        }
    }
    return ret;
//    return (z<<2)|(y<<1)|x;
}

__device__ __host__ inline bool marchingCubeCrossesIso(const float v1, const float v2)
{
    const bool neg1 = v1 < -MC_FIELD_EPS;
    const bool pos1 = v1 > MC_FIELD_EPS;
    const bool neg2 = v2 < -MC_FIELD_EPS;
    const bool pos2 = v2 > MC_FIELD_EPS;
    return (neg1 && pos2) || (pos1 && neg2);
}

__device__ __host__ inline bool marchingCubeVertexInside(const float value)
{
    return value < -MC_FIELD_EPS;
}

__global__ void generateVexNums(EdgeNode *EdgeArray,int EdgeArray_sz,
                                OctNode *NodeArray,float *vvalue,
                                int VertexArray_sz,int *vexNums)
{
    int stride=gridDim.x * gridDim.y * gridDim.z * blockDim.x * blockDim.y * blockDim.z;
    int blockId = (gridDim.x * blockIdx.y) + blockIdx.x;
    int offset= (blockId * (blockDim.x * blockDim.y)) + (threadIdx.y * blockDim.x) + threadIdx.x;
    for(int i=offset;i<EdgeArray_sz;i+=stride){
        EdgeNode nowEdge=EdgeArray[i];
        int owner=nowEdge.ownerNodeIdx;
        int kind=nowEdge.edgeKind;
        int orientation=kind>>2;
        int idx[2];
        idx[0]=edgeVertex[kind][0];
        idx[1]=edgeVertex[kind][1];

        int v1=NodeArray[owner].vertices[idx[0]]-1;
        int v2=NodeArray[owner].vertices[idx[1]]-1;
        if(v1 < 0 || v1 >= VertexArray_sz || v2 < 0 || v2 >= VertexArray_sz) continue;
        if(marchingCubeCrossesIso(vvalue[v1], vvalue[v2])){
            vexNums[i]=1;
        }
    }
}

__global__ void generateSubdivideVexNums(EdgeNode *SubdivideEdgeArray,int SubdivideEdgeArray_sz,
                                         int NodeArray_sz,
                                         OctNode *SubdivideArray,float *SubdivideVvalue,
                                         int *SubdivideVexNums)
{
    int stride=gridDim.x * gridDim.y * gridDim.z * blockDim.x * blockDim.y * blockDim.z;
    int blockId = (gridDim.x * blockIdx.y) + blockIdx.x;
    int offset= (blockId * (blockDim.x * blockDim.y)) + (threadIdx.y * blockDim.x) + threadIdx.x;
    for(int i=offset;i<SubdivideEdgeArray_sz;i+=stride){
        EdgeNode nowEdge=SubdivideEdgeArray[i];
        int owner=nowEdge.ownerNodeIdx - NodeArray_sz;
        int kind=nowEdge.edgeKind;
        int orientation=kind>>2;
        int idx[2];
        idx[0]=edgeVertex[kind][0];
        idx[1]=edgeVertex[kind][1];

        int v1=SubdivideArray[owner].vertices[idx[0]]-1;
        int v2=SubdivideArray[owner].vertices[idx[1]]-1;
//        printf("%d %f %d %f\n",v1,SubdivideVvalue[v1],v2,SubdivideVvalue[v2]);
        if(marchingCubeCrossesIso(SubdivideVvalue[v1], SubdivideVvalue[v2])){
            SubdivideVexNums[i]=1;
        }
    }
}

__global__ void generateSubdivideVexNums(EdgeNode *SubdivideEdgeArray,int SubdivideEdgeArray_sz,
                                         int NodeArray_sz,
                                         EasyOctNode *SubdivideArray,float *SubdivideVvalue,
                                         int *SubdivideVexNums)
{
    int stride=gridDim.x * gridDim.y * gridDim.z * blockDim.x * blockDim.y * blockDim.z;
    int blockId = (gridDim.x * blockIdx.y) + blockIdx.x;
    int offset= (blockId * (blockDim.x * blockDim.y)) + (threadIdx.y * blockDim.x) + threadIdx.x;
    for(int i=offset;i<SubdivideEdgeArray_sz;i+=stride){
        EdgeNode nowEdge=SubdivideEdgeArray[i];
        int owner=nowEdge.ownerNodeIdx - NodeArray_sz;
        int kind=nowEdge.edgeKind;
        int orientation=kind>>2;
        int idx[2];
        idx[0]=edgeVertex[kind][0];
        idx[1]=edgeVertex[kind][1];

        int v1=SubdivideArray[owner].vertices[idx[0]]-1;
        int v2=SubdivideArray[owner].vertices[idx[1]]-1;
//        printf("%d %f %d %f\n",v1,SubdivideVvalue[v1],v2,SubdivideVvalue[v2]);
        if(marchingCubeCrossesIso(SubdivideVvalue[v1], SubdivideVvalue[v2])){
            SubdivideVexNums[i]=1;
        }
    }
}

struct validVexNums{
    __device__ bool operator()(const int &x){
        return x != 0;
    }
};


__global__ void generateTriNums(OctNode *NodeArray,
                                int left,int right,
                                float *vvalue,
                                int VertexArray_sz,int *triNums,int *cubeCatagory)
{
    int stride=gridDim.x * gridDim.y * gridDim.z * blockDim.x * blockDim.y * blockDim.z;
    int blockId = (gridDim.x * blockIdx.y) + blockIdx.x;
    int offset= (blockId * (blockDim.x * blockDim.y)) + (threadIdx.y * blockDim.x) + threadIdx.x;
    offset+=left;
    for(int i=offset;i<right;i+=stride){
        OctNode nowNode=NodeArray[i];
        int nowCubeCatagory=0;
        for(int j=0;j<8;++j){
            int vidx = nowNode.vertices[j]-1;
            if(vidx >= 0 && vidx < VertexArray_sz && marchingCubeVertexInside(vvalue[vidx])){
                nowCubeCatagory |= 1<<j;
            }
        }
        triNums[i-left]=trianglesCount[nowCubeCatagory];
        cubeCatagory[i-left]=nowCubeCatagory;
    }
}

__global__ void generateTriNums(EasyOctNode *NodeArray,
                                int left,int right,
                                float *vvalue,
                                int VertexArray_sz,int *triNums,int *cubeCatagory)
{
    int stride=gridDim.x * gridDim.y * gridDim.z * blockDim.x * blockDim.y * blockDim.z;
    int blockId = (gridDim.x * blockIdx.y) + blockIdx.x;
    int offset= (blockId * (blockDim.x * blockDim.y)) + (threadIdx.y * blockDim.x) + threadIdx.x;
    offset+=left;
    for(int i=offset;i<right;i+=stride){
        EasyOctNode nowNode=NodeArray[i];
        int nowCubeCatagory=0;
        for(int j=0;j<8;++j){
            int vidx = nowNode.vertices[j]-1;
            if(vidx >= 0 && vidx < VertexArray_sz && marchingCubeVertexInside(vvalue[vidx])){
                nowCubeCatagory |= 1<<j;
            }
        }
        triNums[i-left]=trianglesCount[nowCubeCatagory];
        cubeCatagory[i-left]=nowCubeCatagory;
    }
}

__device__ void interpolatePoint(const Point3D<float> &p1,const Point3D<float> &p2,
                                 const int &dim,const float &v1,const float &v2,
                                 Point3D<float> & out)
{
    for(int i=0;i<3;++i){
        if(i!=dim){
            out.coords[i]=p1.coords[i];
        }
    }
    float denom = v1-v2;
    float pivot = 0.5f;
    if(fabsf(denom) >= MC_FIELD_EPS){
        pivot = v1/denom;
    }
    pivot = fminf(1.0f, fmaxf(0.0f, pivot));
    float another_pivot=1-pivot;
    out.coords[dim]= p2.coords[dim] * pivot + p1.coords[dim] * another_pivot;
//    out.coords[dim]=p1.coords[dim]+(p2.coords[dim]-p1.coords[dim])*pivot;
}

__global__ void generateIntersectionPoint(EdgeNode *validEdgeArray,int validEdgeArray_sz,
                                          VertexNode *VertexArray,OctNode *NodeArray,
                                          int VertexArray_sz,int *validVexAddress,float *vvalue,
                                          Point3D<float> *VertexBuffer)
{
    int stride=gridDim.x * gridDim.y * gridDim.z * blockDim.x * blockDim.y * blockDim.z;
    int blockId = (gridDim.x * blockIdx.y) + blockIdx.x;
    int offset= (blockId * (blockDim.x * blockDim.y)) + (threadIdx.y * blockDim.x) + threadIdx.x;
    for(int i=offset;i<validEdgeArray_sz;i+=stride){
        int owner=validEdgeArray[i].ownerNodeIdx;
        int kind=validEdgeArray[i].edgeKind;
        int orientation=kind>>2;

        int idx[2];

        idx[0]=edgeVertex[kind][0];
        idx[1]=edgeVertex[kind][1];

        int v1=NodeArray[owner].vertices[idx[0]]-1;
        int v2=NodeArray[owner].vertices[idx[1]]-1;
        if(v1 < 0 || v1 >= VertexArray_sz || v2 < 0 || v2 >= VertexArray_sz) continue;
        Point3D<float> p1=VertexArray[v1].pos,p2=VertexArray[v2].pos;
        float f1=vvalue[v1],f2=vvalue[v2];
        Point3D<float> isoPoint;
        interpolatePoint(p1,p2,
                         orientation,f1,f2,
                         isoPoint);
        VertexBuffer[validVexAddress[i]] = isoPoint;
    }
}

__global__ void generateSubdivideIntersectionPoint(EdgeNode *SubdivideValidEdgeArray,int SubdivideValidEdgeArray_sz,
                                                   VertexNode *SubdivideVertexArray,OctNode *SubdivideArray,
                                                   int NodeArray_sz,
                                                   int *SubdivideValidVexAddress,float *SubdivideVvalue,
                                                   Point3D<float> *SubdivideVertexBuffer)
{
    int stride=gridDim.x * gridDim.y * gridDim.z * blockDim.x * blockDim.y * blockDim.z;
    int blockId = (gridDim.x * blockIdx.y) + blockIdx.x;
    int offset= (blockId * (blockDim.x * blockDim.y)) + (threadIdx.y * blockDim.x) + threadIdx.x;
    for(int i=offset;i<SubdivideValidEdgeArray_sz;i+=stride){
        int owner=SubdivideValidEdgeArray[i].ownerNodeIdx - NodeArray_sz;
        int kind=SubdivideValidEdgeArray[i].edgeKind;
        int orientation=kind>>2;

        int idx[2];

        idx[0]=edgeVertex[kind][0];
        idx[1]=edgeVertex[kind][1];

        int v1=SubdivideArray[owner].vertices[idx[0]]-1;
        int v2=SubdivideArray[owner].vertices[idx[1]]-1;
//        printf("v1:%d v2:%d ok\n",v1,v2);
        Point3D<float> p1=SubdivideVertexArray[v1].pos,p2=SubdivideVertexArray[v2].pos;
//        printf("p1 p2 ok\n");
        float f1=SubdivideVvalue[v1],f2=SubdivideVvalue[v2];
//        printf("f1 f2 ok\n");
        Point3D<float> isoPoint;
        interpolatePoint(p1,p2,
                         orientation,f1,f2,
                         isoPoint);
//        printf("interpolate ok\n");
        SubdivideVertexBuffer[SubdivideValidVexAddress[i]] = isoPoint;
//        printf("assign ok\n");
//        printf("%d\n",SubdivideValidVexAddress[i]);
    }
}


__global__ void generateSubdivideIntersectionPoint(EdgeNode *SubdivideValidEdgeArray,int SubdivideValidEdgeArray_sz,
                                                   VertexNode *SubdivideVertexArray,EasyOctNode *SubdivideArray,
                                                   int NodeArray_sz,
                                                   int *SubdivideValidVexAddress,float *SubdivideVvalue,
                                                   Point3D<float> *SubdivideVertexBuffer)
{
    int stride=gridDim.x * gridDim.y * gridDim.z * blockDim.x * blockDim.y * blockDim.z;
    int blockId = (gridDim.x * blockIdx.y) + blockIdx.x;
    int offset= (blockId * (blockDim.x * blockDim.y)) + (threadIdx.y * blockDim.x) + threadIdx.x;
    for(int i=offset;i<SubdivideValidEdgeArray_sz;i+=stride){
        int owner=SubdivideValidEdgeArray[i].ownerNodeIdx - NodeArray_sz;
        int kind=SubdivideValidEdgeArray[i].edgeKind;
        int orientation=kind>>2;

        int idx[2];

        idx[0]=edgeVertex[kind][0];
        idx[1]=edgeVertex[kind][1];

        int v1=SubdivideArray[owner].vertices[idx[0]]-1;
        int v2=SubdivideArray[owner].vertices[idx[1]]-1;
        Point3D<float> p1=SubdivideVertexArray[v1].pos,p2=SubdivideVertexArray[v2].pos;
        float f1=SubdivideVvalue[v1],f2=SubdivideVvalue[v2];
        Point3D<float> isoPoint;
        interpolatePoint(p1,p2,
                         orientation,f1,f2,
                         isoPoint);
        SubdivideVertexBuffer[SubdivideValidVexAddress[i]] = isoPoint;
//        printf("%d\n",SubdivideValidVexAddress[i]);
    }
}

__global__ void generateTrianglePos(OctNode *NodeArray,int left,int right,
                                    int *triNums,int *cubeCatagory,
                                    int EdgeArray_sz,int *vexAddress,
                                    int *triAddress, int *TriangleBuffer,
                                    FaceNode *FaceArray,int FaceArray_sz,int *hasSurfaceIntersection)
{
    int stride=gridDim.x * gridDim.y * gridDim.z * blockDim.x * blockDim.y * blockDim.z;
    int blockId = (gridDim.x * blockIdx.y) + blockIdx.x;
    int offset= (blockId * (blockDim.x * blockDim.y)) + (threadIdx.y * blockDim.x) + threadIdx.x;
    offset+=left;
    for(int i=offset;i<right;i+=stride){
        OctNode nowNode = NodeArray[i];
        int depthDIdx = i-left;
        int nowTriNum = triNums[depthDIdx];
        int nowCubeCatagory = cubeCatagory[depthDIdx];
        int nowTriangleBufferStart = 3 * triAddress[depthDIdx];
        int edgeHasVertex[12]={0};
        for(int j=0;j<12;++j){
            edgeHasVertex[j]=0;
        }
        for(int j=0;j<3*nowTriNum;j+=3){
            int edgeIdx[3];
            edgeIdx[0]=triangles[nowCubeCatagory][j];
            edgeIdx[1]=triangles[nowCubeCatagory][j+1];
            edgeIdx[2]=triangles[nowCubeCatagory][j+2];

            edgeHasVertex[edgeIdx[0]]=1;
            edgeHasVertex[edgeIdx[1]]=1;
            edgeHasVertex[edgeIdx[2]]=1;

            int vertexIdx[3];
            int e0 = nowNode.edges[edgeIdx[0]] - 1;
            int e1 = nowNode.edges[edgeIdx[1]] - 1;
            int e2 = nowNode.edges[edgeIdx[2]] - 1;
            if(e0 < 0 || e0 >= EdgeArray_sz || e1 < 0 || e1 >= EdgeArray_sz || e2 < 0 || e2 >= EdgeArray_sz) continue;
            vertexIdx[0] = vexAddress[e0];
            vertexIdx[1] = vexAddress[e1];
            vertexIdx[2] = vexAddress[e2];

            TriangleBuffer[ nowTriangleBufferStart + j ] = vertexIdx[0];
            TriangleBuffer[ nowTriangleBufferStart + j + 1 ] = vertexIdx[1];
            TriangleBuffer[ nowTriangleBufferStart + j + 2 ] = vertexIdx[2];
        }
        int nowFace;
        int parentNodeId;
        for(int j=0;j<6;++j){
            int mark=0;
            for(int k=0;k<4;++k){
                mark |= edgeHasVertex[faceEdges[j][k]];
            }
            if(mark){
                parentNodeId=NodeArray[i].parent;
                nowFace=nowNode.faces[j] - 1;
                if(nowFace < 0 || nowFace >= FaceArray_sz) continue;
                hasSurfaceIntersection[nowFace]=1;
                while(nowFace >= 0 && nowFace < FaceArray_sz && FaceArray[nowFace].hasParentFace != -1){
                    if(parentNodeId < 0) break;
                    nowFace=NodeArray[parentNodeId].faces[j] - 1;
                    parentNodeId = NodeArray[parentNodeId].parent;
                    if(nowFace < 0 || nowFace >= FaceArray_sz) break;
                    hasSurfaceIntersection[nowFace]=1;
                }
            }
        }
    }
}

__global__ void generateSubdivideTrianglePos(OctNode *SubdivideArray,int left,int right,
                                             int *SubdivideTriNums,int *SubdivideCubeCatagory,
                                             int SubdivideEdgeArray_sz,int *SubdivideVexAddress,
                                             int *SubdivideTriAddress, int *SubdivideTriangleBuffer)
{
    int stride=gridDim.x * gridDim.y * gridDim.z * blockDim.x * blockDim.y * blockDim.z;
    int blockId = (gridDim.x * blockIdx.y) + blockIdx.x;
    int offset= (blockId * (blockDim.x * blockDim.y)) + (threadIdx.y * blockDim.x) + threadIdx.x;
    offset+=left;
    for(int i=offset;i<right;i+=stride){
        OctNode nowNode = SubdivideArray[i];
        int depthDIdx = i-left;
        int nowTriNum = SubdivideTriNums[depthDIdx];
        int nowCubeCatagory = SubdivideCubeCatagory[depthDIdx];
        int nowTriangleBufferStart = 3 * SubdivideTriAddress[depthDIdx];
//        printf("%d %d\n",depthDIdx,nowTriangleBufferStart);
        for(int j=0;j<3*nowTriNum;j+=3){
            int edgeIdx[3];
            edgeIdx[0]=triangles[nowCubeCatagory][j];
            edgeIdx[1]=triangles[nowCubeCatagory][j+1];
            edgeIdx[2]=triangles[nowCubeCatagory][j+2];

            int vertexIdx[3];
            int e0 = nowNode.edges[edgeIdx[0]] - 1;
            int e1 = nowNode.edges[edgeIdx[1]] - 1;
            int e2 = nowNode.edges[edgeIdx[2]] - 1;
            if(e0 < 0 || e0 >= SubdivideEdgeArray_sz || e1 < 0 || e1 >= SubdivideEdgeArray_sz || e2 < 0 || e2 >= SubdivideEdgeArray_sz) continue;
            vertexIdx[0] = SubdivideVexAddress[e0];
            vertexIdx[1] = SubdivideVexAddress[e1];
            vertexIdx[2] = SubdivideVexAddress[e2];

            SubdivideTriangleBuffer[ nowTriangleBufferStart + j ] = vertexIdx[0];
            SubdivideTriangleBuffer[ nowTriangleBufferStart + j + 1 ] = vertexIdx[1];
            SubdivideTriangleBuffer[ nowTriangleBufferStart + j + 2 ] = vertexIdx[2];
        }
    }
}

__global__ void generateSubdivideTrianglePos(EasyOctNode *SubdivideArray,int left,int right,
                                             int *SubdivideTriNums,int *SubdivideCubeCatagory,
                                             int SubdivideEdgeArray_sz,int *SubdivideVexAddress,
                                             int *SubdivideTriAddress, int *SubdivideTriangleBuffer)
{
    int stride=gridDim.x * gridDim.y * gridDim.z * blockDim.x * blockDim.y * blockDim.z;
    int blockId = (gridDim.x * blockIdx.y) + blockIdx.x;
    int offset= (blockId * (blockDim.x * blockDim.y)) + (threadIdx.y * blockDim.x) + threadIdx.x;
    offset+=left;
    for(int i=offset;i<right;i+=stride){
        EasyOctNode nowNode = SubdivideArray[i];
        int depthDIdx = i-left;
        int nowTriNum = SubdivideTriNums[depthDIdx];
        int nowCubeCatagory = SubdivideCubeCatagory[depthDIdx];
        int nowTriangleBufferStart = 3 * SubdivideTriAddress[depthDIdx];
//        printf("%d %d\n",depthDIdx,nowTriangleBufferStart);
        for(int j=0;j<3*nowTriNum;j+=3){
            int edgeIdx[3];
            edgeIdx[0]=triangles[nowCubeCatagory][j];
            edgeIdx[1]=triangles[nowCubeCatagory][j+1];
            edgeIdx[2]=triangles[nowCubeCatagory][j+2];

            int vertexIdx[3];
            int e0 = nowNode.edges[edgeIdx[0]] - 1;
            int e1 = nowNode.edges[edgeIdx[1]] - 1;
            int e2 = nowNode.edges[edgeIdx[2]] - 1;
            if(e0 < 0 || e0 >= SubdivideEdgeArray_sz || e1 < 0 || e1 >= SubdivideEdgeArray_sz || e2 < 0 || e2 >= SubdivideEdgeArray_sz) continue;
            vertexIdx[0] = SubdivideVexAddress[e0];
            vertexIdx[1] = SubdivideVexAddress[e1];
            vertexIdx[2] = SubdivideVexAddress[e2];

            SubdivideTriangleBuffer[ nowTriangleBufferStart + j ] = vertexIdx[0];
            SubdivideTriangleBuffer[ nowTriangleBufferStart + j + 1 ] = vertexIdx[1];
            SubdivideTriangleBuffer[ nowTriangleBufferStart + j + 2 ] = vertexIdx[2];
        }
    }
}

__global__ void initFaceArray(OctNode *NodeArray,int left,int right,FaceNode *preFaceArray,int *DepthBuffer,Point3D<float> *CenterBuffer){

    int stride=gridDim.x * gridDim.y * gridDim.z * blockDim.x * blockDim.y * blockDim.z;
    int blockId = (gridDim.x * blockIdx.y) + blockIdx.x;
    int offset= (blockId * (blockDim.x * blockDim.y)) + (threadIdx.y * blockDim.x) + threadIdx.x;
    offset+=left;
    int NodeOwnerKey[6];
    int NodeOwnerIdx[6];
    for(int i=offset;i<right;i+=stride){
        int nowDepth = DepthBuffer[i];
        float halfWidth = 1.0f/(1<<(nowDepth+1));
        float Width = 1.0f/(1<<nowDepth);
        float Widthsq = Width * Width;
        Point3D<float> neighCenter[27];
        int neigh[27];
#pragma unroll
        for(int k=0;k<27;++k){
            neigh[k]=NodeArray[i].neighs[k];
            if(neigh[k] != -1){
                neighCenter[k]=CenterBuffer[neigh[k]];
            }
        }
        const Point3D<float> &nodeCenter = neighCenter[13];

        Point3D<float> faceCenterPos[6];
        int orientation;
        int off;
        int multi;
        for(int j=0;j<6;++j){
            orientation = j>>1;
            off = j&1;
            multi = (2*off)-1;
            faceCenterPos[j].coords[0] = nodeCenter.coords[0];
            faceCenterPos[j].coords[1] = nodeCenter.coords[1];
            faceCenterPos[j].coords[2] = nodeCenter.coords[2];
            faceCenterPos[j].coords[orientation] += multi * halfWidth;
        }

        for(int j=0;j<6;++j){
            NodeOwnerKey[j]=0x7fffffff;
        }
        for(int j=0;j<6;++j){
            NodeOwnerIdx[j]=-1;
        }
        for(int j=0;j<6;++j){
            for(int k=0;k<27;++k){
                if(neigh[k] != -1 && SquareDistance(faceCenterPos[j],neighCenter[k]) < Widthsq){
                    int neighKey = NodeArray[neigh[k]].key;
                    if(NodeOwnerKey[j]>neighKey){
                        NodeOwnerKey[j]=neighKey;
                        NodeOwnerIdx[j]=neigh[k];
                    }
                }
            }
        }

        int parent = NodeArray[i].parent;
        int sonKey = ( NodeArray[i].key >> (3 * (maxDepth-nowDepth)) ) & 7;
        for(int j=0;j<6;++j){
            if(NodeOwnerIdx[j] == i){
                int faceIdx = 6 * (i-left) + j;
                preFaceArray[faceIdx].ownerNodeIdx = i;
                preFaceArray[faceIdx].faceKind = j;
                if(parent == -1){
                    preFaceArray[faceIdx].hasParentFace = -1;
                }else{
                    if(parentFaceKind[sonKey][j] != -1){
                        preFaceArray[faceIdx].hasParentFace = 1;
                    }else{
                        preFaceArray[faceIdx].hasParentFace = -1;
                    }
                }
            }
        }

    }
}

struct validFace{
    __device__ bool operator()(const FaceNode &x){
        return x.ownerNodeIdx >= 0;
    }
};

__global__ void maintainFaceNodePointer(FaceNode *FaceArray,int FaceArray_sz,
                                        OctNode *NodeArray,
                                        int *DepthBuffer,Point3D<float> *CenterBuffer){
    int stride=gridDim.x * gridDim.y * gridDim.z * blockDim.x * blockDim.y * blockDim.z;
    int blockId = (gridDim.x * blockIdx.y) + blockIdx.x;
    int offset= (blockId * (blockDim.x * blockDim.y)) + (threadIdx.y * blockDim.x) + threadIdx.x;
    for(int i=offset;i<FaceArray_sz;i+=stride){
        int owner = FaceArray[i].ownerNodeIdx;
        int depth = DepthBuffer[owner];
        float halfWidth = 1.0f/(1<<(depth+1));
        float Width = 1.0f/(1<<depth);
        float Widthsq = Width * Width;

        Point3D<float> neighCenter[27];
        int neigh[27];
        for(int k=0;k<27;++k){
            neigh[k]=NodeArray[owner].neighs[k];
            if(neigh[k] != -1){
                neighCenter[k]=CenterBuffer[neigh[k]];
            }
        }

        const Point3D<float> &nodeCenter = neighCenter[13];
        Point3D<float> faceCenterPos;
        int kind = FaceArray[i].faceKind;
        int orientation = kind >> 1;
        int off = kind & 1;
        int multi = (2*off)-1;

        faceCenterPos.coords[0] = nodeCenter.coords[0];
        faceCenterPos.coords[1] = nodeCenter.coords[1];
        faceCenterPos.coords[2] = nodeCenter.coords[2];
        faceCenterPos.coords[orientation] += multi *halfWidth;

        int cnt=0;
        for(int k=0;k<27;++k){
            if(neigh[k] != -1 && SquareDistance(faceCenterPos,neighCenter[k]) < Widthsq){
                FaceArray[i].nodes[cnt] = neigh[k];
                ++cnt;
                int idx = orientation << 1;
                if(neighCenter[k].coords[orientation]-faceCenterPos.coords[orientation]<0)
                    ++idx;

                NodeArray[neigh[k]].faces[idx] = i+1;
            }
        }
    }
}

__global__ void ProcessLeafNodesAtOtherDepth(OctNode *NodeArray,int left,int right,
                                             VertexNode *VertexArray, int VertexArray_sz, float *vvalue,
                                             int FaceArray_sz,int *hasSurfaceIntersection)
{
    int stride=gridDim.x * gridDim.y * gridDim.z * blockDim.x * blockDim.y * blockDim.z;
    int blockId = (gridDim.x * blockIdx.y) + blockIdx.x;
    int offset= (blockId * (blockDim.x * blockDim.y)) + (threadIdx.y * blockDim.x) + threadIdx.x;
    offset+=left;
    for(int i=offset;i<right;i+=stride){
        OctNode nowNode = NodeArray[i];
        int hasTri=0;
        // Guard vertex indices to avoid out-of-bounds reads: indices are 1-based
        int v0 = nowNode.vertices[0];
        if(v0 > 0 && v0 <= VertexArray_sz){
            int sign = (vvalue[v0-1] < 0 )? -1:1;
            for(int j=1;j<8;++j){
                int vj = nowNode.vertices[j];
                if(vj > 0 && vj <= VertexArray_sz){
                    if(sign * vvalue[vj-1] < 0) {
                        hasTri=1;
                        break;
                    }
                }
            }
        } else {
            // invalid vertex indices — treat as no triangle and continue
            hasTri = 0;
        }
        NodeArray[i].hasTriangle=hasTri;

        int hasIntersection=0;
        for(int j=0;j<6;++j){
            int fj = nowNode.faces[j];
            if(fj > 0 && fj <= FaceArray_sz){
                // face indices are 1-based; assume hasSurfaceIntersection length equals FaceArray_sz on host
                if(hasSurfaceIntersection[fj-1]){
                    hasIntersection=1;
                    break;
                }
            }
        }
        NodeArray[i].hasIntersection=hasIntersection;
    }
}

struct ifSubdivide{
    __device__ bool operator()(const OctNode &x){
        return (x.children[0] == -1) && (x.hasTriangle || x.hasIntersection);
    }
};

__global__ void precomputeSubdivideDepth(OctNode *SubdivideNode,int SubdivideNum,
                                         int *DepthBuffer,int NodeArray_sz,
                                         int *SubdivideDepthBuffer,
                                         int *SubdivideDepthNum)
{
    int stride=gridDim.x * gridDim.y * gridDim.z * blockDim.x * blockDim.y * blockDim.z;
    int blockId = (gridDim.x * blockIdx.y) + blockIdx.x;
    int offset= (blockId * (blockDim.x * blockDim.y)) + (threadIdx.y * blockDim.x) + threadIdx.x;
    for(int i=offset;i<SubdivideNum;i+=stride){
        int nowNodeId = SubdivideNode[i].neighs[13];
        if(nowNodeId < 0 || nowNodeId >= NodeArray_sz){
            SubdivideDepthBuffer[i] = -1;
            continue;
        }
        int depth = DepthBuffer[nowNodeId];
        if(depth < 1 || depth > maxDepth){
            SubdivideDepthBuffer[i] = -1;
            continue;
        }
        SubdivideDepthBuffer[i] = depth;
        SubdivideDepthNum[i + depth * SubdivideNum] = 1;
    }
}

// correct, but the local memory doesn't support this function to run successfully
// deprecated
__global__ void initFixedDepthNums(OctNode *SubdivideNode,int left,int right,
                                   int *SubdivideDepthBuffer,
                                   int *fixedDepthNums)
{
    int stride=gridDim.x * gridDim.y * gridDim.z * blockDim.x * blockDim.y * blockDim.z;
    int blockId = (gridDim.x * blockIdx.y) + blockIdx.x;
    int offset= (blockId * (blockDim.x * blockDim.y)) + (threadIdx.y * blockDim.x) + threadIdx.x;
    offset += left;
    for(int i=offset;i<right;i+=stride) {
        if(SubdivideDepthBuffer[i] < 1 || SubdivideDepthBuffer[i] > maxDepth) continue;
        int nodeNum=1;
        for(int depth=SubdivideDepthBuffer[i];depth <= maxDepth;++depth){
            fixedDepthNums[ (depth-1) * (right-left) + i - left] = nodeNum;
//            nodeNum *= 8;
            nodeNum <<= 3;
        }
    }
}

// correct, but the local memory doesn't support this function to run successfully
// deprecated
__global__ void wholeRebuildArray(OctNode *SubdivideNode,int left,int right,
                                  OctNode *NodeArray,int NodeArray_sz,
                                  int *SubdivideDepthBuffer,
                                  int *depthNodeAddress_d,int *fixedDepthAddress,
                                  EasyOctNode *RebuildArray,
                                  int *RebuildDepthBuffer,Point3D<float> *RebuildCenterBuffer,
                                  int *ReplaceNodeId,int *IsRoot)
{
    int stride=gridDim.x * gridDim.y * gridDim.z * blockDim.x * blockDim.y * blockDim.z;
    int blockId = (gridDim.x * blockIdx.y) + blockIdx.x;
    int offset= (blockId * (blockDim.x * blockDim.y)) + (threadIdx.y * blockDim.x) + threadIdx.x;
    offset += left;
    int depthNodeAddress[maxDepth+1];
    for(int i=0;i<=maxDepth;++i){
        depthNodeAddress[i]=depthNodeAddress_d[i];
    }
    int finerSubdivideNum = right - left;
    for(int i=offset;i<right;i+=stride){
        int nowDepth = SubdivideDepthBuffer[i];
        if(nowDepth < 1 || nowDepth > maxDepth) continue;
        int relativeId = i - left;
        int fixedDepthOffset = fixedDepthAddress[(nowDepth-1) * finerSubdivideNum + relativeId];
        int nowIdx = depthNodeAddress[nowDepth] + fixedDepthOffset;
        OctNode rootNode = SubdivideNode[i];
        int replacedId = rootNode.neighs[13];
        rootNode.neighs[13] = NodeArray_sz + nowIdx;
        RebuildArray[nowIdx] = rootNode;

        ReplaceNodeId[nowIdx] = replacedId;

        RebuildDepthBuffer[nowIdx] = nowDepth;

        IsRoot[nowIdx] = 1;
        Point3D<float> thisNodeCenter;
        getNodeCenterAllDepth(rootNode.key,thisNodeCenter,nowDepth);
        RebuildCenterBuffer[nowIdx] = thisNodeCenter;

        int sonKey = ( rootNode.key >> (3 * (maxDepth-nowDepth)) ) & 7;
        NodeArray[rootNode.parent].children[sonKey] = NodeArray_sz + nowIdx;
        int parentNodeIdx;
        int childrenNums=8;
        while(nowDepth < maxDepth) {
            ++nowDepth;
            fixedDepthOffset = fixedDepthAddress[(nowDepth - 1) * finerSubdivideNum + relativeId];
            nowIdx = depthNodeAddress[nowDepth] + fixedDepthOffset;
            for (int j = 0; j < childrenNums; j+=8) {
                int fatherFixedDepthOffset = fixedDepthAddress[(nowDepth-2) * finerSubdivideNum + relativeId];
                parentNodeIdx = depthNodeAddress[nowDepth-1] + fatherFixedDepthOffset + j/8;
                int parentGlobalIdx=RebuildArray[parentNodeIdx].neighs[13];
                int parentKey=RebuildArray[parentNodeIdx].key;
                for(int k=0;k<8;++k){
                    int thisRoundIdx = nowIdx + j + k;
                    int nowKey = parentKey | (k << (3 * (maxDepth - nowDepth)));
                    RebuildArray[thisRoundIdx].parent = parentGlobalIdx;
                    RebuildArray[thisRoundIdx].key = nowKey;
                    RebuildArray[thisRoundIdx].neighs[13] = NodeArray_sz + thisRoundIdx;

                    ReplaceNodeId[thisRoundIdx] = replacedId;

                    RebuildDepthBuffer[thisRoundIdx] = nowDepth;

                    getNodeCenterAllDepth(nowKey,thisNodeCenter,nowDepth);
                    RebuildCenterBuffer[thisRoundIdx] = thisNodeCenter;

                    RebuildArray[parentNodeIdx].children[k] = NodeArray_sz + thisRoundIdx;
                }
            }
            childrenNums<<=3;
        }
    }
}

__device__ int getSubdivideDepth(const int &rootDepth,const int &idx){
    int up = idx*7+1;
    int base = 8;
    int relativeDepth = 0;
    while(base <= up){
        ++relativeDepth;
        base<<=3;
    }
    return rootDepth + relativeDepth;
}

__global__ void singleRebuildArray(int NodeArray_sz,
                                   OctNode *SubdivideNode,int *SubdivideDepthBuffer,int iterRound,
                                   EasyOctNode *SubdivideArray,int SubdivideArray_sz,
                                   int *SubdivideArrayDepthBuffer,Point3D<float> *SubdivideArrayCenterBuffer)
{
    int stride=gridDim.x * gridDim.y * gridDim.z * blockDim.x * blockDim.y * blockDim.z;
    int blockId = (gridDim.x * blockIdx.y) + blockIdx.x;
    int offset= (blockId * (blockDim.x * blockDim.y)) + (threadIdx.y * blockDim.x) + threadIdx.x;
    int rootId = SubdivideNode[iterRound].neighs[13];
    int rootDepth = SubdivideDepthBuffer[iterRound];
    int rootKey = SubdivideNode[iterRound].key;
    for(int i=offset;i<SubdivideArray_sz;i+=stride){
        int thisNodeDepth = getSubdivideDepth(rootDepth,i);
        int relativeDepth = thisNodeDepth - rootDepth;
        int idxOffset = i - (qpow(8,relativeDepth)-1)/7;

        if(thisNodeDepth < maxDepth){
            int nextDepthAddress = (qpow(8,relativeDepth+1)-1)/7;
            for(int k=0;k<8;++k){
                SubdivideArray[i].children[k] = NodeArray_sz + nextDepthAddress + (idxOffset << 3) + k;
            }
        }else{
            for(int k=0;k<8;++k){
                SubdivideArray[i].children[k] = -1;
            }
        }

        if(i != 0){
            int parentDepthAddress = (qpow(8,relativeDepth-1)-1)/7;
            SubdivideArray[i].parent = NodeArray_sz + parentDepthAddress + (idxOffset >> 3);
        }

        int thisKey = rootKey;
        thisKey |= (idxOffset) << (3 * (maxDepth-thisNodeDepth));
        SubdivideArray[i].key = thisKey;

        SubdivideArrayDepthBuffer[i] = thisNodeDepth;
        Point3D<float> thisNodeCenter;
        getNodeCenterAllDepth(thisKey,thisNodeCenter,thisNodeDepth);
        SubdivideArrayCenterBuffer[i]=thisNodeCenter;
    }
}

__global__ void computeRebuildNeighbor(OctNode *SubdivideArray,int left,int right,
                                       OctNode *NodeArray,int NodeArray_sz,
                                       int depthD)
{
    int stride=gridDim.x * gridDim.y * gridDim.z * blockDim.x * blockDim.y * blockDim.z;
    int blockId = (gridDim.x * blockIdx.y) + blockIdx.x;
    int offset= (blockId * (blockDim.x * blockDim.y)) + (threadIdx.y * blockDim.x) + threadIdx.x;
    offset+=left;
    for(int i=offset;i<right;i+=stride){
        for(int j=0;j<27;++j){
            int sonKey = ( SubdivideArray[i].key >> (3 * (maxDepth-depthD)) ) & 7;
            int parentIdx = SubdivideArray[i].parent;
            int neighParent;
            if(parentIdx < NodeArray_sz){
                neighParent = NodeArray[ parentIdx ].neighs[LUTparent[sonKey][j]];
            }else{
                neighParent = SubdivideArray[ parentIdx - NodeArray_sz ].neighs[LUTparent[sonKey][j]];
            }
            if(neighParent != -1){
                if(neighParent < NodeArray_sz) {
                    SubdivideArray[i].neighs[j] = NodeArray[neighParent].children[LUTchild[sonKey][j]];
                }else{
                    SubdivideArray[i].neighs[j] = SubdivideArray[neighParent - NodeArray_sz ].children[LUTchild[sonKey][j]];
                }
            }else{
                SubdivideArray[i].neighs[j]= -1;
            }
        }
    }
}

__global__ void computeRebuildNeighbor(EasyOctNode *SubdivideArray,int left,int right,
                                       OctNode *NodeArray,int NodeArray_sz,
                                       int depthD)
{
    int stride=gridDim.x * gridDim.y * gridDim.z * blockDim.x * blockDim.y * blockDim.z;
    int blockId = (gridDim.x * blockIdx.y) + blockIdx.x;
    int offset= (blockId * (blockDim.x * blockDim.y)) + (threadIdx.y * blockDim.x) + threadIdx.x;
    offset+=left;
    for(int i=offset;i<right;i+=stride){
        for(int j=0;j<27;++j){
            int sonKey = ( SubdivideArray[i].key >> (3 * (maxDepth-depthD)) ) & 7;
            int parentIdx = SubdivideArray[i].parent;
            int neighParent;
            if(parentIdx < NodeArray_sz){
                neighParent = NodeArray[ parentIdx ].neighs[LUTparent[sonKey][j]];
            }else{
                neighParent = SubdivideArray[ parentIdx - NodeArray_sz ].neighs[LUTparent[sonKey][j]];
            }
            if(neighParent != -1){
                if(neighParent < NodeArray_sz) {
                    SubdivideArray[i].neighs[j] = NodeArray[neighParent].children[LUTchild[sonKey][j]];
                }else{
                    SubdivideArray[i].neighs[j] = SubdivideArray[neighParent - NodeArray_sz ].children[LUTchild[sonKey][j]];
                }
            }else{
                SubdivideArray[i].neighs[j]= -1;
            }
        }
    }
}


__host__ void insertTriangle(Point3D<float> *VertexBuffer,const int &allVexNums,
                             int *TriangleBuffer,const int &allTriNums,
                             CoredVectorMeshData &mesh)
{
    int previousVertex = mesh.inCorePoints.size();
    for(int i=0;i<allVexNums;++i){
        if(abs(VertexBuffer[i].coords[0])<EPSILON)
            printf("error\n");
        mesh.inCorePoints.push_back(VertexBuffer[i]);
    }
    int inCoreFlag=0;
    for(int i=0;i<3;++i){
        inCoreFlag|=CoredMeshData::IN_CORE_FLAG[i];
    }
    int skippedRepeatedIndex = 0;
    int skippedZeroArea = 0;
    for(int i=0;i<allTriNums;++i){
        TriangleIndex tri;
        for(int j=0;j<3;++j) {
            tri.idx[j] = TriangleBuffer[3*i+j] + previousVertex;
            if(tri.idx[j]<0 || tri.idx[j]>=allVexNums + previousVertex){
                printf("%d %d\n",tri.idx[j]-previousVertex,allVexNums);
                printf("tri error\n");
            }
        }
        if(tri.idx[0] == tri.idx[1] || tri.idx[1] == tri.idx[2] || tri.idx[0] == tri.idx[2]){
            ++skippedRepeatedIndex;
            continue;
        }
        const Point3D<float>& p0 = mesh.inCorePoints[tri.idx[0]];
        const Point3D<float>& p1 = mesh.inCorePoints[tri.idx[1]];
        const Point3D<float>& p2 = mesh.inCorePoints[tri.idx[2]];
        const double ax = double(p1.coords[0]) - double(p0.coords[0]);
        const double ay = double(p1.coords[1]) - double(p0.coords[1]);
        const double az = double(p1.coords[2]) - double(p0.coords[2]);
        const double bx = double(p2.coords[0]) - double(p0.coords[0]);
        const double by = double(p2.coords[1]) - double(p0.coords[1]);
        const double bz = double(p2.coords[2]) - double(p0.coords[2]);
        const double cx = ay * bz - az * by;
        const double cy = az * bx - ax * bz;
        const double cz = ax * by - ay * bx;
        const double area2 = cx * cx + cy * cy + cz * cz;
        if(area2 <= TRIANGLE_AREA2_EPS){
            ++skippedZeroArea;
            continue;
        }
        mesh.addTriangle(tri,inCoreFlag);
    }
    printf("Triangle filter: skipped repeated=%d zero_area=%d\n",
           skippedRepeatedIndex, skippedZeroArea);
}

int main(int argc,char** argv) {
    RuntimeOptions options;
    if(!ParseArgs(argc, argv, options)){
        return 1;
    }
//    char fileName[]="/home/davidxu/horse.npts";
//    char outName[]="/home/davidxu/horse.ply";
    printf("Runtime options: input=%s output=%s scale=%f compiled_depth=%d no_subdivide=%d clamp_dx=%d clamp_field=%d fill_holes_max_loop=%d\n",
           options.inputPath.c_str(), options.outputPath.c_str(), options.scaleFactor,
           maxDepth_h, int(options.noSubdivide), int(options.clampDx), int(options.clampField), options.fillHolesMaxLoop);
    printf("Smoothing options: solution_passes=%d solution_blend=%f field_passes=%d field_blend=%f\n",
           options.smoothSolutionPasses, options.smoothSolutionBlend,
           options.smoothFieldPasses, options.smoothFieldBlend);

    int NodeArrayCount_h[maxDepth_h+1];
    int BaseAddressArray[maxDepth_h+1];

    Point3D<float> *samplePoints_d=NULL, *sampleNormals_d=NULL;
    int *PointToNodeArrayD;
    OctNode *NodeArray;
    int count=0;
    int NodeArray_sz=0;
    Point3D<float> center;
    float scale;

    double project_st=cpuSecond();

    // the number of nodes at maxDepth is very large, some maintaining of their info is time-consuming
    pipelineBuildNodeArray(const_cast<char*>(options.inputPath.c_str()),options.scaleFactor,center,scale,count,NodeArray_sz,
                           NodeArrayCount_h,BaseAddressArray,
                           samplePoints_d,sampleNormals_d,PointToNodeArrayD,NodeArray );

    printf("NodeArray_sz:%d\n",NodeArray_sz);

    // Quick Thrust sanity test
    {   int _curDev=-1, _devCount=0; cudaGetDevice(&_curDev); cudaGetDeviceCount(&_devCount);
        printf("DEBUG: Thrust sanity test start device=%d device_count=%d\n", _curDev, _devCount);
    }
    try {
        thrust::device_vector<int> tv(16);
        thrust::fill(tv.begin(), tv.end(), 1);
        int s = thrust::reduce(tv.begin(), tv.end(), 0);
        printf("DEBUG: Thrust sanity reduce result=%d\n", s);
    } catch(thrust::system_error &e) {
        fprintf(stderr, "THRUST SANITY ERROR: %s\n", e.what());
    }

//    outputDeviceArray<<<1,1>>>(PointToNodeArrayD,20);
//    cudaDeviceSynchronize();

    int *BaseAddressArray_d=NULL;
    CHECK(cudaMalloc((int **)&BaseAddressArray_d,sizeof(int)*(maxDepth_h+1) ));
    CHECK(cudaMemcpy(BaseAddressArray_d,BaseAddressArray,sizeof(int)*(maxDepth_h+1),cudaMemcpyHostToDevice));
//    for(int i=0;i<=maxDepth_h;++i){
//        printf("%d %d\n",NodeArrayCount_h[i],BaseAddressArray[i]);
//    }


//    OctNode *a=(OctNode *)malloc(sizeof(OctNode)*(BaseAddressArray[maxDepth_h]+NodeArrayCount_h[maxDepth_h]));
//    cudaMemcpy(a,NodeArray,sizeof(OctNode)*(BaseAddressArray[maxDepth_h]+NodeArrayCount_h[maxDepth_h]),cudaMemcpyDeviceToHost);
//    for(int i=BaseAddressArray[1];i<BaseAddressArray[3];++i){
//        std::cout<<std::bitset<32>(a[i].key)<<" pidx:"<<a[i].pidx<<" pnum:"<<a[i].pnum<<std::endl;
//        int idx[3];
//        getFunctionIdxOfNode(a[i].key, getDepth(i,BaseAddressArray),idx);
//        std::cout<<getDepth(i,BaseAddressArray)<<std::endl;
//        for(int j=0;j<3;++j){
//            printf("idx[%d]:%d ",j,idx[j]);
//        }
//        puts("");
//    }

    // ----------------------------------------------------

    double cpu_st=cpuSecond();

    PPolynomial<convTimes> ReconstructionFunction = PPolynomial<convTimes>::GaussianApproximation();
    FunctionData<convTimes,double> fData;
    fData.set(maxDepth_h,ReconstructionFunction,normalize,0);
    //  precomputed inner product table may can be optimized to GPU parallel
    fData.setDotTables(fData.DOT_FLAG | fData.D_DOT_FLAG | fData.D2_DOT_FLAG);
    PPolynomial<convTimes> &F=ReconstructionFunction;
    switch(normalize){
        case 2:
            F=F/sqrt((F*F).integral(F.polys[0].start,F.polys[F.polyCount-1].start));
            break;
        case 1:
            F=F/F.integral(F.polys[0].start,F.polys[F.polyCount-1].start);
            break;
        default:
            F=F/F(0);
    }

    long long nByte = 1ll * sizeof(double) * fData.res * fData.res;
    double *dot_F_F=NULL;
    CHECK(cudaMalloc((double **)&dot_F_F,nByte));
    CHECK(cudaMemcpy(dot_F_F,fData.dotTable,nByte,cudaMemcpyHostToDevice));

    double *dot_F_DF=NULL;
    CHECK(cudaMalloc((double **)&dot_F_DF,nByte));
    CHECK(cudaMemcpy(dot_F_DF,fData.dDotTable,nByte,cudaMemcpyHostToDevice));

    double *dot_F_D2F=NULL;
    CHECK(cudaMalloc((double **)&dot_F_D2F,nByte));
    CHECK(cudaMemcpy(dot_F_D2F,fData.d2DotTable,nByte,cudaMemcpyHostToDevice));

    fData.clearDotTables(fData.DOT_FLAG | fData.D_DOT_FLAG | fData.D2_DOT_FLAG);

    std::vector< ConfirmedPPolynomial<convTimes+1,convTimes+2> > baseFunctions_h;
    for(int i=0;i<fData.res;++i){
        baseFunctions_h.push_back(fData.baseFunctions[i]);
    }

    ConfirmedPPolynomial<convTimes+1,convTimes+2> *baseFunctions_d=NULL;
    nByte = 1ll * sizeof(ConfirmedPPolynomial<convTimes+1,convTimes+2>) * fData.res;
    CHECK(cudaMalloc((ConfirmedPPolynomial<convTimes+1,convTimes+2>**)&baseFunctions_d,nByte));
    CHECK(cudaMemcpy(baseFunctions_d,baseFunctions_h.data(),nByte,cudaMemcpyHostToDevice));

    double cpu_ed=cpuSecond();
    printf("CPU generate precomputed inner product table takes:%lfs\n",cpu_ed-cpu_st);

    // ----------------------------------------------------

    ConfirmedPPolynomial<convTimes,convTimes+2> BaseFunctionMaxDepth(ReconstructionFunction.scale(1.0/(1<<maxDepth_h)));
    nByte = 1ll * sizeof(BaseFunctionMaxDepth);
    ConfirmedPPolynomial<convTimes,convTimes+2> *BaseFunctionMaxDepth_d= NULL;
    CHECK(cudaMalloc((ConfirmedPPolynomial<convTimes,convTimes+2>**)&BaseFunctionMaxDepth_d,nByte));
    CHECK(cudaMemcpy(BaseFunctionMaxDepth_d,&BaseFunctionMaxDepth,nByte,cudaMemcpyHostToDevice));

    int NodeDNum=NodeArrayCount_h[maxDepth_h];

    Point3D<float> *VectorField=NULL;
    nByte = 1ll * sizeof(Point3D<float>) * NodeArrayCount_h[maxDepth_h];
    CHECK(cudaMalloc((Point3D<float> **)&VectorField,nByte));
    CHECK(cudaMemset(VectorField,0,nByte));

    double st=cpuSecond();
    // Use smaller per-block thread count to reduce register/shared-memory pressure
    const int tpx = 16; // threads per block in x
    const int tpy = 16; // threads per block in y (tpx*tpy = 256)
    const int threadsPerBlock = tpx * tpy;
    int blocks = (NodeArray_sz + threadsPerBlock - 1) / threadsPerBlock;
    dim3 grid(blocks, 1);
    dim3 block(tpx, tpy);
    computeVectorField<<<grid,block>>>(BaseFunctionMaxDepth_d,samplePoints_d,sampleNormals_d,
                                       NodeArray,BaseAddressArray[maxDepth_h],NodeArray_sz,VectorField);
    getLastCudaError("computeVectorField kernel launch");
    checkCudaErrors(cudaDeviceSynchronize());

//    outputDeviceArray<<<1,1>>>(VectorField,200);
//    cudaDeviceSynchronize();

    double mid1=cpuSecond();
    printf("Compute Vector Field takes:%lfs\n",mid1-st);

    // ----------------------------------------------------

    float *Divergence=NULL;
    nByte = 1ll * sizeof(float) * NodeArray_sz;
    CHECK(cudaMallocManaged((float **)&Divergence,nByte));
    CHECK(cudaMemset(Divergence,0,nByte));

    EncodedIndex *EncodedNodeIdxInFunction=NULL;
    nByte = 1ll * sizeof(EncodedIndex) * NodeArray_sz;
    CHECK(cudaMalloc((EncodedIndex **)&EncodedNodeIdxInFunction, nByte));
    precomputeEncodedFunctionIdxOfNode<<<grid,block>>>(BaseAddressArray_d,
                                                       NodeArray, NodeArray_sz,
                                                       EncodedNodeIdxInFunction);
    getLastCudaError("precomputeEncodedFunctionIdxOfNode kernel launch");
    checkCudaErrors(cudaDeviceSynchronize());
    double mid2=cpuSecond();
    printf("Precompute Function index of node takes:%lfs\n",mid2-mid1);

    // memory access is very slow, maybe optimize it by setting faster memory.
    printf("left:%d,right:%d\n",BaseAddressArray[5],NodeArray_sz);
        computeEncodedFinerNodesDivergence<<<grid,block>>>(BaseAddressArray_d, EncodedNodeIdxInFunction,
                                                           NodeArray, BaseAddressArray[5],BaseAddressArray[maxDepth_h]+NodeArrayCount_h[maxDepth_h],
                                                           VectorField, dot_F_DF,
                                                           Divergence,NodeArray_sz);
    getLastCudaError("computeEncodedFinerNodesDivergence kernel launch");
    checkCudaErrors(cudaDeviceSynchronize());

//    float *Divergence_h=(float *)malloc(sizeof(float)*NodeArray_sz);
//    cudaMemcpy(Divergence_h,Divergence,sizeof(float)*NodeArray_sz,cudaMemcpyDeviceToHost);
//    for(int i=BaseAddressArray[5];i<BaseAddressArray[6];++i){
//        printf("%f\n",Divergence[i]);
//    }

    double mid3=cpuSecond();
    printf("Compute finer depth nodes' divergence takes:%lfs\n",mid3-mid2);

    // ----------------------------------------------------

    // maybe can be optimized by running all nodes at the same time.
//    nByte = 1ll * sizeof(float) * NodeDNum;
    for(int i=4;i>=0;--i){
        for(int j=BaseAddressArray[i];j<BaseAddressArray[i+1];++j){
            int *coverNums=NULL;
            CHECK(cudaMalloc((int**)&coverNums,sizeof(int) * 28));
            CHECK(cudaMemset(coverNums,0,sizeof(int) * 28));
            computeCoverNums<<<1,1>>>(NodeArray,j,NodeArray_sz,coverNums);
            getLastCudaError("computeCoverNums kernel launch");
            checkCudaErrors(cudaDeviceSynchronize());
            int coverNums_h[28];
            CHECK(cudaMemcpy(coverNums_h,coverNums,sizeof(int) * 28,cudaMemcpyDeviceToHost));
//            printf("%d,%d\n",j,coverNums_h);

            float *divg=NULL;
            nByte = 1ll * sizeof(float)*coverNums_h[27];
            CHECK(cudaMalloc((float**)&divg,nByte));
            CHECK(cudaMemset(divg,0,nByte));

            int *DIdxArray=NULL;
            nByte = 1ll * sizeof(int)*coverNums_h[27];
            CHECK(cudaMalloc((int**)&DIdxArray,nByte));
            CHECK(cudaMemset(DIdxArray,0,nByte));

            generateDIdxArray<<<grid,block>>>(NodeArray,j,NodeArray_sz,coverNums,DIdxArray);
            getLastCudaError("generateDIdxArray kernel launch");
            checkCudaErrors(cudaDeviceSynchronize());

            computeEncodedCoarserNodesDivergence<<<grid,block>>>(DIdxArray, coverNums_h[27], BaseAddressArray_d,
                                                                 EncodedNodeIdxInFunction,
                                                                 VectorField, dot_F_DF,
                                                                 j, divg,NodeArray_sz);
            getLastCudaError("computeEncodedCoarserNodesDivergence kernel launch");
            checkCudaErrors(cudaDeviceSynchronize());
                        thrust::device_ptr<float> divg_ptr=thrust::device_pointer_cast<float>(divg);
                        { int _curDev=-1, _devCount=0; cudaGetDevice(&_curDev); cudaGetDeviceCount(&_devCount); 
                            checkCudaErrors(cudaSetDevice(_curDev));
                            printf("DEBUG: before thrust::reduce(divg) device=%d device_count=%d coverNums=%d\n", _curDev, _devCount, coverNums_h[27]); 
                            cudaPointerAttributes _pat; cudaError_t _perr = cudaPointerGetAttributes(&_pat, (void*)divg);
                              if(_perr==cudaSuccess) {
                                  printf("DEBUG: divg pointer attributes: device=%d type=%d\n", _pat.device, (int)_pat.type);
                              } else {
                                    printf("DEBUG: cudaPointerGetAttributes failed: %d\n", _perr);
                            }
                        }
                        // Sum on host to avoid Thrust issues seen on some systems
                        cudaDeviceSynchronize();
                        {
                            int _n = coverNums_h[27];
                            float *tmp_h = (float*)malloc(sizeof(float) * _n);
                            if(tmp_h){
                                CHECK(cudaMemcpy(tmp_h, divg, sizeof(float) * _n, cudaMemcpyDeviceToHost));
                                float val_h = 0.0f;
                                for(int _i=0; _i<_n; ++_i) val_h += tmp_h[_i];
                                free(tmp_h);
                                CHECK(cudaMemcpy(Divergence+j, &val_h, sizeof(float), cudaMemcpyHostToDevice));
                            } else {
                                // fallback to device reduce if malloc fails
                                float val=thrust::reduce(thrust::cuda::par, divg_ptr,divg_ptr+coverNums_h[27], 0.0f);
                                CHECK(cudaMemcpy(Divergence+j,&val,sizeof(float),cudaMemcpyHostToDevice));
                            }
                        }

            cudaFree(coverNums);
            cudaFree(DIdxArray);
            cudaFree(divg);
        }
    }
    cudaFree(VectorField);

    double mid4=cpuSecond();
    printf("Compute coarser depth nodes' divergence takes:%lfs\n",mid4-mid3);

    // ----------------------------------------------------

    // d_x is the Solution
    float *d_x=NULL;
    LaplacianIteration(BaseAddressArray,NodeArrayCount_h,4,
                       EncodedNodeIdxInFunction,NodeArray,Divergence,
                       NodeArray_sz,
                       dot_F_F,dot_F_D2F,
                       d_x);
    cudaFree(Divergence);
    AnalyzeDeviceArray("d_x", d_x, NodeArray_sz, options.clampDxAbs, options.clampDx);
    if(options.smoothSolutionPasses > 0 && options.smoothSolutionBlend > 0.0f){
        float *smoothedDx = NULL;
        nByte = 1ll * sizeof(float) * NodeArray_sz;
        CHECK(cudaMalloc((float**)&smoothedDx, nByte));
        for(int pass=0; pass<options.smoothSolutionPasses; ++pass){
            smoothNodeSolutionAtDepth<<<grid,block>>>(NodeArray,BaseAddressArray[maxDepth_h],NodeArray_sz,
                                                      d_x,smoothedDx,options.smoothSolutionBlend);
            getLastCudaError("smoothNodeSolutionAtDepth kernel launch");
            checkCudaErrors(cudaDeviceSynchronize());
            CHECK(cudaMemcpy(d_x + BaseAddressArray[maxDepth_h], smoothedDx + BaseAddressArray[maxDepth_h],
                             sizeof(float) * (NodeArray_sz - BaseAddressArray[maxDepth_h]), cudaMemcpyDeviceToDevice));
        }
        cudaFree(smoothedDx);
        AnalyzeDeviceArray("d_x_smoothed", d_x, NodeArray_sz, options.clampDxAbs, false);
    }

    double mid5=cpuSecond();
    printf("GPU Laplacian Iteration takes:%lfs\n",mid5-mid4);

    // ----------------------------------------------------

    float *pointValue=NULL;
    nByte = 1ll * sizeof(float)*count;
    CHECK(cudaMalloc((float**)&pointValue,nByte));
    CHECK(cudaMemset(pointValue,0,nByte));

    int *pointValueDebugCounters = NULL;
    CHECK(cudaMallocManaged((int**)&pointValueDebugCounters,4 * sizeof(int)));
    CHECK(cudaMemset(pointValueDebugCounters,0,4 * sizeof(int)));

    grid=dim3(32);
    block=dim3(32);
    calculatePointsImplicitFunctionValue<<<grid,block>>>(samplePoints_d,PointToNodeArrayD,count,BaseAddressArray[maxDepth_h],
                                                         NodeArray,d_x,
                                                         EncodedNodeIdxInFunction,baseFunctions_d,
                                                         pointValue,NodeArray_sz,pointValueDebugCounters);
    getLastCudaError("calculatePointsImplicitFunctionValue kernel launch");
    checkCudaErrors(cudaDeviceSynchronize());
    if(pointValueDebugCounters[0] || pointValueDebugCounters[1] ||
       pointValueDebugCounters[2] || pointValueDebugCounters[3]){
        printf("DEBUG: pointValue guards bad_leaf=%d bad_node=%d bad_encode=%d bad_parent=%d\n",
               pointValueDebugCounters[0],
               pointValueDebugCounters[1],
               pointValueDebugCounters[2],
               pointValueDebugCounters[3]);
    }
    AnalyzeDeviceArray("pointValue", pointValue, count, options.clampFieldAbs, options.clampField);

    float isoValue = ComputeIsoValueFromDevice(pointValue, count, options);

    double mid6 = cpuSecond();
    printf("isoValue:%f\nGPU calculate isoValue takes:%lfs\n",isoValue,mid6-mid5);
    cudaFree(pointValueDebugCounters);
    cudaFree(pointValue);

    // ----------------------------------------------------

    // pre-compute the center of node ?
    int *DepthBuffer=NULL;
    nByte = 1ll * sizeof(int) * NodeArray_sz;
    CHECK(cudaMalloc((int**)&DepthBuffer,nByte));

    Point3D<float> *CenterBuffer=NULL;
    nByte = 1ll * sizeof(Point3D<float>) * NodeArray_sz;
    CHECK(cudaMallocManaged((Point3D<float>**)&CenterBuffer,nByte));

    precomputeDepthAndCenter<<<grid,block>>>(BaseAddressArray_d,NodeArray,NodeArray_sz,
                                             DepthBuffer,CenterBuffer);
    getLastCudaError("precomputeDepthAndCenter kernel launch");
    checkCudaErrors(cudaDeviceSynchronize());



    // generate all depth vertex
    VertexNode *preVertexArray=NULL;
    nByte = 1ll * sizeof(VertexNode) * 8 * NodeArray_sz;
    CHECK(cudaMalloc((VertexNode**)&preVertexArray,nByte));
    CHECK(cudaMemset(preVertexArray,0,nByte));
    grid=dim3(32);
    block=dim3(32);
    initVertexOwner<<<grid,block>>>(NodeArray,0,NodeArray_sz,
                                    preVertexArray,
                                    DepthBuffer,CenterBuffer);
    getLastCudaError("initVertexOwner kernel launch");
    checkCudaErrors(cudaDeviceSynchronize());

    VertexNode *VertexArray=NULL;
//    nByte = 1ll * sizeof(VertexNode) * 8 * NodeArray_sz;
    CHECK(cudaMalloc((VertexNode**)&VertexArray,nByte));
    CHECK(cudaMemset(VertexArray,0,nByte));
    thrust::device_ptr<VertexNode> preVertexArray_ptr=thrust::device_pointer_cast<VertexNode>(preVertexArray);
    thrust::device_ptr<VertexNode> VertexArray_ptr=thrust::device_pointer_cast<VertexNode>(VertexArray);
    thrust::device_ptr<VertexNode> VertexArray_end=thrust::copy_if(preVertexArray_ptr,preVertexArray_ptr+8*NodeArray_sz,VertexArray_ptr,validVertex());
    checkCudaErrors(cudaDeviceSynchronize());

    cudaFree(preVertexArray);

    int VertexArray_sz=VertexArray_end-VertexArray_ptr;

    maintainVertexNodePointerNonAtomic<<<grid,block>>>(VertexArray,VertexArray_sz,
                                                       NodeArray,
                                                       DepthBuffer,CenterBuffer);
    getLastCudaError("maintainVertexNodePointerNonAtomic kernel launch");
    checkCudaErrors(cudaDeviceSynchronize());

//    OctNode *a=(OctNode *)malloc(sizeof(OctNode)*NodeArray_sz);
//    cudaMemcpy(a,NodeArray,sizeof(OctNode)*(BaseAddressArray[maxDepth_h]+NodeArrayCount_h[maxDepth_h]),cudaMemcpyDeviceToHost);
//    for(int j=maxDepth_h;j<=maxDepth_h;++j) {
//        int all=0;
//        for (int i = BaseAddressArray[j]; i < BaseAddressArray[j]+100; ++i) {
////            if(a[i].pnum==0) continue;
//            all+=a[i].dnum;
//            std::cout << i << " " <<std::bitset<32>(a[i].key) << " pidx:" << a[i].pidx << " pnum:" << a[i].pnum << " parent:"
//                      << a[i].parent << " didx:"<< a[i].didx << " dnum:" << a[i].dnum << std::endl;
//            for(int k=0;k<8;++k){
//                printf("children[%d]:%d ",k,a[i].children[k]);
//            }
//            puts("");
//            for(int k=0;k<27;++k){
//                printf("neigh[%d]:%d ",k,a[i].neighs[k]);
//            }
//            puts("");
//            for(int k=0;k<8;++k){
//                printf("vertices[%d]:%d ",k,a[i].vertices[k]);
//            }
//            puts("");
//        }
//        printf("allD:%d\n",all);
//        std::cout<<std::endl;
//    }

    double mid7=cpuSecond();
    printf("VertexArray_sz:%d\nGPU build VertexArray takes:%lfs\n",VertexArray_sz,mid7-mid6);

    // ----------------------------------------------------

    // generate the edge at maxDepth
    EdgeNode *preEdgeArray=NULL;
    nByte = 1ll * sizeof(EdgeNode) * 12 *NodeDNum;
    CHECK(cudaMalloc((EdgeNode**)&preEdgeArray,nByte));
    CHECK(cudaMemset(preEdgeArray,0,nByte));

    initEdgeArray<<<grid,block>>>(NodeArray,BaseAddressArray[maxDepth_h],NodeArray_sz,
                                  preEdgeArray,
                                  DepthBuffer,CenterBuffer);
    getLastCudaError("initEdgeArray kernel launch");
    checkCudaErrors(cudaDeviceSynchronize());

    EdgeNode *EdgeArray=NULL;
//    nByte = 1ll * sizeof(VertexNode) * 12 * NodeDNum;
    CHECK(cudaMalloc((EdgeNode**)&EdgeArray,nByte));
    CHECK(cudaMemset(EdgeArray,0,nByte));
    thrust::device_ptr<EdgeNode> preEdgeArray_ptr=thrust::device_pointer_cast<EdgeNode>(preEdgeArray);
    thrust::device_ptr<EdgeNode> EdgeArray_ptr=thrust::device_pointer_cast<EdgeNode>(EdgeArray);
    thrust::device_ptr<EdgeNode> EdgeArray_end=thrust::copy_if(preEdgeArray_ptr,preEdgeArray_ptr+12*NodeDNum,EdgeArray_ptr,validEdge());
    checkCudaErrors(cudaDeviceSynchronize());

    cudaFree(preEdgeArray);

    int EdgeArray_sz=EdgeArray_end-EdgeArray_ptr;

    maintainEdgeNodePointer<<<grid,block>>>(EdgeArray,EdgeArray_sz,
                                            NodeArray,
                                            DepthBuffer,CenterBuffer);
    getLastCudaError("maintainEdgeNodePointer kernel launch");
    checkCudaErrors(cudaDeviceSynchronize());

    double mid8=cpuSecond();
    printf("EdgeArray_sz:%d\nGPU build EdgeArray takes:%lfs\n",EdgeArray_sz,mid8-mid7);

    // ----------------------------------------------------


    // generate all depth face
    FaceNode *preFaceArray=NULL;
    nByte = 1ll * sizeof(FaceNode) * 6 * NodeArray_sz;
    CHECK(cudaMalloc((FaceNode**)&preFaceArray,nByte));
    CHECK(cudaMemset(preFaceArray,-1,nByte));

    initFaceArray<<<grid,block>>>(NodeArray,0,NodeArray_sz,preFaceArray,DepthBuffer,CenterBuffer);
    getLastCudaError("initFaceArray kernel launch");
    checkCudaErrors(cudaDeviceSynchronize());

    FaceNode *FaceArray = NULL;
//    nByte = 1ll * sizeof(FaceNode) * 6 * NodeArray_sz;
    CHECK(cudaMalloc((FaceNode**)&FaceArray,nByte));
    CHECK(cudaMemset(FaceArray,-1,nByte));
    thrust::device_ptr<FaceNode> preFaceArray_ptr=thrust::device_pointer_cast<FaceNode>(preFaceArray);
    thrust::device_ptr<FaceNode> FaceArray_ptr=thrust::device_pointer_cast<FaceNode>(FaceArray);
    thrust::device_ptr<FaceNode> FaceArray_end=thrust::copy_if(preFaceArray_ptr,preFaceArray_ptr+6*NodeArray_sz,FaceArray_ptr,validFace());
    checkCudaErrors(cudaDeviceSynchronize());

    int FaceArray_sz = FaceArray_end - FaceArray_ptr;

    cudaFree(preFaceArray);

    maintainFaceNodePointer<<<grid,block>>>(FaceArray,FaceArray_sz,
                                            NodeArray,
                                            DepthBuffer,CenterBuffer);
    getLastCudaError("maintainFaceNodePointer kernel launch");
    checkCudaErrors(cudaDeviceSynchronize());

    double mid_insert=cpuSecond();
    printf("FaceArray_sz:%d\nGPU build FaceArray takes:%lfs\n",FaceArray_sz,mid_insert-mid8);

    int *hasSurfaceIntersection=NULL;
    nByte = 1ll * sizeof(int) * FaceArray_sz;
    CHECK(cudaMalloc((int**)&hasSurfaceIntersection,nByte));
    CHECK(cudaMemset(hasSurfaceIntersection,0,nByte));


    // ----------------------------------------------------

    // Step 1: compute implicit function values for octree vertices
    float *vvalue = NULL;
    nByte = 1ll * sizeof(float) * VertexArray_sz;
    CHECK(cudaMalloc((float**)&vvalue,nByte));
    CHECK(cudaMemset(vvalue,0,nByte));

    int *vertexValueDebugCounters = NULL;
    CHECK(cudaMallocManaged((int**)&vertexValueDebugCounters,4 * sizeof(int)));
    CHECK(cudaMemset(vertexValueDebugCounters,0,4 * sizeof(int)));

    computeVertexImplicitFunctionValue<<<grid,block>>>(VertexArray,VertexArray_sz,
                                                       NodeArray,d_x,
                                                       EncodedNodeIdxInFunction,baseFunctions_d,
                                                       vvalue,isoValue,NodeArray_sz,
                                                       vertexValueDebugCounters);
    getLastCudaError("computeVertexImplicitFunctionValue kernel launch");
    checkCudaErrors(cudaDeviceSynchronize());
    if(vertexValueDebugCounters[0] || vertexValueDebugCounters[1] ||
       vertexValueDebugCounters[2] || vertexValueDebugCounters[3]){
        printf("DEBUG: vvalue guards bad_owner=%d bad_encode=%d bad_parent=%d bad_child=%d\n",
               vertexValueDebugCounters[0],
               vertexValueDebugCounters[1],
               vertexValueDebugCounters[2],
               vertexValueDebugCounters[3]);
    }
    AnalyzeDeviceArray("vvalue", vvalue, VertexArray_sz, options.clampFieldAbs, options.clampField);
    if(options.smoothFieldPasses > 0 && options.smoothFieldBlend > 0.0f){
        float *smoothedVvalue = NULL;
        nByte = 1ll * sizeof(float) * VertexArray_sz;
        CHECK(cudaMalloc((float**)&smoothedVvalue, nByte));
        for(int pass=0; pass<options.smoothFieldPasses; ++pass){
            smoothVertexImplicitFunctionValue<<<grid,block>>>(VertexArray,VertexArray_sz,
                                                              NodeArray,vvalue,smoothedVvalue,
                                                              options.smoothFieldBlend);
            getLastCudaError("smoothVertexImplicitFunctionValue kernel launch");
            checkCudaErrors(cudaDeviceSynchronize());
            CHECK(cudaMemcpy(vvalue, smoothedVvalue, sizeof(float) * VertexArray_sz, cudaMemcpyDeviceToDevice));
        }
        cudaFree(smoothedVvalue);
        AnalyzeDeviceArray("vvalue_smoothed", vvalue, VertexArray_sz, options.clampFieldAbs, false);
    }
    if(options.stabilizeFieldPasses > 0 && options.stabilizeFieldThreshold > 0.0f){
        float *stabilizedVvalue = NULL;
        nByte = 1ll * sizeof(float) * VertexArray_sz;
        CHECK(cudaMalloc((float**)&stabilizedVvalue, nByte));
        int *stabilizeDebugCounter = NULL;
        CHECK(cudaMallocManaged((int**)&stabilizeDebugCounter, sizeof(int)));
        for(int pass=0; pass<options.stabilizeFieldPasses; ++pass){
            CHECK(cudaMemset(stabilizeDebugCounter, 0, sizeof(int)));
            stabilizeVertexImplicitFunctionSign<<<grid,block>>>(VertexArray,VertexArray_sz,
                                                                NodeArray,NodeArray_sz,
                                                                vvalue,stabilizedVvalue,
                                                                options.stabilizeFieldThreshold,
                                                                options.stabilizeFieldConsensus,
                                                                stabilizeDebugCounter);
            getLastCudaError("stabilizeVertexImplicitFunctionSign kernel launch");
            checkCudaErrors(cudaDeviceSynchronize());
            printf("DEBUG: stabilize vvalue pass %d changed=%d threshold=%f consensus=%f\n",
                   pass,
                   stabilizeDebugCounter[0],
                   options.stabilizeFieldThreshold,
                   options.stabilizeFieldConsensus);
            CHECK(cudaMemcpy(vvalue, stabilizedVvalue, sizeof(float) * VertexArray_sz, cudaMemcpyDeviceToDevice));
        }
        cudaFree(stabilizeDebugCounter);
        cudaFree(stabilizedVvalue);
        AnalyzeDeviceArray("vvalue_stabilized", vvalue, VertexArray_sz, options.clampFieldAbs, false);
    }
    cudaFree(vertexValueDebugCounters);

    double mid9=cpuSecond();
    printf("Compute vertex implicit function value takes:%lfs\n",mid9-mid_insert);

    // Step 2: compute vertex number and address
    int *vexNums=NULL;
    nByte = 1ll * sizeof(int) * EdgeArray_sz;
    CHECK(cudaMalloc((int**)&vexNums,nByte));
    CHECK(cudaMemset(vexNums,0,nByte));

    generateVexNums<<<grid,block>>>(EdgeArray,EdgeArray_sz,
                                    NodeArray,vvalue,
                                    VertexArray_sz,
                                    vexNums);
    getLastCudaError("generateVexNums kernel launch");
    checkCudaErrors(cudaDeviceSynchronize());

    int *vexAddress=NULL;
//    nByte = 1ll * sizeof(int) * EdgeArray_sz;
    CHECK(cudaMalloc((int**)&vexAddress,nByte));
    CHECK(cudaMemset(vexAddress,0,nByte));

    thrust::device_ptr<int> vexNums_ptr=thrust::device_pointer_cast<int>(vexNums);
    thrust::device_ptr<int> vexAddress_ptr=thrust::device_pointer_cast<int>(vexAddress);

    thrust::exclusive_scan(vexNums_ptr,vexNums_ptr+EdgeArray_sz,vexAddress_ptr);
    checkCudaErrors(cudaDeviceSynchronize());

    double mid10=cpuSecond();
    printf("Compute vexAddress takes:%lfs\n",mid10-mid9);

    // Step 3: compute triangle number and address
    int *triNums=NULL;
    nByte = 1ll * sizeof(int) * NodeDNum;
    CHECK(cudaMalloc((int**)&triNums,nByte));
    CHECK(cudaMemset(triNums,0,nByte));

    int *cubeCatagory=NULL;
//    nByte = 1ll * sizeof(int) * NodeDNum;
    CHECK(cudaMalloc((int**)&cubeCatagory,nByte));
    CHECK(cudaMemset(cubeCatagory,0,nByte));

    generateTriNums<<<grid,block>>>(NodeArray,
                                    BaseAddressArray[maxDepth_h],NodeArray_sz,
                                    vvalue,
                                    VertexArray_sz,
                                    triNums,cubeCatagory);
    getLastCudaError("generateTriNums kernel launch");
    checkCudaErrors(cudaDeviceSynchronize());

    int *triAddress=NULL;
//    nByte = 1ll * sizeof(int) * NodeDNum;
    CHECK(cudaMalloc((int**)&triAddress,nByte));
    CHECK(cudaMemset(triAddress,0,nByte));

    thrust::device_ptr<int> triNums_ptr=thrust::device_pointer_cast<int>(triNums);
    thrust::device_ptr<int> triAddress_ptr=thrust::device_pointer_cast<int>(triAddress);

    thrust::exclusive_scan(triNums_ptr,triNums_ptr+NodeDNum,triAddress_ptr);
    checkCudaErrors(cudaDeviceSynchronize());

    double mid11=cpuSecond();
    printf("Compute triAddress takes:%lfs\n",mid11-mid10);


    // Step 4: generate vertices
    int lastVexAddr;
    int lastVexNums;
    CHECK(cudaMemcpy(&lastVexAddr,vexAddress+EdgeArray_sz-1,sizeof(int),cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(&lastVexNums,vexNums+EdgeArray_sz-1,sizeof(int),cudaMemcpyDeviceToHost));
    int allVexNums = lastVexAddr + lastVexNums;
    Point3D<float> *VertexBuffer=NULL;
    nByte = 1ll * sizeof(Point3D<float>) * allVexNums;
    CHECK(cudaMallocManaged((Point3D<float>**)&VertexBuffer,nByte));
//    CHECK(cudaMemset(VertexBuffer,0,nByte));

    EdgeNode * validEdgeArray = NULL;
    nByte = 1ll * sizeof(EdgeNode) * allVexNums;
    CHECK(cudaMalloc((EdgeNode**)&validEdgeArray,nByte));
    thrust::device_ptr<EdgeNode> validEdgeArray_ptr = thrust::device_pointer_cast<EdgeNode>(validEdgeArray);
    EdgeArray_ptr = thrust::device_pointer_cast<EdgeNode>(EdgeArray);
    thrust::device_ptr<EdgeNode> validEdgeArray_end = thrust::copy_if(EdgeArray_ptr,EdgeArray_ptr+EdgeArray_sz,vexNums_ptr,validEdgeArray_ptr,validVexNums());
    checkCudaErrors(cudaDeviceSynchronize());

    int validEdgeArray_sz = validEdgeArray_end - validEdgeArray_ptr;
    assert(allVexNums == validEdgeArray_sz);

    int *validVexAddress = NULL;
    nByte = 1ll * sizeof(int) * allVexNums;
    CHECK(cudaMalloc((int**)&validVexAddress,nByte));
    thrust::device_ptr<int> validVexAddress_ptr = thrust::device_pointer_cast<int>(validVexAddress);
    thrust::device_ptr<int> validVexAddress_end = thrust::copy_if(vexAddress_ptr,vexAddress_ptr + EdgeArray_sz, vexNums_ptr,validVexAddress_ptr,validVexNums());
    checkCudaErrors(cudaDeviceSynchronize());

    int validVexAddress_sz = validVexAddress_end - validVexAddress_ptr;
    assert(allVexNums == validVexAddress_sz);

    grid = dim3(std::max(1, std::min((allVexNums + int(block.x) - 1) / int(block.x), 1024)));
    generateIntersectionPoint<<<grid,block>>>(validEdgeArray,allVexNums,
                                              VertexArray,NodeArray,
                                              VertexArray_sz,
                                              validVexAddress,vvalue,
                                              VertexBuffer);
    getLastCudaError("generateIntersectionPoint kernel launch");
    checkCudaErrors(cudaDeviceSynchronize());

    grid = dim3(32);

    double mid12=cpuSecond();
    printf("Generate interpolate vertices takes:%lfs\n",mid12-mid11);

    // Step 5: generate triangles
    int lastTriAddr;
    int lastTriNums;
    CHECK(cudaMemcpy(&lastTriAddr,triAddress+NodeDNum-1,sizeof(int),cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(&lastTriNums,triNums+NodeDNum-1,sizeof(int),cudaMemcpyDeviceToHost));
    int allTriNums = lastTriAddr+lastTriNums;

    int *TriangleBuffer=NULL;
    nByte = 1ll * sizeof(int) * 3 * allTriNums;
    CHECK(cudaMallocManaged((int**)&TriangleBuffer,nByte));
//    CHECK(cudaMemset(TriangleBuffer,0,nByte));

    generateTrianglePos<<<grid,block>>>(NodeArray,BaseAddressArray[maxDepth_h],NodeArray_sz,
                                        triNums,cubeCatagory,
                                        EdgeArray_sz,vexAddress,
                                        triAddress,TriangleBuffer,
                                        FaceArray,FaceArray_sz,hasSurfaceIntersection);
    getLastCudaError("generateTrianglePos kernel launch");
    checkCudaErrors(cudaDeviceSynchronize());

    double mid13=cpuSecond();
    printf("Process Triangle indices takes:%lfs\n",mid13-mid12);


    CoredVectorMeshData mesh;

    insertTriangle(VertexBuffer,allVexNums,
                   TriangleBuffer,allTriNums,
                   mesh);

    if(options.noSubdivide){
        printf("Skipping subdivide path due to --no-subdivide\n");
        printf("DEBUG: total triangles so far: %d\n", mesh.triangleCount());
        FillSmallBoundaryLoops(mesh, options);
        int ply_ret = WriteMesh(options.outputPath.c_str(), mesh, center, scale);
        double endTime = cpuSecond();
        printf("The whole project takes %lfs (including I/O)\n",endTime-project_st);
        return ply_ret ? 0 : 1;
    }

    // ----------------------------------------------------

    // Validate NodeArray indices before launching the kernel to catch invalid entries early
    // NOTE: `NodeArray` is a device pointer — copy a small host-side chunk before inspecting.
    {
        int badCount = 0;
        int maxCheck = 10;
        int numToHost = BaseAddressArray[maxDepth_h];
        if(numToHost > 1000) numToHost = 1000; // cap copy size for speed/safety
        OctNode *NodeArray_h = (OctNode*)malloc(sizeof(OctNode) * numToHost);
        if(NodeArray_h){
            CHECK(cudaMemcpy(NodeArray_h, NodeArray, sizeof(OctNode) * numToHost, cudaMemcpyDeviceToHost));
            for(int ii=0; ii<numToHost && badCount < maxCheck; ++ii){
                OctNode n = NodeArray_h[ii];
                for(int v=0; v<8; ++v){
                    int vid = n.vertices[v];
                    if(vid <= 0){
                        printf("DEBUG: NodeArray[%d] has invalid vertex index %d\n", ii, vid);
                        ++badCount;
                        break;
                    }
                }
                for(int f=0; f<6 && badCount < maxCheck; ++f){
                    int fid = n.faces[f];
                    if(fid <= 0){
                        // faces may be 0 if uninitialized; print once
                        printf("DEBUG: NodeArray[%d] has face index %d\n", ii, fid);
                        ++badCount;
                        break;
                    }
                }
            }
            free(NodeArray_h);
        } else {
            printf("DEBUG: failed to allocate host buffer for NodeArray validation\n");
        }
        if(badCount>0) printf("DEBUG: Found %d suspicious NodeArray entries (checked up to %d)\n", badCount, numToHost);
    }

    ProcessLeafNodesAtOtherDepth<<<grid,block>>>(NodeArray,0,BaseAddressArray[maxDepth_h],
                                                 VertexArray, VertexArray_sz, vvalue,
                                                 FaceArray_sz,
                                                 hasSurfaceIntersection);
    getLastCudaError("ProcessLeafNodesAtOtherDepth kernel launch");
    checkCudaErrors(cudaDeviceSynchronize());

    cudaFree(VertexArray);
    cudaFree(EdgeArray);
    cudaFree(FaceArray);
    cudaFree(hasSurfaceIntersection);
//    cudaFree(vvalue);
    cudaFree(vexNums);
    cudaFree(vexAddress);
    cudaFree(triNums);
    cudaFree(cubeCatagory);
    cudaFree(triAddress);
    cudaFree(VertexBuffer);
    cudaFree(TriangleBuffer);
    cudaFree(validEdgeArray);
    cudaFree(validVexAddress);


    // ----------------------------------------------------


    OctNode *SubdivideNode=NULL;
    nByte = 1ll * sizeof(OctNode) * BaseAddressArray[maxDepth_h];
    CHECK(cudaMalloc((OctNode**)&SubdivideNode,nByte));
    CHECK(cudaMemset(SubdivideNode,0,nByte));
    thrust::device_ptr<OctNode> NodeArray_ptr=thrust::device_pointer_cast<OctNode>(NodeArray);
    thrust::device_ptr<OctNode> SubdivideNode_ptr=thrust::device_pointer_cast<OctNode>(SubdivideNode);
    thrust::device_ptr<OctNode> SubdivideNode_end=thrust::copy_if(NodeArray_ptr,NodeArray_ptr+BaseAddressArray[maxDepth_h],SubdivideNode_ptr,ifSubdivide());
    checkCudaErrors(cudaDeviceSynchronize());

    int SubdivideNum = SubdivideNode_end - SubdivideNode_ptr;

    printf("Starting processing the subdivide node\n");

    printf("SubdivideNum:%d\n",SubdivideNum);

    int *SubdivideDepthBuffer=NULL;
    nByte = 1ll * sizeof(int) * SubdivideNum;
    CHECK(cudaMalloc((int**)&SubdivideDepthBuffer,nByte));

    int *SubdivideDepthNum = NULL;
    nByte = 1ll * sizeof(int) * (maxDepth_h+1) * SubdivideNum;
    CHECK(cudaMalloc((int**)&SubdivideDepthNum,nByte));
    CHECK(cudaMemset(SubdivideDepthNum,0,nByte));

    precomputeSubdivideDepth<<<grid,block>>>(SubdivideNode,SubdivideNum,
                                             DepthBuffer,NodeArray_sz,
                                             SubdivideDepthBuffer,
                                             SubdivideDepthNum);
    getLastCudaError("precomputeSubdivideDepth kernel launch");
    checkCudaErrors(cudaDeviceSynchronize());

    int SubdivideDepthCount[maxDepth_h+1];

    int *SubdivideDepthNum_h = (int*)malloc(nByte);
    if(!SubdivideDepthNum_h){
        fprintf(stderr, "failed to allocate host buffer for SubdivideDepthNum\n");
        exit(EXIT_FAILURE);
    }
    CHECK(cudaMemcpy(SubdivideDepthNum_h, SubdivideDepthNum, nByte, cudaMemcpyDeviceToHost));
    for(int i=0;i<=maxDepth_h;++i){
        int sum = 0;
        int base = i * SubdivideNum;
        for(int j=0;j<SubdivideNum;++j) sum += SubdivideDepthNum_h[base + j];
        SubdivideDepthCount[i] = sum;
    }
    free(SubdivideDepthNum_h);

    cudaFree(SubdivideDepthNum);

    int SubdivideDepthAddress[maxDepth_h+1];
    SubdivideDepthAddress[0]=0;
    for(int i=1;i<=maxDepth_h;++i){
        SubdivideDepthAddress[i]=SubdivideDepthAddress[i-1]+SubdivideDepthCount[i-1];
    }

    int minSubdivideRootDepth;
    CHECK(cudaMemcpy(&minSubdivideRootDepth,SubdivideDepthBuffer,sizeof(int),cudaMemcpyDeviceToHost));
    int maxNodeNums = (qpow(8,(maxDepth_h-minSubdivideRootDepth+1) )-1 )/7;

    EasyOctNode *SubdivideArray=NULL;
    nByte = 1ll * sizeof(EasyOctNode) * maxNodeNums;
    CHECK(cudaMalloc((EasyOctNode**)&SubdivideArray,nByte));

    int *SubdivideArrayDepthBuffer=NULL;
    nByte = 1ll * sizeof(int) * maxNodeNums;
    CHECK(cudaMalloc((int**)&SubdivideArrayDepthBuffer,nByte));

    Point3D<float> *SubdivideArrayCenterBuffer=NULL;
    nByte = 1ll * sizeof(Point3D<float>) * maxNodeNums;
    CHECK(cudaMalloc((Point3D<float>**)&SubdivideArrayCenterBuffer,nByte));


    int finerDepth = 3;
    for(int i=0;i<SubdivideNum;++i){
//        int rootDepth = SubdivideDepthBuffer[i];
        int rootDepth;
        CHECK(cudaMemcpy(&rootDepth,SubdivideDepthBuffer+i,sizeof(int),cudaMemcpyDeviceToHost));
        if(rootDepth >= finerDepth){
            break;
        }
        int SubdivideArray_sz = (qpow(8,(maxDepth_h-rootDepth+1) )-1 )/7;
        int fixedDepthNodeNum[maxDepth+1]={0};
        int nowNodeNum=1;
        fixedDepthNodeNum[rootDepth-1]=0;
        for(int j=rootDepth;j<=maxDepth_h;++j){
            fixedDepthNodeNum[j]=nowNodeNum;
            nowNodeNum<<=3;
        }
        int fixedDepthNodeAddress[maxDepth+1]={0};
        fixedDepthNodeAddress[rootDepth-1]=0;
        for(int j=rootDepth;j<=maxDepth_h;++j){
            fixedDepthNodeAddress[j]=fixedDepthNodeAddress[j-1]+fixedDepthNodeNum[j-1];
//            printf("%d %d\n",fixedDepthNodeNum[j-1],fixedDepthNodeAddress[j]);
        }

        OctNode rootNode;
        CHECK(cudaMemcpy(&rootNode,&SubdivideNode[i],sizeof(OctNode),cudaMemcpyDeviceToHost));
        int rootId;
        rootId = rootNode.neighs[13];
        int rootParent;
        rootParent = rootNode.parent;
        int rootKey = rootNode.key;
        int rootSonKey =( rootKey >> (3 * (maxDepth-rootDepth)) ) & 7 ;

        nByte = 1ll * sizeof(EasyOctNode) * SubdivideArray_sz;
//        CHECK(cudaMalloc((EasyOctNode**)&SubdivideArray,nByte));
        CHECK(cudaMemset(SubdivideArray,0,nByte));

        CHECK(cudaMemcpy(&NodeArray[rootParent].children[rootSonKey],&NodeArray_sz,sizeof(int),cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(&SubdivideArray[0].parent,&rootParent,sizeof(int),cudaMemcpyHostToDevice));

//        int *SubdivideArrayDepthBuffer=NULL;
//        nByte = 1ll * sizeof(int) * SubdivideArray_sz;
//        CHECK(cudaMalloc((int**)&SubdivideArrayDepthBuffer,nByte));

//        Point3D<float> *SubdivideArrayCenterBuffer=NULL;
//        nByte = 1ll * sizeof(Point3D<float>) * SubdivideArray_sz;
//        CHECK(cudaMalloc((Point3D<float>**)&SubdivideArrayCenterBuffer,nByte));

        singleRebuildArray<<<grid,block>>>(NodeArray_sz,
                                           SubdivideNode,SubdivideDepthBuffer,i,
                                           SubdivideArray,SubdivideArray_sz,
                                           SubdivideArrayDepthBuffer,SubdivideArrayCenterBuffer);
        cudaDeviceSynchronize();


        for(int j=rootDepth;j<=maxDepth_h;++j) {
            computeRebuildNeighbor<<<grid, block>>>(SubdivideArray,fixedDepthNodeAddress[j],
                                             fixedDepthNodeAddress[j] + fixedDepthNodeNum[j],
                                             NodeArray,NodeArray_sz,
                                             j);
            cudaDeviceSynchronize();

        }

        // ----------------------------------------------------

        // preVertexArray
        VertexNode *SubdividePreVertexArray = NULL;
        nByte = 1ll * sizeof(VertexNode) * 8 * fixedDepthNodeNum[maxDepth_h];
        CHECK(cudaMalloc((VertexNode**)&SubdividePreVertexArray,nByte));
        CHECK(cudaMemset(SubdividePreVertexArray,0,nByte));

        initSubdivideVertexOwner<<<grid,block>>>(NodeArray_sz,
                                                 SubdivideArray,fixedDepthNodeAddress[maxDepth_h],SubdivideArray_sz,
                                                 SubdividePreVertexArray,
                                                 SubdivideArrayCenterBuffer);
        cudaDeviceSynchronize();


        VertexNode *SubdivideVertexArray = NULL;
//        nByte = 1ll * sizeof(VertexNode) * 8 * fixedDepthNodeNum[maxDepth_h];
        CHECK(cudaMalloc((VertexNode**)&SubdivideVertexArray,nByte));
        CHECK(cudaMemset(SubdivideVertexArray,0,nByte));
        thrust::device_ptr<VertexNode> SubdividePreVertexArray_ptr = thrust::device_pointer_cast<VertexNode>(SubdividePreVertexArray);
        thrust::device_ptr<VertexNode> SubdivideVertexArray_ptr = thrust::device_pointer_cast<VertexNode>(SubdivideVertexArray);
        thrust::device_ptr<VertexNode> SubdivideVertexArray_end = thrust::copy_if(SubdividePreVertexArray_ptr, SubdividePreVertexArray_ptr + 8 * fixedDepthNodeNum[maxDepth_h],SubdivideVertexArray_ptr,validVertex());
        cudaDeviceSynchronize();

        cudaFree(SubdividePreVertexArray);

        int SubdivideVertexArray_sz = SubdivideVertexArray_end - SubdivideVertexArray_ptr;

//        for(int j=0;j<10;++j){
//            printf("%d owner:%d\n",j,SubdivideVertexArray[j].ownerNodeIdx);
//        }

        maintainSubdivideVertexNodePointer<<<grid,block>>>(SubdivideVertexArray,SubdivideVertexArray_sz,
                                                           NodeArray_sz,
                                                           SubdivideArray,
                                                           CenterBuffer,
                                                           SubdivideArrayCenterBuffer);
        cudaDeviceSynchronize();



        // ----------------------------------------------------

        // preEdgeArray
        EdgeNode *SubdividePreEdgeArray = NULL;
        nByte = 1ll * sizeof(EdgeNode) * 12 * fixedDepthNodeNum[maxDepth_h];
        CHECK(cudaMalloc((EdgeNode**)&SubdividePreEdgeArray,nByte));
        CHECK(cudaMemset(SubdividePreEdgeArray,0,nByte));

        initSubdivideEdgeArray<<<grid,block>>>(SubdivideArray,fixedDepthNodeAddress[maxDepth_h],SubdivideArray_sz,
                                               NodeArray_sz,
                                               SubdividePreEdgeArray,
                                               SubdivideArrayCenterBuffer);
        cudaDeviceSynchronize();

        EdgeNode *SubdivideEdgeArray=NULL;
        CHECK(cudaMalloc((EdgeNode**)&SubdivideEdgeArray,nByte));
        CHECK(cudaMemset(SubdivideEdgeArray,0,nByte));

        thrust::device_ptr<EdgeNode> SubdividePreEdgeArray_ptr = thrust::device_pointer_cast<EdgeNode>(SubdividePreEdgeArray);
        thrust::device_ptr<EdgeNode> SubdivideEdgeArray_ptr = thrust::device_pointer_cast<EdgeNode>(SubdivideEdgeArray);
        thrust::device_ptr<EdgeNode> SubdivideEdgeArray_end = thrust::copy_if(SubdividePreEdgeArray_ptr,SubdividePreEdgeArray_ptr + 12 * fixedDepthNodeNum[maxDepth_h],SubdivideEdgeArray_ptr,validEdge());
        cudaDeviceSynchronize();

        cudaFree(SubdividePreEdgeArray);

        int SubdivideEdgeArray_sz = SubdivideEdgeArray_end - SubdivideEdgeArray_ptr;

        maintainSubdivideEdgeNodePointer<<<grid,block>>>(SubdivideEdgeArray,SubdivideEdgeArray_sz,
                                                         NodeArray_sz,
                                                         SubdivideArray,
                                                         CenterBuffer,
                                                         SubdivideArrayCenterBuffer);
        cudaDeviceSynchronize();

//        for(int j=0;j<15;++j){
//            printf("%d owner:%d\n",j,SubdivideEdgeArray[j].ownerNodeIdx);
//        }
//
//        for (int j = fixedDepthNodeAddress[maxDepth_h]; j < fixedDepthNodeAddress[maxDepth_h] + 10; ++j) {
//            std::cout << std::bitset<32>(SubdivideArray[j].key) << " parent:" << SubdivideArray[j].parent
//                      << std::endl;
//            for (int k = 0; k < 8; ++k) {
//                std::cout << "children[" << k << "]:" << SubdivideArray[j].children[k] << " ";
//            }
//            std::cout << std::endl;
//            for (int k = 0; k < 27; ++k) {
//                std::cout << "neigh:[" << k << "]:" << SubdivideArray[j].neighs[k] << " ";
//            }
//            std::cout << std::endl;
//            for(int k=0;k<8;++k){
//                std::cout << "vertices["<<k<<"]:"<<SubdivideArray[j].vertices[k]<<" ";
//            }
//            std::cout << std::endl;
//            for(int k=0;k<12;++k){
//                std::cout << "edges["<<k<<"]:"<<SubdivideArray[j].edges[k]<<" ";
//            }
//            std::cout << std::endl;
//        }

        // ----------------------------------------------------

        float *SubdivideVvalue = NULL;
        nByte = 1ll * sizeof(float) * SubdivideVertexArray_sz;
        CHECK(cudaMalloc((float**)&SubdivideVvalue,nByte));
        CHECK(cudaMemset(SubdivideVvalue,0,nByte));

        computeSubdivideVertexImplicitFunctionValue<<<grid,block>>>(SubdivideVertexArray,SubdivideVertexArray_sz,
                                                                    SubdivideArray,rootId,
                                                                    NodeArray,NodeArray_sz,
                                                                    d_x,EncodedNodeIdxInFunction,
                                                                    baseFunctions_d,
                                                                    SubdivideVvalue,isoValue);
        cudaDeviceSynchronize();

        int *SubdivideVexNums=NULL;
        nByte = 1ll * sizeof(int) * SubdivideEdgeArray_sz;
        CHECK(cudaMalloc((int**)&SubdivideVexNums,nByte));
        CHECK(cudaMemset(SubdivideVexNums,0,nByte));

        generateSubdivideVexNums<<<grid,block>>>(SubdivideEdgeArray,SubdivideEdgeArray_sz,
                                                 NodeArray_sz,
                                                 SubdivideArray,SubdivideVvalue,
                                                 SubdivideVexNums);
        cudaDeviceSynchronize();

        int *SubdivideVexAddress=NULL;
        nByte = 1ll * sizeof(int) *SubdivideEdgeArray_sz;
        CHECK(cudaMalloc((int**)&SubdivideVexAddress,nByte));
        CHECK(cudaMemset(SubdivideVexAddress,0,nByte));

        thrust::device_ptr<int> SubdivideVexNums_ptr = thrust::device_pointer_cast<int>(SubdivideVexNums);
        thrust::device_ptr<int> SubdivideVexAddress_ptr = thrust::device_pointer_cast<int>(SubdivideVexAddress);

        thrust::exclusive_scan(SubdivideVexNums_ptr,SubdivideVexNums_ptr + SubdivideEdgeArray_sz, SubdivideVexAddress_ptr);
        cudaDeviceSynchronize();

//        int SubdivideLastVexAddr = SubdivideVexAddress[SubdivideEdgeArray_sz-1];
//        int SubdivideLastVexNums = SubdivideVexNums[SubdivideEdgeArray_sz-1];
        int SubdivideLastVexAddr;
        int SubdivideLastVexNums;
        CHECK(cudaMemcpy(&SubdivideLastVexAddr,SubdivideVexAddress+SubdivideEdgeArray_sz-1,sizeof(int),cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(&SubdivideLastVexNums,SubdivideVexNums+SubdivideEdgeArray_sz-1,sizeof(int),cudaMemcpyDeviceToHost));

        int SubdivideAllVexNums = SubdivideLastVexAddr + SubdivideLastVexNums;

        if(SubdivideAllVexNums == 0){
            CHECK(cudaMemcpy(&NodeArray[rootParent].children[rootSonKey],&rootId,sizeof(int),cudaMemcpyHostToDevice));
            cudaFree(SubdivideVertexArray);
            cudaFree(SubdivideEdgeArray);
            cudaFree(SubdivideVvalue);
            cudaFree(SubdivideVexNums);
            cudaFree(SubdivideVexAddress);
            continue;
        }

        int *SubdivideTriNums=NULL;
        nByte = 1ll * sizeof(int) * fixedDepthNodeNum[maxDepth_h];
        CHECK(cudaMalloc((int**)&SubdivideTriNums,nByte));
        CHECK(cudaMemset(SubdivideTriNums,0,nByte));

        int *SubdivideCubeCatagory = NULL;
        nByte = 1ll * sizeof(int) * fixedDepthNodeNum[maxDepth_h];
        CHECK(cudaMalloc((int**)&SubdivideCubeCatagory,nByte));
        CHECK(cudaMemset(SubdivideCubeCatagory,0,nByte));

        generateTriNums<<<grid,block>>>(SubdivideArray,
                                        fixedDepthNodeAddress[maxDepth_h],SubdivideArray_sz,
                                        SubdivideVvalue,
                                        SubdivideVertexArray_sz,
                                        SubdivideTriNums,SubdivideCubeCatagory);
        cudaDeviceSynchronize();

        int *SubdivideTriAddress=NULL;
        nByte = 1ll * sizeof(int) * fixedDepthNodeNum[maxDepth_h];
        CHECK(cudaMalloc((int**)&SubdivideTriAddress,nByte));
        CHECK(cudaMemset(SubdivideTriAddress,0,nByte));

        thrust::device_ptr<int> SubdivideTriNums_ptr = thrust::device_pointer_cast<int>(SubdivideTriNums);
        thrust::device_ptr<int> SubdivideTriAddress_ptr = thrust::device_pointer_cast<int>(SubdivideTriAddress);

        thrust::exclusive_scan(SubdivideTriNums_ptr,SubdivideTriNums_ptr + fixedDepthNodeNum[maxDepth_h],SubdivideTriAddress_ptr);
        cudaDeviceSynchronize();

        Point3D<float> *SubdivideVertexBuffer = NULL;
        nByte = 1ll * sizeof(Point3D<float>) * SubdivideAllVexNums;
        CHECK(cudaMallocManaged((Point3D<float>**)&SubdivideVertexBuffer,nByte));

        EdgeNode * SubdivideValidEdgeArray = NULL;
        nByte = 1ll * sizeof(EdgeNode) * SubdivideAllVexNums;
        CHECK(cudaMalloc((EdgeNode**)&SubdivideValidEdgeArray,nByte));
        thrust::device_ptr<EdgeNode> SubdivideValidEdgeArray_ptr = thrust::device_pointer_cast<EdgeNode>(SubdivideValidEdgeArray);
        SubdivideEdgeArray_ptr = thrust::device_pointer_cast<EdgeNode>(SubdivideEdgeArray);
        thrust::device_ptr<EdgeNode> SubdivideValidEdgeArray_end = thrust::copy_if(SubdivideEdgeArray_ptr,SubdivideEdgeArray_ptr + SubdivideEdgeArray_sz,SubdivideVexNums_ptr,SubdivideValidEdgeArray_ptr,validVexNums());
        cudaDeviceSynchronize();

        int *SubdivideValidVexAddress = NULL;
        nByte = 1ll * sizeof(int) * SubdivideAllVexNums;
        CHECK(cudaMalloc((int**)&SubdivideValidVexAddress,nByte));
        thrust::device_ptr<int> SubdivideValidVexAddress_ptr = thrust::device_pointer_cast<int>(SubdivideValidVexAddress);
        thrust::device_ptr<int> SubdivideValidVexAddress_end = thrust::copy_if(SubdivideVexAddress_ptr,SubdivideVexAddress_ptr + SubdivideEdgeArray_sz,SubdivideVexNums_ptr,SubdivideValidVexAddress_ptr,validVexNums());
        cudaDeviceSynchronize();

//        grid = (std::min(SubdivideAllVexNums / 1024 , 32) ,SubdivideAllVexNums/32768);
        generateSubdivideIntersectionPoint<<<grid,block>>>(SubdivideValidEdgeArray,SubdivideAllVexNums,
                                                           SubdivideVertexArray,SubdivideArray,
                                                           NodeArray_sz,
                                                           SubdivideValidVexAddress,SubdivideVvalue,
                                                           SubdivideVertexBuffer);
        cudaDeviceSynchronize();

        cudaFree(SubdivideValidEdgeArray);
        cudaFree(SubdivideValidVexAddress);


//        int SubdivideLastTriAddr = SubdivideTriAddress[fixedDepthNodeNum[maxDepth_h]-1];
//        int SubdivideLastTriNums = SubdivideTriNums[fixedDepthNodeNum[maxDepth_h]-1];
        int SubdivideLastTriAddr;
        int SubdivideLastTriNums;
        CHECK(cudaMemcpy(&SubdivideLastTriAddr,SubdivideTriAddress+fixedDepthNodeNum[maxDepth_h]-1,sizeof(int),cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(&SubdivideLastTriNums,SubdivideTriNums+fixedDepthNodeNum[maxDepth_h]-1,sizeof(int),cudaMemcpyDeviceToHost));
        int SubdivideAllTriNums = SubdivideLastTriAddr + SubdivideLastTriNums;


        int *SubdivideTriangleBuffer=NULL;
        nByte = 1ll * sizeof(int) * 3 * SubdivideAllTriNums;
        CHECK(cudaMallocManaged((int**)&SubdivideTriangleBuffer,nByte));

        generateSubdivideTrianglePos<<<grid,block>>>(SubdivideArray,fixedDepthNodeAddress[maxDepth_h],SubdivideArray_sz,
                                                     SubdivideTriNums,SubdivideCubeCatagory,
                                                     SubdivideEdgeArray_sz,SubdivideVexAddress,
                                                     SubdivideTriAddress,SubdivideTriangleBuffer);
        cudaDeviceSynchronize();


        insertTriangle(SubdivideVertexBuffer,SubdivideAllVexNums,
                       SubdivideTriangleBuffer,SubdivideAllTriNums,
                       mesh);

//        printf("SubdivideAllVexNums:%d SubdivideAllTriNums:%d\n",SubdivideAllVexNums,SubdivideAllTriNums);



        CHECK(cudaMemcpy(&NodeArray[rootParent].children[rootSonKey],&rootId,sizeof(int),cudaMemcpyHostToDevice));
        cudaFree(SubdivideVertexArray);
        cudaFree(SubdivideEdgeArray);
        cudaFree(SubdivideVvalue);
        cudaFree(SubdivideVexNums);
        cudaFree(SubdivideVexAddress);
        cudaFree(SubdivideTriNums);
        cudaFree(SubdivideCubeCatagory);
        cudaFree(SubdivideTriAddress);
        cudaFree(SubdivideVertexBuffer);
        cudaFree(SubdivideTriangleBuffer);
    }

    cudaFree(SubdivideArray);
    cudaFree(SubdivideArrayCenterBuffer);
    cudaFree(SubdivideArrayDepthBuffer);

    double mid14 = cpuSecond();
    printf("GPU processing coarse subdivide nodes takes %lfs\n",mid14-mid13);

    for(int i = finerDepth;i<maxDepth_h;++i) {
        printf("Start the %d depth finer subdivide nodes processing\n",i);
        int *fixedDepthNums = NULL;
        int finerDepthStart = SubdivideDepthAddress[i];
        int finerSubdivideNum = SubdivideDepthCount[i];
        nByte = 1ll * sizeof(int) * finerSubdivideNum * maxDepth_h;
        CHECK(cudaMalloc((int **) &fixedDepthNums, nByte));
        CHECK(cudaMemset(fixedDepthNums, 0, nByte));

        initFixedDepthNums<<<grid, block>>>(SubdivideNode, finerDepthStart, finerDepthStart + finerSubdivideNum,
                                            SubdivideDepthBuffer,
                                            fixedDepthNums);
        getLastCudaError("initFixedDepthNums kernel launch");
        checkCudaErrors(cudaDeviceSynchronize());

        int fixedDepthNumsCount = finerSubdivideNum * maxDepth_h;
        int *fixedDepthNums_h = (int*)malloc(sizeof(int) * fixedDepthNumsCount);
        if(!fixedDepthNums_h){
            fprintf(stderr, "failed to allocate host buffer for fixedDepthNums\n");
            exit(EXIT_FAILURE);
        }
        CHECK(cudaMemcpy(fixedDepthNums_h, fixedDepthNums, sizeof(int) * fixedDepthNumsCount, cudaMemcpyDeviceToHost));
        int rebuildNums = 0;
        for(int idx=0; idx<fixedDepthNumsCount; ++idx) rebuildNums += fixedDepthNums_h[idx];

        int depthNodeCount[maxDepth_h + 1];
        depthNodeCount[0] = 0;
        for (int depth = 1; depth <= maxDepth_h; ++depth) {
            int sum = 0;
            int base = (depth - 1) * finerSubdivideNum;
            for(int idx=0; idx<finerSubdivideNum; ++idx) sum += fixedDepthNums_h[base + idx];
            depthNodeCount[depth] = sum;
        }

        int depthNodeAddress[maxDepth_h + 1];
        depthNodeAddress[0] = 0;
        for (int depth = 1; depth <= maxDepth_h; ++depth) {
            depthNodeAddress[depth] = depthNodeAddress[depth - 1] + depthNodeCount[depth - 1];
//            printf("%d %d %d\n", depth, depthNodeAddress[depth], depthNodeCount[depth]);
        }
//        printf("rebuildNums:%d\n", rebuildNums);

        int *depthNodeAddress_d = NULL;
        nByte = 1ll * sizeof(int) * (maxDepth_h + 1);
        CHECK(cudaMalloc((int **) &depthNodeAddress_d, nByte));
        CHECK(cudaMemcpy(depthNodeAddress_d, depthNodeAddress, nByte, cudaMemcpyHostToDevice));

        int *fixedDepthAddress = NULL;
        nByte = 1ll * sizeof(int) * finerSubdivideNum * maxDepth_h;
        CHECK(cudaMalloc((int **) &fixedDepthAddress, nByte));
        CHECK(cudaMemset(fixedDepthAddress, 0, nByte));
        int *fixedDepthAddress_h = (int*)malloc(nByte);
        if(!fixedDepthAddress_h){
            fprintf(stderr, "failed to allocate host buffer for fixedDepthAddress\n");
            exit(EXIT_FAILURE);
        }
        for (int depth = 1; depth <= maxDepth_h; ++depth) {
            int running = 0;
            int base = (depth - 1) * finerSubdivideNum;
            for(int idx=0; idx<finerSubdivideNum; ++idx){
                fixedDepthAddress_h[base + idx] = running;
                running += fixedDepthNums_h[base + idx];
            }
        }
        CHECK(cudaMemcpy(fixedDepthAddress, fixedDepthAddress_h, nByte, cudaMemcpyHostToDevice));
        free(fixedDepthAddress_h);
        free(fixedDepthNums_h);

        EasyOctNode *RebuildArray = NULL;
        long long nBytell = 1ll * sizeof(EasyOctNode) * rebuildNums;
        CHECK(cudaMalloc((EasyOctNode **) &RebuildArray, nBytell));
        CHECK(cudaMemset(RebuildArray, 0, nBytell));

        int *RebuildDepthBuffer = NULL;
        nBytell = 1ll * sizeof(int) * rebuildNums;
        CHECK(cudaMalloc((int **) &RebuildDepthBuffer, nBytell));

        Point3D<float> *RebuildCenterBuffer = NULL;
        nBytell = 1ll * sizeof(Point3D<float>) * rebuildNums;
        CHECK(cudaMalloc((Point3D<float> **) &RebuildCenterBuffer, nBytell));

        int *ReplaceNodeId = NULL;
        nBytell = 1ll * sizeof(int) * rebuildNums;
        CHECK(cudaMalloc((int **) &ReplaceNodeId, nBytell));

        int *IsRoot = NULL;
        nBytell = 1ll * sizeof(int) * rebuildNums;
        CHECK(cudaMalloc((int **) &IsRoot, nBytell));
        CHECK(cudaMemset(IsRoot, 0, nBytell));


        wholeRebuildArray<<<grid, block>>>(SubdivideNode, finerDepthStart, finerDepthStart + finerSubdivideNum,
                                           NodeArray, NodeArray_sz,
                                           SubdivideDepthBuffer,
                                           depthNodeAddress_d, fixedDepthAddress,
                                           RebuildArray,
                                           RebuildDepthBuffer, RebuildCenterBuffer,
                                           ReplaceNodeId, IsRoot);
        getLastCudaError("wholeRebuildArray kernel launch");
        checkCudaErrors(cudaDeviceSynchronize());


        for (int j = finerDepth; j <= maxDepth_h; ++j) {
            computeRebuildNeighbor<<<grid, block>>>(RebuildArray, depthNodeAddress[j],
                                                    depthNodeAddress[j] + depthNodeCount[j],
                                                    NodeArray, NodeArray_sz,
                                                    j);
            cudaDeviceSynchronize();

        }

        // preVertexArray
        VertexNode *RebuildPreVertexArray = NULL;
        nByte = 1ll * sizeof(VertexNode) * 8 * depthNodeCount[maxDepth_h];
        CHECK(cudaMalloc((VertexNode **) &RebuildPreVertexArray, nByte));
        CHECK(cudaMemset(RebuildPreVertexArray, 0, nByte));

        initSubdivideVertexOwner<<<grid, block>>>(NodeArray_sz,
                                                  RebuildArray, depthNodeAddress[maxDepth_h], rebuildNums,
                                                  RebuildPreVertexArray,
                                                  RebuildCenterBuffer);
        cudaDeviceSynchronize();

        VertexNode *RebuildVertexArray = NULL;
        CHECK(cudaMalloc((VertexNode **) &RebuildVertexArray, nByte));
        CHECK(cudaMemset(RebuildVertexArray, 0, nByte));
        thrust::device_ptr<VertexNode> RebuildPreVertexArray_ptr = thrust::device_pointer_cast<VertexNode>(
                RebuildPreVertexArray);
        thrust::device_ptr<VertexNode> RebuildVertexArray_ptr = thrust::device_pointer_cast<VertexNode>(
                RebuildVertexArray);
        thrust::device_ptr<VertexNode> RebuildVertexArray_end = thrust::copy_if(RebuildPreVertexArray_ptr,
                                                                                RebuildPreVertexArray_ptr +
                                                                                8 * depthNodeCount[maxDepth_h],
                                                                                RebuildVertexArray_ptr, validVertex());
        cudaDeviceSynchronize();

        cudaFree(RebuildPreVertexArray);

        int RebuildVertexArray_sz = RebuildVertexArray_end - RebuildVertexArray_ptr;

//        printf("RebuildVertexArray_sz:%d\n", RebuildVertexArray_sz);


        maintainSubdivideVertexNodePointer<<<grid, block>>>(RebuildVertexArray, RebuildVertexArray_sz,
                                                            NodeArray_sz,
                                                            RebuildArray,
                                                            CenterBuffer,
                                                            RebuildCenterBuffer);
        cudaDeviceSynchronize();

//    for (int t = depthNodeAddress[maxDepth_h]; t < depthNodeAddress[maxDepth_h]+10; ++t) {
//        std::cout << t<<std::endl;
//        std::cout << std::bitset<32>(RebuildArray[t].key) << " parent:" << RebuildArray[t].parent
//                  << std::endl;
//        for (int k = 0; k < 8; ++k) {
//            std::cout << "children[" << k << "]:" << RebuildArray[t].children[k] << " ";
//        }
//        std::cout << std::endl;
//        for (int k = 0; k < 27; ++k) {
//            std::cout << "neigh:[" << k << "]" << RebuildArray[t].neighs[k] << " ";
//        }
//        std::cout << std::endl;
//        for (int k = 0; k < 8; ++k) {
//            std::cout << "vertices:[" << k << "]" << RebuildArray[t].vertices[k] << " ";
//        }
//        std::cout << std::endl;
//    }


        // preEdgeArray
        EdgeNode *RebuildPreEdgeArray = NULL;
        nByte = 1ll * sizeof(EdgeNode) * 12 * depthNodeCount[maxDepth_h];
        CHECK(cudaMalloc((EdgeNode **) &RebuildPreEdgeArray, nByte));
        CHECK(cudaMemset(RebuildPreEdgeArray, 0, nByte));

        initSubdivideEdgeArray<<<grid, block>>>(RebuildArray, depthNodeAddress[maxDepth_h], rebuildNums,
                                                NodeArray_sz,
                                                RebuildPreEdgeArray,
                                                RebuildCenterBuffer);
        cudaDeviceSynchronize();

        EdgeNode *RebuildEdgeArray = NULL;
        CHECK(cudaMalloc((EdgeNode **) &RebuildEdgeArray, nByte));
        CHECK(cudaMemset(RebuildEdgeArray, 0, nByte));

        thrust::device_ptr<EdgeNode> RebuildPreEdgeArray_ptr = thrust::device_pointer_cast<EdgeNode>(
                RebuildPreEdgeArray);
        thrust::device_ptr<EdgeNode> RebuildEdgeArray_ptr = thrust::device_pointer_cast<EdgeNode>(RebuildEdgeArray);
        thrust::device_ptr<EdgeNode> RebuildEdgeArray_end = thrust::copy_if(RebuildPreEdgeArray_ptr,
                                                                            RebuildPreEdgeArray_ptr +
                                                                            12 * depthNodeCount[maxDepth_h],
                                                                            RebuildEdgeArray_ptr, validEdge());
        cudaDeviceSynchronize();

        cudaFree(RebuildPreEdgeArray);

        int RebuildEdgeArray_sz = RebuildEdgeArray_end - RebuildEdgeArray_ptr;


        maintainSubdivideEdgeNodePointer<<<grid, block>>>(RebuildEdgeArray, RebuildEdgeArray_sz,
                                                          NodeArray_sz,
                                                          RebuildArray,
                                                          CenterBuffer,
                                                          RebuildCenterBuffer);
        cudaDeviceSynchronize();


        float *RebuildVvalue = NULL;
        nByte = 1ll * sizeof(float) * RebuildVertexArray_sz;
        CHECK(cudaMalloc((float **) &RebuildVvalue, nByte));
        CHECK(cudaMemset(RebuildVvalue, 0, nByte));

        computeSubdivideVertexImplicitFunctionValue<<<grid, block>>>(RebuildVertexArray, RebuildVertexArray_sz,
                                                                     RebuildArray, ReplaceNodeId, IsRoot,
                                                                     NodeArray, NodeArray_sz,
                                                                     d_x, EncodedNodeIdxInFunction,
                                                                     baseFunctions_d,
                                                                     RebuildVvalue, isoValue);
        cudaDeviceSynchronize();

        cudaFree(ReplaceNodeId);
        cudaFree(IsRoot);

        int *RebuildVexNums = NULL;
        nByte = 1ll * sizeof(int) * RebuildEdgeArray_sz;
        CHECK(cudaMalloc((int **) &RebuildVexNums, nByte));
        CHECK(cudaMemset(RebuildVexNums, 0, nByte));

        generateSubdivideVexNums<<<grid, block>>>(RebuildEdgeArray, RebuildEdgeArray_sz,
                                                  NodeArray_sz,
                                                  RebuildArray, RebuildVvalue,
                                                  RebuildVexNums);
        cudaDeviceSynchronize();


        int *RebuildVexAddress = NULL;
        nByte = 1ll * sizeof(int) * RebuildEdgeArray_sz;
        CHECK(cudaMalloc((int **) &RebuildVexAddress, nByte));
        CHECK(cudaMemset(RebuildVexAddress, 0, nByte));

        thrust::device_ptr<int> RebuildVexNums_ptr = thrust::device_pointer_cast<int>(RebuildVexNums);
        thrust::device_ptr<int> RebuildVexAddress_ptr = thrust::device_pointer_cast<int>(RebuildVexAddress);

        thrust::exclusive_scan(RebuildVexNums_ptr, RebuildVexNums_ptr + RebuildEdgeArray_sz, RebuildVexAddress_ptr);
        cudaDeviceSynchronize();

        int RebuildLastVexAddr;
        int RebuildLastVexNums;
        CHECK(cudaMemcpy(&RebuildLastVexAddr, RebuildVexAddress + RebuildEdgeArray_sz - 1, sizeof(int),
                         cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(&RebuildLastVexNums, RebuildVexNums + RebuildEdgeArray_sz - 1, sizeof(int),
                         cudaMemcpyDeviceToHost));

        int RebuildAllVexNums = RebuildLastVexAddr + RebuildLastVexNums;

//        printf("RebuildAllVexNums:%d\n", RebuildAllVexNums);


        int *RebuildTriNums = NULL;
        nByte = 1ll * sizeof(int) * depthNodeCount[maxDepth_h];
        CHECK(cudaMalloc((int **) &RebuildTriNums, nByte));
        CHECK(cudaMemset(RebuildTriNums, 0, nByte));

        int *RebuildCubeCatagory = NULL;
        nByte = 1ll * sizeof(int) * depthNodeCount[maxDepth_h];
        CHECK(cudaMalloc((int **) &RebuildCubeCatagory, nByte));
        CHECK(cudaMemset(RebuildCubeCatagory, 0, nByte));

        generateTriNums<<<grid, block>>>(RebuildArray,
                                         depthNodeAddress[maxDepth_h], rebuildNums,
                                         RebuildVvalue,
                                         RebuildVertexArray_sz,
                                         RebuildTriNums, RebuildCubeCatagory);
        cudaDeviceSynchronize();

        int *RebuildTriAddress = NULL;
        nByte = 1ll * sizeof(int) * depthNodeCount[maxDepth_h];
        CHECK(cudaMalloc((int **) &RebuildTriAddress, nByte));
        CHECK(cudaMemset(RebuildTriAddress, 0, nByte));

        thrust::device_ptr<int> RebuildTriNums_ptr = thrust::device_pointer_cast<int>(RebuildTriNums);
        thrust::device_ptr<int> RebuildTriAddress_ptr = thrust::device_pointer_cast<int>(RebuildTriAddress);

        thrust::exclusive_scan(RebuildTriNums_ptr, RebuildTriNums_ptr + depthNodeCount[maxDepth_h],
                               RebuildTriAddress_ptr);
        cudaDeviceSynchronize();

        Point3D<float> *RebuildVertexBuffer = NULL;
        nByte = 1ll * sizeof(Point3D<float>) * RebuildAllVexNums;
        CHECK(cudaMallocManaged((Point3D<float> **) &RebuildVertexBuffer, nByte));


        EdgeNode *RebuildValidEdgeArray = NULL;
        nByte = 1ll * sizeof(EdgeNode) * RebuildAllVexNums;
        CHECK(cudaMalloc((EdgeNode **) &RebuildValidEdgeArray, nByte));
        thrust::device_ptr<EdgeNode> RebuildValidEdgeArray_ptr = thrust::device_pointer_cast<EdgeNode>(
                RebuildValidEdgeArray);
        RebuildEdgeArray_ptr = thrust::device_pointer_cast<EdgeNode>(RebuildEdgeArray);
        thrust::device_ptr<EdgeNode> RebuildValidEdgeArray_end = thrust::copy_if(RebuildEdgeArray_ptr,
                                                                                 RebuildEdgeArray_ptr +
                                                                                 RebuildEdgeArray_sz,
                                                                                 RebuildVexNums_ptr,
                                                                                 RebuildValidEdgeArray_ptr,
                                                                                 validVexNums());
        cudaDeviceSynchronize();

        int *RebuildValidVexAddress = NULL;
        nByte = 1ll * sizeof(int) * RebuildAllVexNums;
        CHECK(cudaMalloc((int **) &RebuildValidVexAddress, nByte));
        thrust::device_ptr<int> RebuildValidVexAddress_ptr = thrust::device_pointer_cast<int>(RebuildValidVexAddress);
        thrust::device_ptr<int> RebuildValidVexAddress_end = thrust::copy_if(RebuildVexAddress_ptr,
                                                                             RebuildVexAddress_ptr +
                                                                             RebuildEdgeArray_sz, RebuildVexNums_ptr,
                                                                             RebuildValidVexAddress_ptr,
                                                                             validVexNums());
        cudaDeviceSynchronize();

        generateSubdivideIntersectionPoint<<<grid, block>>>(RebuildValidEdgeArray, RebuildAllVexNums,
                                                            RebuildVertexArray, RebuildArray,
                                                            NodeArray_sz,
                                                            RebuildValidVexAddress, RebuildVvalue,
                                                            RebuildVertexBuffer);
        cudaDeviceSynchronize();

        cudaFree(RebuildValidEdgeArray);
        cudaFree(RebuildValidVexAddress);
        cudaFree(RebuildVvalue);


        int RebuildLastTriAddr;
        int RebuildLastTriNums;
//        RebuildLastTriAddr = RebuildTriAddress[depthNodeCount[maxDepth_h] - 1];
//        RebuildLastTriNums = RebuildTriNums[depthNodeCount[maxDepth_h] - 1];
        CHECK(cudaMemcpy(&RebuildLastTriAddr,RebuildTriAddress+depthNodeCount[maxDepth_h]-1,sizeof(int),cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(&RebuildLastTriNums,RebuildTriNums+depthNodeCount[maxDepth_h]-1,sizeof(int),cudaMemcpyDeviceToHost));
        int RebuildAllTriNums = RebuildLastTriAddr + RebuildLastTriNums;

//        printf("RebuildAllTriNums:%d\n", RebuildAllTriNums);

        cudaFree(RebuildVexNums);

        int *RebuildTriangleBuffer = NULL;
        nByte = 1ll * sizeof(int) * 3 * RebuildAllTriNums;
        CHECK(cudaMallocManaged((int **) &RebuildTriangleBuffer, nByte));

        generateSubdivideTrianglePos<<<grid, block>>>(RebuildArray, depthNodeAddress[maxDepth_h], rebuildNums,
                                                      RebuildTriNums, RebuildCubeCatagory,
                                                      RebuildEdgeArray_sz,RebuildVexAddress,
                                                      RebuildTriAddress, RebuildTriangleBuffer);
        cudaDeviceSynchronize();

        insertTriangle(RebuildVertexBuffer, RebuildAllVexNums,
                       RebuildTriangleBuffer, RebuildAllTriNums,
                       mesh);

        cudaFree(fixedDepthNums);
        cudaFree(depthNodeAddress_d);
        cudaFree(fixedDepthAddress);
        cudaFree(RebuildArray);
        cudaFree(RebuildDepthBuffer);
        cudaFree(RebuildCenterBuffer);
        cudaFree(RebuildVertexArray);
        cudaFree(RebuildEdgeArray);
        cudaFree(RebuildVexAddress);
        cudaFree(RebuildTriNums);
        cudaFree(RebuildCubeCatagory);
        cudaFree(RebuildTriAddress);
        cudaFree(RebuildVertexBuffer);
        cudaFree(RebuildTriangleBuffer);
    }

    double mid15 = cpuSecond();
    printf("GPU processing finer subdivide nodes takes %lfs\n",mid15-mid14);

    // Print number of triangles created so far
    printf("DEBUG: total triangles so far: %d\n", mesh.triangleCount());
    FillSmallBoundaryLoops(mesh, options);

    int ply_ret = WriteMesh(options.outputPath.c_str(), mesh, center, scale);

    double mid16 = cpuSecond();
    printf("Output ply files takes %lfs\n",mid16-mid15);

    printf("The whole project takes %lfs (including I/O)\n",mid16-project_st);

}
