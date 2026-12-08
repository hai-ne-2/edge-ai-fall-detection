// Dataset-free smoke test of the same preprocessing and C runtime used by ESP32_10.
#include "edge_pipeline.h"
#include "golden_features.h"
#include "fall_rf_runtime.h"
#include <fstream>
#include <iterator>
#include <vector>
#include <cstdio>
int main(int argc, char** argv) {
    if (argc != 2) return 2;
    std::ifstream in(argv[1], std::ios::binary);
    std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(in)), {});
    FallRFModel model{};
    if (fall_rf_init(&model, bytes.data(), bytes.size()) != 0) return 3;
    edge::Ring ring; float x[edge::N][edge::C], f[edge::F]; int w=0;
    double max_error=0;
    for(int i=0;i<300;i++) {
        float p[6], z[6]; edge::testPhysical(i,p); edge::normalize(p,z);
        if (!ring.push(z)) continue;
        if(w>=2 || i!=199+100*w) return 4;
        ring.snapshot(x); if(!edge::features(x,f)) return 5;
        for(int j=0;j<34;j++) {
            double e=fabs(double(f[j])-GOLDEN[w][j]);
            if(e>max_error) max_error=e;
            if(e>1e-6+2e-6*fabs(GOLDEN[w][j])) return 6;
        }
        double score=fall_rf_score(&model,f,34);
        if(!isfinite(score) || fabs(score-0.15022870225542742)>1e-12) return 7;
        std::printf("window=%d score=%.17g label=%d\n",w,score,int(score>=model.threshold));
        ++w;
    }
    std::printf("windows=%d max_feature_error=%.9g\n",w,max_error);
    return w==2?0:8;
}
