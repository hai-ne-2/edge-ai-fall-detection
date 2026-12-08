#ifndef FALL_RF_RUNTIME_H
#define FALL_RF_RUNTIME_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    const uint8_t *blob;
    size_t length;
    uint32_t tree_count;
    uint32_t feature_count;
    uint32_t node_count;
    uint32_t leaf_count;
    uint64_t roots_offset, nodes_offset, leaves_offset;
    double threshold;
} FallRFModel;

/* 0 = hop le. Caller phai giu blob con song trong suot thoi gian su dung model. */
int fall_rf_init(FallRFModel *out, const uint8_t *blob, size_t bytes);
/* Gia tri NAN neu model hay features sai. Feature dau vao phai co dung 34 float32. */
double fall_rf_score(const FallRFModel *model, const float *features, size_t count);
int fall_rf_label(const FallRFModel *model, const float *features, size_t count);

#ifdef __cplusplus
}
#endif
#endif
