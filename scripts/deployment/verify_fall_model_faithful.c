/* Đọc 34 feature float32 từ stdin và kiểm tra model C faithful trên Ubuntu.
 * Mặc định in score FALL,label; --leaves in 150 leaf index để đối chiếu cây.
 */
#define _POSIX_C_SOURCE 199309L

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

#include "fall_model_faithful.h"

static const double locked_threshold = 0.3224545942621212;

static double elapsed_seconds(struct timespec start, struct timespec end)
{
    return (double)(end.tv_sec - start.tv_sec)
        + (double)(end.tv_nsec - start.tv_nsec) / 1000000000.0;
}

int main(int argc, char **argv)
{
    int show_leaves = argc == 2 && strcmp(argv[1], "--leaves") == 0;
    if (argc > 1 && !show_leaves) {
        fputs("Chỉ chấp nhận tùy chọn --leaves\n", stderr);
        return 1;
    }

    float features[FALL_MODEL_FEATURE_COUNT];
    double model_seconds = 0.0;
    unsigned long windows = 0;

    for (;;) {
        int first = scanf("%f", &features[0]);
        if (first == EOF) break;
        if (first != 1 || !isfinite(features[0])) {
            fputs("Feature đầu tiên không hợp lệ\n", stderr);
            return 1;
        }
        for (int i = 1; i < FALL_MODEL_FEATURE_COUNT; i++) {
            if (scanf("%f", &features[i]) != 1 || !isfinite(features[i])) {
                fprintf(stderr, "Window %lu thiếu feature %d\n", windows, i);
                return 1;
            }
        }

        if (show_leaves) {
            int32_t leaves[FALL_MODEL_TREE_COUNT];
            if (fall_model_leaf_indices(features, FALL_MODEL_FEATURE_COUNT, leaves) != 0) {
                fputs("Không đọc được leaf indices\n", stderr);
                return 1;
            }
            for (int i = 0; i < FALL_MODEL_TREE_COUNT; i++) {
                printf("%d%c", leaves[i], i + 1 == FALL_MODEL_TREE_COUNT ? '\n' : ',');
            }
        } else {
            struct timespec start, end;
            if (clock_gettime(CLOCK_MONOTONIC, &start) != 0) return 1;
            double score = fall_model_predict_proba(features, FALL_MODEL_FEATURE_COUNT);
            if (clock_gettime(CLOCK_MONOTONIC, &end) != 0) return 1;
            if (!isfinite(score) || score < 0.0 || score > 1.0) {
                fprintf(stderr, "Window %lu có score không hợp lệ\n", windows);
                return 1;
            }
            model_seconds += elapsed_seconds(start, end);
            printf("%.17g,%d\n", score, score >= locked_threshold ? 1 : 0);
        }
        windows++;
    }

    fprintf(stderr, "model_only_seconds=%.9f;windows=%lu\n", model_seconds, windows);
    return 0;
}
