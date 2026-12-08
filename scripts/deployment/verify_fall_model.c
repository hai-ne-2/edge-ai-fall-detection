/* Bộ đọc 34 đặc trưng để đối chiếu RF đã export trên Ubuntu.
 * Mỗi dòng stdin có 34 số float theo đúng FEATURE_NAMES; stdout là score,label.
 */
#define _POSIX_C_SOURCE 199309L

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <time.h>

#include "fall_model.h"

enum { FEATURE_COUNT = 34, CLASS_COUNT = 2 };
static const double LOCKED_THRESHOLD = 0.3224545942621212;

static double seconds_between(struct timespec start, struct timespec end)
{
    return (double)(end.tv_sec - start.tv_sec)
        + (double)(end.tv_nsec - start.tv_nsec) / 1000000000.0;
}

int main(void)
{
    float features[FEATURE_COUNT];
    float probabilities[CLASS_COUNT];
    struct timespec start, end;
    double inference_seconds = 0.0;
    unsigned long windows = 0;

    for (;;) {
        int first = scanf("%f", &features[0]);
        if (first == EOF) {
            break;
        }
        if (first != 1 || !isfinite(features[0])) {
            fputs("Đặc trưng đầu tiên không hợp lệ\n", stderr);
            return 1;
        }
        for (int i = 1; i < FEATURE_COUNT; i++) {
            if (scanf("%f", &features[i]) != 1 || !isfinite(features[i])) {
                fprintf(stderr, "Window %lu thiếu đặc trưng %d\n", windows, i);
                return 1;
            }
        }

        if (clock_gettime(CLOCK_MONOTONIC, &start) != 0) {
            fputs("Không đọc được đồng hồ bắt đầu\n", stderr);
            return 1;
        }
        /* Hàm này do emlearn sinh ra; classes_=[0,1] nên out[1] là FALL. */
        int status = fall_model_predict_proba(
            features, FEATURE_COUNT, probabilities, CLASS_COUNT
        );
        if (clock_gettime(CLOCK_MONOTONIC, &end) != 0) {
            fputs("Không đọc được đồng hồ kết thúc\n", stderr);
            return 1;
        }
        if (status != 0 || !isfinite(probabilities[1])) {
            fprintf(stderr, "Window %lu: predict_proba thất bại\n", windows);
            return 1;
        }
        inference_seconds += seconds_between(start, end);
        int label = (double)probabilities[1] >= LOCKED_THRESHOLD ? 1 : 0;
        printf("%.17g,%d\n", (double)probabilities[1], label);
        windows++;
    }

    fprintf(stderr, "model_only_seconds=%.9f;windows=%lu\n", inference_seconds, windows);
    return 0;
}
