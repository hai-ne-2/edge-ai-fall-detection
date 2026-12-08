/* Doc model FALLRF-v1 va in "score,label" cho moi dong 34 feature float32. */
#include "fall_rf_runtime.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) {
    if (argc != 2) { fprintf(stderr, "Usage: %s path/to/fall_rf_v1.bin < features.txt\n", argv[0]); return 2; }
    FILE *stream = fopen(argv[1], "rb");
    if (!stream) { perror("fopen"); return 2; }
    if (fseek(stream, 0, SEEK_END) != 0) return 2;
    long size = ftell(stream);
    if (size < 128 || size > 32 * 1024 * 1024 || fseek(stream, 0, SEEK_SET) != 0) return 2;
    uint8_t *buffer = (uint8_t*)malloc((size_t)size);
    if (!buffer) return 2;
    if (fread(buffer, 1, (size_t)size, stream) != (size_t)size) return 2;
    fclose(stream);

    FallRFModel model;
    int status = fall_rf_init(&model, buffer, (size_t)size);
    if (status != 0) { fprintf(stderr, "Invalid model: code %d\n", status); free(buffer); return 2; }
    float x[34];
    unsigned long n = 0;
    while (1) {
        int first = scanf("%f", &x[0]);
        if (first == EOF) break;
        if (first != 1) return 3;
        for (int j = 1; j < 34; j++) if (scanf("%f", &x[j]) != 1) return 3;
        double score = fall_rf_score(&model, x, 34);
        if (!isfinite(score) || score < 0.0 || score > 1.0) return 4;
        printf("%.17g,%d\n", score, score >= model.threshold ? 1 : 0);
        n++;
    }
    fprintf(stderr, "windows=%lu\n", n);
    free(buffer);
    return 0;
}
