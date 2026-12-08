#include "fall_rf_runtime.h"
#include <float.h>
#include <limits.h>
#include <math.h>
#include <string.h>

/* Parser FALLRF-v1. Khong dereference struct truc tiep: node tren dia chi le (20 byte). */
static uint32_t get32(const uint8_t *p) {
    return ((uint32_t)p[0]) | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static uint64_t get64(const uint8_t *p) {
    return (uint64_t)get32(p) | ((uint64_t)get32(p + 4) << 32);
}
static int32_t geti32(const uint8_t *p) {
    uint32_t u = get32(p);
    int32_t s;
    memcpy(&s, &u, sizeof s); /* 2's complement CPU */
    return s;
}
static double getf64(const uint8_t *p) {
    uint64_t bits = get64(p);
    double value;
    memcpy(&value, &bits, sizeof value);
    return value;
}
static int valid_child(int32_t idx, uint32_t node_count, uint32_t leaf_count) {
    if (idx >= 0) return (uint32_t)idx < node_count;
    return (uint32_t)(-(int64_t)idx - 1) < leaf_count;
}

int fall_rf_init(FallRFModel *out, const uint8_t *blob, size_t bytes) {
    static const uint8_t magic[8] = { 'F', 'A', 'L', 'L', 'R', 'F', '1', 0 };
    if (out == NULL || blob == NULL || bytes < 128 || sizeof(float) != 4 || sizeof(double) != 8 || CHAR_BIT != 8)
        return -1;
    memset(out, 0, sizeof(*out));
    if (memcmp(blob, magic, 8) != 0 || get32(blob + 8) != 1 || get32(blob + 12) != 128)
        return -2;
    uint32_t trees = get32(blob + 16), features = get32(blob + 20);
    uint32_t nodes = get32(blob + 24), leaves = get32(blob + 28);
    uint64_t roots_off = get64(blob + 32), nodes_off = get64(blob + 40);
    uint64_t leaves_off = get64(blob + 48), total = get64(blob + 56);
    double threshold = getf64(blob + 64);
    if (trees != 150 || features != 34 || nodes == 0 || leaves == 0 ||
        nodes > INT32_MAX || leaves > INT32_MAX ||
        !isfinite(threshold) || threshold < 0.0 || threshold > 1.0 ||
        roots_off != 128 ||
        nodes_off != roots_off + (uint64_t)trees * 4 ||
        leaves_off != nodes_off + (uint64_t)nodes * 20 ||
        total != leaves_off + (uint64_t)leaves * 8 ||
        total != (uint64_t)bytes)
        return -3;
    for (uint32_t i = 0; i < trees; ++i) {
        int32_t root = geti32(blob + roots_off + (uint64_t)i * 4);
        if (!valid_child(root, nodes, leaves)) return -4;
    }
    for (uint32_t i = 0; i < nodes; ++i) {
        const uint8_t *p = blob + nodes_off + (uint64_t)i * 20;
        if (!valid_child(geti32(p), nodes, leaves) ||
            !valid_child(geti32(p + 4), nodes, leaves) ||
            get32(p + 8) >= features || !isfinite(getf64(p + 12))) return -5;
    }
    for (uint32_t i = 0; i < leaves; ++i) {
        double v = getf64(blob + leaves_off + (uint64_t)i * 8);
        if (!isfinite(v) || v < 0.0 || v > 1.0) return -6;
    }
    out->blob = blob;
    out->length = bytes;
    out->tree_count = trees;
    out->feature_count = features;
    out->node_count = nodes;
    out->leaf_count = leaves;
    out->roots_offset = roots_off;
    out->nodes_offset = nodes_off;
    out->leaves_offset = leaves_off;
    out->threshold = threshold;
    return 0;
}

double fall_rf_score(const FallRFModel *m, const float *x, size_t count) {
    if (!m || !m->blob || !x || count != m->feature_count) return NAN;
    for (uint32_t j = 0; j < m->feature_count; j++) if (!isfinite(x[j])) return NAN;
    double total = 0.0;
    for (uint32_t t = 0; t < m->tree_count; ++t) {
        int32_t node = geti32(m->blob + m->roots_offset + (uint64_t)t * 4);
        uint32_t steps = 0;
        while (node >= 0) {
            if ((uint32_t)node >= m->node_count || ++steps > m->node_count) return NAN;
            const uint8_t *p = m->blob + m->nodes_offset + (uint64_t)node * 20;
            int32_t feature = (int32_t)get32(p + 8);
            double cut = getf64(p + 12);
            node = (double)x[feature] <= cut ? geti32(p) : geti32(p + 4);
        }
        uint32_t leaf = (uint32_t)(-(int64_t)node - 1);
        if (leaf >= m->leaf_count) return NAN;
        total += getf64(m->blob + m->leaves_offset + (uint64_t)leaf * 8);
    }
    return total / (double)m->tree_count;
}

int fall_rf_label(const FallRFModel *m, const float *features, size_t count) {
    double score = fall_rf_score(m, features, count);
    if (!isfinite(score)) return -1;
    return score >= m->threshold ? 1 : 0;
}
