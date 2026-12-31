/*
 * tiny_koharu.h - Public C API for the tiny-koharu zero-dependency inference engine.
 *
 * Input:  packed RGB uint8 buffer of size (img_size * img_size * 3)
 * Output: NSFW score in [0.0f, 1.0f], or negative value on invalid input/model.
 */

#ifndef TINY_KOHARU_H
#define TINY_KOHARU_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Score a single RGB uint8 image using an external .tkh2 model buffer (single-threaded global workspace). */
float tkh_score_with_model(
    const uint8_t *rgb_u8,
    int img_size,
    const uint8_t *model_data,
    int model_len
);

/* Pointer to the static internal RGB input buffer (useful for Wasm callers). */
uint8_t *tkh_get_input_buffer(void);

#ifdef TKH_EMBED_MODEL
/* Score the image currently written into tkh_get_input_buffer() using the embedded model. */
float tkh_score(int img_size);
int tkh_get_model_size(void);
#endif

#if !defined(__wasm__)
/* Thread-safe workspace & batch API for native multi-threaded inference. */
void *tkh_ws_create(void);
void tkh_ws_free(void *ws);
void tkh_score_batch_ws(
    void *ws,
    const uint8_t *rgb_batch,
    int count,
    int img_size,
    const uint8_t *model_data,
    int model_len,
    float *out_scores
);
#endif

#ifdef __cplusplus
}
#endif

#endif /* TINY_KOHARU_H */
