// Muse-Glimmer-1.5-30B-INT4 persistent K3 decode module (K3 core + ops_muse_glimmer.h, zero ggml headers).
// T = 1 decode by default; kernels/objects.tsv builds dec_muse_glimmer_ver (-DK3_MG_VER) for T = 1..16 verify.
#define K3_OWN
#define K3_XWARM 0
#define K3_NO_G128
#define K3_OPAQUE_TID
#ifndef K3_PER_WGP
#define K3_PER_WGP 5
#endif
#define K3_EXTRA_OPS_HEADER "ops_muse_glimmer.h"
#include "dec_core.hip"
