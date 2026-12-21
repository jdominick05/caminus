// Muse-Glimmer-1.5-30B-INT4 official DFlash-2 speculative drafter persistent K3 module
// (K3 core + ops_mg_dflash.h + quant_fq4.h, zero ggml headers). Supports T = 1..16.
#define K3_OWN
#define K3_XWARM 0
#define K3_NO_G128
#define K3_OPAQUE_TID
#ifndef K3_PER_WGP
#define K3_PER_WGP 5
#endif
#define K3_EXTRA_OPS_HEADER "ops_mg_dflash.h"
#include "dec_core.hip"
