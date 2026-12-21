// HGRNBit (MMfreeLM-2.7B) persistent K3 decode module: K3 core with ops_hgrn_bit.h only, no ggml headers.
#define K3_OWN
#define K3_XWARM 0
#define K3_NO_G128
#define K3_OPAQUE_TID
#ifndef K3_PER_WGP
#define K3_PER_WGP 6
#endif
#define K3_EXTRA_OPS_HEADER "ops_hgrn_bit.h"
#include "dec_core.hip"
