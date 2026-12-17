// Host build of csrc/flash_attn/src/utils.h, run under AddressSanitizer by
// test_convert_type_lifetime.py. The tensors returned by convert_type and
// convert_type_relu must own their storage: viewing a local array of the callee
// is a use-after-scope, even when current nvcc happens to generate working code.
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
// Device-only intrinsics named by non-template CUTLASS code; declared, never called.
int __dp4a(unsigned, unsigned, int);
unsigned __byte_perm(unsigned, unsigned, unsigned);
__half2 __hfma2(__half2, __half2, __half2);
#include <cute/tensor.hpp>
#include <cutlass/array.h>
#include <cutlass/cutlass.h>
#include <cutlass/numeric_conversion.h>
#include <cutlass/numeric_types.h>
using std::max;
using namespace cute;

// Select the SM80+ branch of convert_type_relu. Its PTX assembles to nothing:
// only the lifetime of that result is checked, its values are meaningless.
asm(".macro cvt.rn.relu.f16x2.f32 d, a, b\n.endm\n"
    ".macro cvt.rn.relu.bf16x2.f32 d, a, b\n.endm\n");
#define __CUDA_ARCH__ 800
#include "utils.h"

static int check_convert_type() {
    auto src = make_tensor<cutlass::half_t>(make_layout(Shape<_4, _4>{}));
    for (int i = 0; i < 16; ++i) src(i) = cutlass::half_t(i + 0.5f);
    auto out = FLASH_NAMESPACE::convert_type<float>(src);
    for (int i = 0; i < 16; ++i) {
        if (out(i) != i + 0.5f) {
            std::printf("wrong value at %d\n", i);
            return 1;
        }
    }
    return 0;
}

static int check_convert_type_relu() {
    auto src = make_tensor<float>(make_layout(Shape<_4, _4>{}));
    for (int i = 0; i < 16; ++i) src(i) = i + 0.5f;
    auto out = FLASH_NAMESPACE::convert_type_relu<cutlass::half_t>(src);
    volatile uint16_t sink = 0;
    for (int i = 0; i < 16; ++i) sink = out(i).raw();
    (void)sink;
    return 0;
}

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    return std::strcmp(argv[1], "convert_type") == 0 ? check_convert_type()
                                                     : check_convert_type_relu();
}
