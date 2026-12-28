# Incremental PixVQA builds: make cpu | swdec | full
# Dependency paths: scripts/deps_layout.sh; manual setup: docs/INSTALL.md.
# install_pixvqa.sh still uses build.sh / build_decode.sh / build_cuda.sh.

ROOT := $(abspath .)
PREFIX ?= $(ROOT)
SHELL := /bin/bash

# The guided installer records reusable dependency paths here. Explicit Make
# assignments and exported environment variables override these defaults.
-include build/local-config.mk
export FFMPEG_PREFIX GCC13 CUDA_HOME GCC_ENV
ifneq ($(origin PIXVQA_DEPS_ROOT),undefined)
export PIXVQA_DEPS_ROOT
endif
export DAV1D_PREFIX LIBVMAF_PREFIX ZIMG_PREFIX ZIMG_SRC
export PIXVQA_LIBCUDA_DIR PIXVQA_FULL_LINK_CXX

DEPFLAGS := -MMD -MP

.PHONY: all cpu swdec cuda full clean help install test-cpu test config-force cambi-cuda-check
.DEFAULT_GOAL := all

# Only initialize the configurations needed by the selected target(s).
# CPU-only development and `make help` must not require FFmpeg or CUDA.
GOALS := $(if $(MAKECMDGOALS),$(MAKECMDGOALS),all)

all: cpu
test: test-cpu

config-force:

# The generated header is refreshed when make parses the requested variant.
# An unchanged version does not alter its timestamp or rebuild main.o.
build/%/version_generated.hpp: scripts/version.sh scripts/write_version_header.sh
	@bash scripts/write_version_header.sh $@

help:
	@echo "PixVQA incremental Make targets"
	@echo "  make cpu              CPU-only -> build/cpu/pixvqa"
	@echo "  make swdec            FFmpeg software decode -> build/swdec/pixvqa"
	@echo "  make full             CUDA + NVDEC + FFmpeg -> build/full/pixvqa"
	@echo "  make test-cpu         build/cpu/selftest and run it"
	@echo "  make release-check-cpu   CPU/SWDEC build + full QA"
	@echo "  make release-check       Complete CPU/GPU release qualification"
	@echo "  make install VARIANT=full   install into checkout (PREFIX optional)"
	@echo "  make clean            remove build/cpu build/swdec build/cuda build/full"
	@echo ""
	@echo "Optional environment (see scripts/deps_layout.sh defaults):"
	@echo "  FFMPEG_PREFIX  GCC_ENV  GCC13  CUDA_HOME  DAV1D_LIB  PIXVQA_DEPS_ROOT"

clean:
	rm -rf build/cpu build/swdec build/cuda build/full

install:
	@test -n "$(PREFIX)" || (echo "Set PREFIX= install directory" >&2; exit 1)
	VARIANT="$${VARIANT:-cpu}"; \
	case "$$VARIANT" in cpu|swdec|full) ;; *) echo "VARIANT must be cpu, swdec, or full" >&2; exit 1;; esac; \
	test -x "$(ROOT)/build/$$VARIANT/pixvqa" || (echo "Missing build/$$VARIANT/pixvqa; run make $$VARIANT first" >&2; exit 1); \
	PREFIX="$(PREFIX)" PIXVQA_BIN="$(ROOT)/build/$$VARIANT/pixvqa" bash scripts/install.sh

# --- cpu ---

build/cpu/config.mk: config-force scripts/make_config.sh scripts/deps_layout.sh scripts/libvmaf_flags.sh Makefile
	@mkdir -p $(@D)
	@scripts/make_config.sh cpu > $@.tmp || { rm -f $@.tmp; exit 1; }
	@if cmp -s $@.tmp $@; then rm -f $@.tmp; else mv -f $@.tmp $@; fi

ifneq ($(filter all cpu test test-cpu,$(GOALS)),)
VERSION_HEADER_CPU := $(shell bash scripts/write_version_header.sh build/cpu/version_generated.hpp && echo ok)
include build/cpu/config.mk
endif
CPU_LIB_OBJS := $(patsubst $(ROOT)/src/%.cpp,build/cpu/%.o,$(CPU_LIB_SRCS))

CPU_SIMD_OBJ := build/cpu/ssim_simd.o build/cpu/msssim_avx2.o

build/cpu/%.o: $(ROOT)/src/%.cpp build/cpu/config.mk | build/cpu
	$(CPU_CXX) $(CPU_CXXFLAGS) $(DEPFLAGS) -c $< -o $@

build/cpu/ssim_simd.o: $(ROOT)/src/ssim_simd.cpp build/cpu/config.mk | build/cpu
	$(CPU_CXX) $(CPU_CXXFLAGS) $(DEPFLAGS) -mavx2 -mfma -c $< -o $@

build/cpu/msssim_avx2.o: $(ROOT)/src/msssim_avx2.cpp build/cpu/config.mk | build/cpu
	$(CPU_CXX) $(CPU_CXXFLAGS) $(DEPFLAGS) -mavx2 -ffp-contract=off -fno-fast-math -c $< -o $@

build/cpu/main.o: $(ROOT)/src/main.cpp build/cpu/config.mk build/cpu/version_generated.hpp | build/cpu
	$(CPU_CXX) $(CPU_CXXFLAGS) $(DEPFLAGS) -DPIXVQA_BUILD_KIND=\"$(CPU_BUILD_KIND)\" -include build/cpu/version_generated.hpp -c $< -o $@

build/cpu/selftest_main.o: $(ROOT)/src/selftest.cpp build/cpu/config.mk | build/cpu
	$(CPU_CXX) $(CPU_CXXFLAGS) $(DEPFLAGS) -c $< -o $@

-include $(CPU_LIB_OBJS:.o=.d)
-include build/cpu/ssim_simd.d build/cpu/msssim_avx2.d build/cpu/main.d build/cpu/selftest_main.d

cpu: build/cpu/pixvqa build/cpu/selftest

build/cpu/pixvqa: build/cpu/config.mk build/cpu/main.o $(CPU_LIB_OBJS) $(CPU_SIMD_OBJ)
	$(CPU_CXX) $(CPU_CXXFLAGS) build/cpu/main.o $(CPU_LIB_OBJS) $(CPU_SIMD_OBJ) -o $@ $(CPU_LINK_LIBS)

build/cpu/selftest: build/cpu/config.mk build/cpu/selftest_main.o $(CPU_LIB_OBJS) $(CPU_SIMD_OBJ)
	$(CPU_CXX) $(CPU_CXXFLAGS) build/cpu/selftest_main.o $(CPU_LIB_OBJS) $(CPU_SIMD_OBJ) -o $@ $(CPU_LINK_LIBS)

build/cpu/test_rgb48: tests/test_rgb48.cpp tests/hlg_validation.hpp build/cpu/hdr.o
	$(CPU_CXX) $(CPU_CXXFLAGS) $< build/cpu/hdr.o -o $@

test-cpu: build/cpu/pixvqa build/cpu/selftest build/cpu/test_rgb48
	build/cpu/selftest
	python3 tests/hlg_reference.py
	build/cpu/test_rgb48 tests/fixtures/hlg_pq.tsv
	python3 scripts/test_version_resolution.py
	PIXVQA_BIN=build/cpu/pixvqa python3 tests/test_frame_ipc.py
	PIXVQA_BIN=build/cpu/pixvqa python3 tests/test_frame_ipc_cvqa.py
	PIXVQA_BIN=build/cpu/pixvqa python3 tests/test_frame_sequence.py
	PIXVQA_BIN=build/cpu/pixvqa python3 tests/test_frame_temporal.py
	PIXVQA_BIN=build/cpu/pixvqa python3 tests/test_frame_simplevqa.py
	PIXVQA_BIN=build/cpu/pixvqa python3 tests/test_frame_perceptual.py
	python3 tests/test_frame_devices.py
	PIXVQA_BIN=build/cpu/pixvqa python3 scripts/test_reference_rgb_gamut_clamp.py

# --- swdec ---

build/swdec/config.mk: config-force scripts/make_config.sh scripts/deps_layout.sh scripts/libvmaf_flags.sh Makefile
	@mkdir -p $(@D)
	@scripts/make_config.sh swdec > $@.tmp || { rm -f $@.tmp; exit 1; }
	@if cmp -s $@.tmp $@; then rm -f $@.tmp; else mv -f $@.tmp $@; fi

ifneq ($(filter swdec,$(GOALS)),)
VERSION_HEADER_SWDEC := $(shell bash scripts/write_version_header.sh build/swdec/version_generated.hpp && echo ok)
include build/swdec/config.mk
endif
SWDEC_LIB_OBJS := $(patsubst $(ROOT)/src/%.cpp,build/swdec/%.o,$(SWDEC_LIB_SRCS))

SWDEC_SIMD_OBJ := build/swdec/ssim_simd.o build/swdec/msssim_avx2.o

build/swdec/%.o: $(ROOT)/src/%.cpp build/swdec/config.mk | build/swdec
	$(SWDEC_CXX) $(SWDEC_CXXFLAGS) $(DEPFLAGS) -c $< -o $@

build/swdec/ssim_simd.o: $(ROOT)/src/ssim_simd.cpp build/swdec/config.mk | build/swdec
	$(SWDEC_CXX) $(SWDEC_CXXFLAGS) $(DEPFLAGS) -mavx2 -mfma -c $< -o $@

build/swdec/msssim_avx2.o: $(ROOT)/src/msssim_avx2.cpp build/swdec/config.mk | build/swdec
	$(SWDEC_CXX) $(SWDEC_CXXFLAGS) $(DEPFLAGS) -mavx2 -ffp-contract=off -fno-fast-math -c $< -o $@

build/swdec/main.o: $(ROOT)/src/main.cpp build/swdec/config.mk build/swdec/version_generated.hpp | build/swdec
	$(SWDEC_CXX) $(SWDEC_CXXFLAGS) $(DEPFLAGS) -DPIXVQA_BUILD_KIND=\"$(SWDEC_BUILD_KIND)\" -include build/swdec/version_generated.hpp -c $< -o $@

-include $(SWDEC_LIB_OBJS:.o=.d)
-include build/swdec/ssim_simd.d build/swdec/msssim_avx2.d build/swdec/main.d

swdec: build/swdec/pixvqa

build/swdec/pixvqa: build/swdec/config.mk build/swdec/main.o $(SWDEC_LIB_OBJS) $(SWDEC_SIMD_OBJ)
	$(SWDEC_CXX) $(SWDEC_CXXFLAGS) build/swdec/main.o $(SWDEC_LIB_OBJS) $(SWDEC_SIMD_OBJ) -o $@ $(SWDEC_LDFLAGS)

# --- cuda (objects reused by full) ---

build/cuda/config.mk: config-force scripts/make_config.sh scripts/deps_layout.sh scripts/libvmaf_flags.sh Makefile
	@mkdir -p $(@D)
	@scripts/make_config.sh cuda > $@.tmp || { rm -f $@.tmp; exit 1; }
	@if cmp -s $@.tmp $@; then rm -f $@.tmp; else mv -f $@.tmp $@; fi

ifneq ($(filter cuda full cambi-cuda-check,$(GOALS)),)
VERSION_HEADER_CUDA := $(shell bash scripts/write_version_header.sh build/cuda/version_generated.hpp && echo ok)
include build/cuda/config.mk
endif
CUDA_LIB_OBJS := $(patsubst $(ROOT)/src/%.cpp,build/cuda/%.o,$(CUDA_LIB_SRCS))

build/cuda/gcc13_host.stamp: build/cuda/config.mk
	@GCC13="$(CUDA_GCC13)"; \
	test -n "$$GCC13"; \
	ln -sfn x86_64-conda-linux-gnu-gcc "$$GCC13/bin/gcc"; \
	ln -sfn x86_64-conda-linux-gnu-g++ "$$GCC13/bin/g++"; \
	ln -sfn x86_64-conda-linux-gnu-gcc "$$GCC13/bin/cc"; \
	ln -sfn x86_64-conda-linux-gnu-g++ "$$GCC13/bin/c++"; \
	touch $@

CUDA_SIMD_OBJ := build/cuda/ssim_simd.o build/cuda/msssim_avx2.o
CUDA_NV_OBJ := build/cuda/cuda_metrics.o build/cuda/cuda_pu21.o build/cuda/cuda_cambi.o
FULL_CUDA_EXTRA_OBJS := build/cuda/hdr.o build/cuda/ref_rgb_gamut_clamp.o build/cuda/pu21.o build/cuda/ssim_ref.o build/cuda/msssim.o

build/cuda/%.o: $(ROOT)/src/%.cpp build/cuda/config.mk | build/cuda
	$(CUDA_CXX) $(CUDA_CXXFLAGS) $(DEPFLAGS) -c $< -o $@

build/cuda/ssim_simd.o: $(ROOT)/src/ssim_simd.cpp build/cuda/config.mk | build/cuda
	$(CUDA_CXX) $(CUDA_CXXFLAGS) $(DEPFLAGS) -mavx2 -mfma -c $< -o $@

build/cuda/msssim_avx2.o: $(ROOT)/src/msssim_avx2.cpp build/cuda/config.mk | build/cuda
	$(CUDA_CXX) $(CUDA_CXXFLAGS) $(DEPFLAGS) -mavx2 -ffp-contract=off -fno-fast-math -c $< -o $@

build/cuda/cuda_metrics.o: $(ROOT)/src/cuda_metrics.cu build/cuda/config.mk build/cuda/gcc13_host.stamp | build/cuda
	$(CUDA_NVCC) -O3 -std=c++17 -Iinclude --compiler-bindir $(CUDA_GCC13)/bin \
	  -gencode arch=compute_89,code=sm_89 \
	  -gencode arch=compute_120,code=sm_120 \
	  -gencode arch=compute_120,code=compute_120 \
	  -MMD -MP -c $< -o $@

build/cuda/cuda_pu21.o: $(ROOT)/src/cuda_pu21.cu build/cuda/config.mk build/cuda/gcc13_host.stamp | build/cuda
	$(CUDA_NVCC) -O3 -std=c++17 -Iinclude --fmad=false --compiler-bindir $(CUDA_GCC13)/bin \
	  -gencode arch=compute_89,code=sm_89 \
	  -gencode arch=compute_120,code=sm_120 \
	  -gencode arch=compute_120,code=compute_120 \
	  -MMD -MP -c $< -o $@

build/cuda/cuda_cambi.o: $(ROOT)/src/cuda_cambi.cu build/cuda/config.mk build/cuda/gcc13_host.stamp | build/cuda
	$(CUDA_NVCC) -O3 -std=c++17 -Iinclude --fmad=false --compiler-bindir $(CUDA_GCC13)/bin \
	  -gencode arch=compute_89,code=sm_89 \
	  -gencode arch=compute_120,code=sm_120 \
	  -gencode arch=compute_120,code=compute_120 \
	  -MMD -MP -c $< -o $@

-include $(CUDA_LIB_OBJS:.o=.d)
-include build/cuda/ssim_simd.d build/cuda/msssim_avx2.d
-include build/cuda/cuda_metrics.d build/cuda/cuda_pu21.d build/cuda/cuda_cambi.d

build/cuda/main.o: $(ROOT)/src/main.cpp build/cuda/config.mk build/cuda/version_generated.hpp | build/cuda
	$(CUDA_CXX) $(CUDA_CXXFLAGS) $(DEPFLAGS) -DPIXVQA_BUILD_KIND=\"cuda\" -include build/cuda/version_generated.hpp -c $< -o $@

cambi-cuda-check: build/cuda/cambi_cuda_harness

build/cuda/cambi_cuda_harness: $(ROOT)/src/cambi_cuda_harness.cpp build/cuda/cuda_cambi.o build/cuda/cambi_cuda_params.o
	$(CUDA_CXX) $(CUDA_CXXFLAGS) -I$(CUDA_CUDA_HOME)/targets/x86_64-linux/include -I$(CUDA_CUDA_HOME)/include $^ -o $@ $(CUDA_LDFLAGS)

cuda: build/cuda/pixvqa

build/cuda/pixvqa: build/cuda/config.mk build/cuda/main.o $(CUDA_LIB_OBJS) $(CUDA_SIMD_OBJ) $(CUDA_NV_OBJ)
	$(CUDA_CXX) $(CUDA_CXXFLAGS) build/cuda/main.o $(CUDA_LIB_OBJS) $(CUDA_SIMD_OBJ) $(CUDA_NV_OBJ) -o $@ $(CUDA_LDFLAGS)

# --- full ---

build/full/config.mk: config-force scripts/make_config.sh scripts/deps_layout.sh scripts/libvmaf_flags.sh Makefile
	@mkdir -p $(@D)
	@scripts/make_config.sh full > $@.tmp || { rm -f $@.tmp; exit 1; }
	@if cmp -s $@.tmp $@; then rm -f $@.tmp; else mv -f $@.tmp $@; fi

ifneq ($(filter full,$(GOALS)),)
VERSION_HEADER_FULL := $(shell bash scripts/write_version_header.sh build/full/version_generated.hpp && echo ok)
include build/full/config.mk
endif

build/full/main.o: $(ROOT)/src/main.cpp build/full/config.mk build/full/version_generated.hpp | build/full
	$(FULL_CXX) $(FULL_CXXFLAGS) $(DEPFLAGS) -DPIXVQA_BUILD_KIND=\"cuda\" -include build/full/version_generated.hpp -c $< -o $@

build/full/decode.o: $(ROOT)/src/decode.cpp build/full/config.mk | build/full
	$(FULL_CXX) $(FULL_CXXFLAGS) $(DEPFLAGS) -c $< -o $@

build/full/metric_resolve.o: $(ROOT)/src/metric_resolve.cpp build/full/config.mk | build/full
	$(FULL_CXX) $(FULL_CXXFLAGS) $(DEPFLAGS) -c $< -o $@

-include build/full/main.d build/full/decode.d build/full/metric_resolve.d

FULL_LINK_OBJS = build/full/main.o build/full/decode.o build/full/metric_resolve.o build/cuda/frame_ipc.o build/cuda/frame_metrics.o build/cuda/frame_model.o build/cuda/model_pipe.o \
	build/cuda/yuv_io.o build/cuda/psnr.o build/cuda/thread_pool.o build/cuda/xpsnr.o \
	build/cuda/cambi_cuda_params.o build/cuda/cambi_report.o build/cuda/cambi_live.o \
	$(FULL_CUDA_EXTRA_OBJS) $(CUDA_SIMD_OBJ) $(CUDA_NV_OBJ) \
	$(filter build/cuda/vmaf.o build/cuda/cambi.o,$(CUDA_LIB_OBJS))

full: build/full/pixvqa

build/full/pixvqa: build/cuda/config.mk build/cuda/gcc13_host.stamp build/full/config.mk \
		$(FULL_LINK_OBJS)
	$(FULL_FULL_LINK_CXX) $(FULL_CXXFLAGS) -DPIXVQA_BUILD_KIND=\"cuda\" $(FULL_LINK_OBJS) -o $@ $(FULL_LDFLAGS)

# --- release qualification ---

.PHONY: release-check release-check-cpu

release-check-cpu:
	python3 scripts/release_check.py --profile cpu

release-check:
	python3 scripts/release_check.py --profile full
