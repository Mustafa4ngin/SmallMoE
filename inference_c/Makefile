# Makefile -- Qwen3.5-2B GwenBitNet C inference engine

CC = gcc
CFLAGS = -Wall -O3 -flto -I. -pthread -march=native
LDFLAGS = -flto -lm -lpthread -ldl

# Override thread count: make NUM_THREADS=8
ifdef NUM_THREADS
CFLAGS += -DNUM_THREADS=$(NUM_THREADS)
endif

SRC = src/model.c src/forward.c src/ops.c src/pack.c \
      src/safetensors.c src/kv_cache.c src/tokenizer.c

OBJ = $(SRC:.c=.o)

TARGET = gwen

all: $(TARGET)

$(TARGET): main.c $(OBJ)
	$(CC) $(CFLAGS) -o $@ main.c $(OBJ) $(LDFLAGS)

%.o: %.c
	$(CC) $(CFLAGS) -c -o $@ $<

clean:
	rm -f $(OBJ) $(TARGET) test_tok bench *.gcda src/*.gcda

# Clean only object files (preserve .gcda profile data for PGO)
clean-obj:
	rm -f $(OBJ) $(TARGET) test_tok bench

test_tok: test_tokenizer.c src/tokenizer.o
	$(CC) $(CFLAGS) -o $@ test_tokenizer.c src/tokenizer.o $(LDFLAGS)

bench: bench.c $(OBJ)
	$(CC) $(CFLAGS) -o $@ bench.c $(OBJ) $(LDFLAGS)

run: $(TARGET)
	./$(TARGET) --help

# Profile-Guided Optimization (two-step build):
#   1. make pgo-gen NUM_THREADS=6    -> build with profiling
#   2. ./bench --model ... --tokens 50  -> run to collect profile
#   3. make pgo-use NUM_THREADS=6    -> rebuild with profile data
pgo-gen: CFLAGS += -fprofile-generate
pgo-gen: LDFLAGS += -fprofile-generate
pgo-gen: clean bench

pgo-use: CFLAGS += -fprofile-use -fprofile-correction
pgo-use: LDFLAGS += -fprofile-use
pgo-use: clean-obj bench

# Android NDK cross-compilation (optimized for Redmi Note 13 Pro 5G / Dimensity 7200)
# Usage: make android NDK=/path/to/android-ndk NUM_THREADS=6
# Requires: NDK r21+ with aarch64-linux-android29-clang (or 28)
NDK_CC = $(NDK)/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android29-clang
ANDROID_CFLAGS = -Wall -O3 -flto -I. -pthread -march=armv8.2-a+dotprod -fPIE -ffast-math -fomit-frame-pointer -fno-math-errno -D__ANDROID__
ANDROID_LDFLAGS = -flto -lm -ldl -pie -Wl,--gc-sections

ifdef NUM_THREADS
ANDROID_CFLAGS += -DNUM_THREADS=$(NUM_THREADS)
endif

android:
	$(NDK_CC) $(ANDROID_CFLAGS) -o gwen-arm64 main.c $(SRC) $(ANDROID_LDFLAGS)

android-bench:
	$(NDK_CC) $(ANDROID_CFLAGS) -o bench-arm64 bench.c $(SRC) $(ANDROID_LDFLAGS)

# Android without SDOT (for older phones pre-2019, ARMv8.0 baseline)
android-compat:
	$(NDK_CC) -Wall -O3 -flto -I. -pthread -march=armv8-a+simd -fPIE -ffast-math -fomit-frame-pointer -fno-math-errno -D__ANDROID__ $(if $(NUM_THREADS),-DNUM_THREADS=$(NUM_THREADS)) -o gwen-arm64 main.c $(SRC) -flto -lm -ldl -pie -Wl,--gc-sections

.PHONY: all clean clean-obj run pgo-gen pgo-use android android-bench android-compat
