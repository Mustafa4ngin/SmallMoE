# Makefile -- Qwen3-8B-BitNet C inference engine

CC = gcc
CFLAGS = -Wall -O3 -flto -I. -pthread -march=native
LDFLAGS = -flto -lm -lpthread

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

.PHONY: all clean clean-obj run pgo-gen pgo-use
