# Makefile -- Qwen3-8B-BitNet C inference engine

CC = gcc
CFLAGS = -Wall -O2 -I. -pthread -march=native
LDFLAGS = -lm -lpthread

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
	rm -f $(OBJ) $(TARGET) test_tok

test_tok: test_tokenizer.c src/tokenizer.o
	$(CC) $(CFLAGS) -o $@ test_tokenizer.c src/tokenizer.o $(LDFLAGS)

bench: bench.c $(OBJ)
	$(CC) $(CFLAGS) -o $@ bench.c $(OBJ) $(LDFLAGS)

run: $(TARGET)
	./$(TARGET) --help

.PHONY: all clean run
