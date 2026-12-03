CC ?= gcc
CFLAGS ?= -std=c11 -O2 -Wall -Wextra -Werror -D_GNU_SOURCE
LDFLAGS ?= -static
BUILD_DIR := build

# Populated by TB4-R1-1.2 (pf, board, pf-fsop) and TB4-R1-1.3 (pf-trace).
TARGETS :=

.PHONY: all clean check-compiler

all: $(TARGETS)

$(BUILD_DIR):
	@mkdir -p $(BUILD_DIR)

check-compiler:
	@$(CC) --version | head -n 1

clean:
	@rm -rf $(BUILD_DIR)
