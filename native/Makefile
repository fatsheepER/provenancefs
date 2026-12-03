CC ?= gcc
CFLAGS ?= -std=c11 -O2 -Wall -Wextra -Werror -D_GNU_SOURCE
LDFLAGS ?= -static
BUILD_DIR := build

# Populated by TB4-R1-1.2 (pf, board, pf-fsop) and TB4-R1-1.3 (pf-trace).
TARGETS :=
TARGETS += $(BUILD_DIR)/pf-trace

PF_TRACE_SRCS := \
	pf-trace/main.c \
	pf-trace/json_out.c \
	pf-trace/path_resolve.c \
	pf-trace/syscall_decode.c

PF_TRACE_HDRS := pf-trace/pf_trace.h

.PHONY: all clean check-compiler

all: $(TARGETS)

$(BUILD_DIR):
	@mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/pf-trace: $(PF_TRACE_SRCS) $(PF_TRACE_HDRS) | $(BUILD_DIR)
	$(CC) $(CFLAGS) $(PF_TRACE_SRCS) -o $@ $(LDFLAGS)

check-compiler:
	@$(CC) --version | head -n 1

clean:
	@rm -rf $(BUILD_DIR)
